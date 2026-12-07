"""Target-null vs. target-high drug coverage audit across Tahoe-100M."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig

DEPMAP_ID_RE = re.compile(r"^ACH-\d{6}$")
DEPMAP_GENE_RE = re.compile(r"^([^\s(]+)\s*\(\d+\)$")
NULL_STRINGS = {"", "none", "nan", "na", "n/a", "null", "unknown", "[]"}


def parse_targets(raw: Any) -> list[str]:
    """Parse target gene symbols from list, ndarray, Python-literal string, or delimited text."""
    if raw is None:
        return []
    if isinstance(raw, list | tuple | set | np.ndarray):
        items = list(raw)
    elif isinstance(raw, float) and np.isnan(raw):
        return []
    else:
        text = str(raw).strip()
        if text.lower() in NULL_STRINGS:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                items = list(parsed) if isinstance(parsed, list | tuple | set) else [text]
            except (SyntaxError, ValueError):
                items = re.split(r"[,;|/]+", text.strip("[]"))
        else:
            items = re.split(r"[,;|]+", text)

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item is None or (isinstance(item, float) and np.isnan(item)):
            continue
        sym = str(item).strip().strip("'\"").upper()
        if not sym or sym.lower() in NULL_STRINGS:
            continue
        if sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    return cleaned


def normalize_depmap_gene_col(col: str) -> str:
    """Convert DepMap 'EGFR (1956)' column header to canonical uppercase symbol 'EGFR'."""
    match = DEPMAP_GENE_RE.match(col.strip())
    return (match.group(1) if match else col.strip()).upper()


def _as_series(df: pd.DataFrame, col: Any) -> pd.Series:
    """Return a single DataFrame column narrowed to a Series."""
    col_data = df[col]
    if not isinstance(col_data, pd.Series):
        raise TypeError(f"Expected Series for column {col!r}, got {type(col_data).__name__}")
    return col_data


def _as_dataframe(obj: Any) -> pd.DataFrame:
    """Narrow a pandas selection result to a DataFrame."""
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(obj).__name__}")
    return obj


def load_depmap_expression(expr_csv: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load DepMap log2(TPM+1) matrix indexed by ACH ModelID with uppercase gene columns."""
    df = pd.read_csv(expr_csv, low_memory=False)
    id_col = str(df.columns[0])
    if id_col not in {"ModelID", "Unnamed: 0"}:
        # Fallback: locate column whose values match ACH-xxxxxx
        for col in df.columns[:5]:
            sample = _as_series(df, col).dropna().astype(str).head(20)
            if len(sample) == 0:
                continue
            match_rate = float(sample.map(lambda x: bool(DEPMAP_ID_RE.match(x))).mean())
            if match_rate > 0.8:
                id_col = str(col)
                break

    df = df.rename(columns={id_col: "ModelID"}).set_index("ModelID")
    df.index = df.index.astype(str).str.strip()

    # Keep only numeric expression columns (drop metadata columns if present)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(_as_series(df, c))]
    df = _as_dataframe(df[numeric_cols])

    raw_cols = [str(c) for c in df.columns]
    norm_cols = [normalize_depmap_gene_col(c) for c in raw_cols]
    n_dups = len(norm_cols) - len(set(norm_cols))
    df.columns = pd.Index(norm_cols)
    if n_dups > 0:
        # Deterministic resolution: keep first column for rare duplicate HGNC aliases
        df = _as_dataframe(df.loc[:, ~df.columns.duplicated(keep="first")])

    stats = {
        "n_depmap_models": int(df.shape[0]),
        "n_genes_raw": len(raw_cols),
        "n_duplicate_symbols_dropped": int(n_dups),
        "n_genes_canonical": int(df.shape[1]),
    }
    return df, stats


def _detect_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(
        f"Could not find {label} column in {list(df.columns)} (tried {candidates})"
    )


def _detect_depmap_id_column(cell_df: pd.DataFrame) -> str:
    for col in cell_df.columns:
        vals = _as_series(cell_df, col).dropna().astype(str).str.strip()
        if len(vals) > 0 and float(vals.map(lambda x: bool(DEPMAP_ID_RE.match(x))).mean()) > 0.5:
            return str(col)
    return _detect_column(
        cell_df,
        ["Cell_ID_DepMap", "depmap_id", "ModelID", "DepMap_ID"],
        "DepMap ID",
    )


def evaluate_drug_coverage(
    drug_df: pd.DataFrame,
    expr_subset: pd.DataFrame,
    drug_col: str,
    target_col: str,
    null_max: float,
    high_min: float,
    min_null: int,
    min_high: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Audit single-target drugs for target-null vs. target-high contrast."""
    rows: list[dict[str, Any]] = []
    counts = {
        "n_drug_rows_total": int(len(drug_df)),
        "n_unique_drugs": int(_as_series(drug_df, drug_col).nunique()),
        "n_drugs_no_target_annotation": 0,
        "n_drugs_multi_target": 0,
        "n_drugs_single_target": 0,
        "n_single_target_missing_from_depmap_expr": 0,
        "n_single_target_in_depmap_expr": 0,
        "n_qualifying_drugs": 0,
    }

    dedup = drug_df.drop_duplicates(subset=[drug_col]).copy()
    gene_set = set(expr_subset.columns)

    for _, row in dedup.iterrows():
        drug_name = str(row[drug_col])
        targets = parse_targets(row[target_col])
        if len(targets) == 0:
            counts["n_drugs_no_target_annotation"] += 1
            continue
        if len(targets) > 1:
            counts["n_drugs_multi_target"] += 1
            continue

        counts["n_drugs_single_target"] += 1
        target = targets[0]
        if target not in gene_set:
            counts["n_single_target_missing_from_depmap_expr"] += 1
            continue

        counts["n_single_target_in_depmap_expr"] += 1
        vals = _as_series(expr_subset, target).dropna()
        n_null = int((vals <= null_max).sum())
        n_high = int((vals >= high_min).sum())
        n_mid = int(len(vals) - n_null - n_high)
        qualifies = (n_null >= min_null) and (n_high >= min_high)
        if qualifies:
            counts["n_qualifying_drugs"] += 1

        rows.append(
            {
                "drug": drug_name,
                "target": target,
                "n_lines_measured": int(len(vals)),
                "n_null_lines": n_null,
                "n_mid_lines": n_mid,
                "n_high_lines": n_high,
                "expr_min": round(float(vals.min()), 4),
                "expr_median": round(float(vals.median()), 4),
                "expr_max": round(float(vals.max()), 4),
                "expr_iqr": round(float(vals.quantile(0.75) - vals.quantile(0.25)), 4),
                "qualifies_coverage": qualifies,
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["qualifies_coverage", "n_null_lines", "n_high_lines", "drug"],
            ascending=[False, False, False, True],
        ).reset_index(drop=True)
    return out_df, counts


def _sanitize_json_tc(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_tc(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json_tc(v) for v in obj]
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def run_target_coverage_audit(cfg: ExperimentConfig) -> dict[str, Any]:
    """Run full target-null vs. target-high coverage audit and write CSV + JSON outputs."""
    raw_dir = cfg.paths.raw_dir
    out_dir = cfg.paths.results_dir / "discovery"
    out_dir.mkdir(parents=True, exist_ok=True)

    cell_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/cell_line_metadata.parquet")
    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    sample_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/sample_metadata.parquet")

    expr_df, expr_stats = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )

    depmap_col = _detect_depmap_id_column(cell_df)
    cell_name_col = _detect_column(
        cell_df, ["cell_name", "cell_line", "Cell_Name_Vevo", "name"], "cell line name"
    )
    drug_col = _detect_column(drug_df, ["drug", "compound", "drug_name", "name"], "drug name")
    target_col = _detect_column(
        drug_df, ["targets", "target", "target_genes", "gene_targets"], "drug target"
    )

    unique_cells = (
        _as_dataframe(cell_df[[cell_name_col, depmap_col]])
        .drop_duplicates(subset=[depmap_col])
        .copy()
    )
    unique_cells[depmap_col] = _as_series(unique_cells, depmap_col).astype(str).str.strip()

    expr_index_list = expr_df.index.tolist()
    expr_index_set = set(expr_index_list)
    depmap_series = _as_series(unique_cells, depmap_col)
    matched_ids = [cid for cid in depmap_series if cid in expr_index_set]
    unmapped_rows = _as_dataframe(unique_cells[~depmap_series.isin(expr_index_list)])
    expr_subset = _as_dataframe(expr_df.loc[matched_ids])

    kcfg = cfg.target_null_audit
    drug_audit_df, drug_counts = evaluate_drug_coverage(
        drug_df=drug_df,
        expr_subset=expr_subset,
        drug_col=drug_col,
        target_col=target_col,
        null_max=kcfg.target_null_max_log2_tpm1,
        high_min=kcfg.target_high_min_log2_tpm1,
        min_null=kcfg.min_null_lines_per_drug,
        min_high=kcfg.min_high_lines_per_drug,
    )

    sample_summary = {
        "n_sample_rows": int(len(sample_df)),
        "columns": list(sample_df.columns),
        "nunique_per_column": {
            str(c): int(_as_series(sample_df, c).nunique(dropna=True)) for c in sample_df.columns
        },
    }

    coverage_passed = drug_counts["n_qualifying_drugs"] >= kcfg.min_qualifying_single_target_drugs

    summary: dict[str, Any] = {
        "coverage_passed": coverage_passed,
        "coverage_threshold_min_drugs": kcfg.min_qualifying_single_target_drugs,
        "thresholds": kcfg.model_dump(),
        "detected_columns": {
            "cell_name": cell_name_col,
            "depmap_id": depmap_col,
            "drug_name": drug_col,
            "drug_targets": target_col,
        },
        "cell_line_mapping": {
            "n_tahoe_unique_cell_lines": int(len(unique_cells)),
            "n_matched_depmap_expression": int(len(matched_ids)),
            "n_unmapped": int(len(unmapped_rows)),
            "unmapped_cell_lines": unmapped_rows.to_dict(orient="records"),
        },
        "depmap_expression_stats": expr_stats,
        "drug_coverage_counts": drug_counts,
        "sample_metadata_summary": sample_summary,
    }

    drug_audit_df.to_csv(out_dir / "target_coverage_single_target_drugs.csv", index=False)
    qualifying = (
        _as_dataframe(drug_audit_df[_as_series(drug_audit_df, "qualifies_coverage")])
        if not drug_audit_df.empty
        else drug_audit_df
    )
    qualifying.to_csv(out_dir / "target_coverage_qualifying_drugs.csv", index=False)
    (out_dir / "target_coverage_summary.json").write_text(
        json.dumps(_sanitize_json_tc(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary