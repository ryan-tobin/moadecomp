"""Phase 0B-Step 1: Inspect PIE_tahoe100m schema and audit target-null strata on sequenced lines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_fetch import PIE_REPO_ID, sha256_file
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets

PIE_SMALL_FILES = [
    "preprocessed/meta.json",
    "preprocessed/contexts.yaml",
    "preprocessed/pert_ids.npy",
    "preprocessed/ctx_ids.npy",
]


def _as_series(df: pd.DataFrame, col: str) -> pd.Series:
    sel = df[col]
    if not isinstance(sel, pd.Series):
        raise TypeError(f"Expected Series for column '{col}', got {type(sel).__name__}")
    return sel


def _as_dataframe(obj: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(obj).__name__}")
    return obj


def _extract_vocab_keys(meta: dict[str, Any], candidates: list[str]) -> list[str]:
    for key in candidates:
        val = meta.get(key)
        if isinstance(val, dict):
            return [str(k) for k in val]
        if isinstance(val, list):
            return [str(v) for v in val]

    return []


def inspect_pie_remote_sizes() -> dict[str, dict[str, Any]]:
    api = HfApi()
    info = api.dataset_info(repo_id=PIE_REPO_ID, files_metadata=True)
    siblings = info.siblings or []

    preprocessed: dict[str, int] = {}
    de_sizes: list[int] = []
    for sib in siblings:
        fname = sib.rfilename
        size = int(sib.size or 0)
        if fname.startswith("preprocessed/"):
            preprocessed[fname] = size
        elif fname.startswith("de/") and fname.endswith(".parquet"):
            de_sizes.append(size)

    return {
        "preprocessed_bytes": preprocessed,
        "de_parquet_summary": {
            "n_files": len(de_sizes),
            "total_mb": round(sum(de_sizes) / (1024**2), 2),
            "median_mb": round(float(np.median(de_sizes)) / (1024**2), 2) if de_sizes else 0.0,
        },
    }


def fetch_pie_small_metadata(raw_dir: Path) -> dict[str, Any]:
    pie_dir = raw_dir / "pie_tahoe100m"
    pie_dir.mkdir(parents=True, exist_ok=True)

    remote_sizes = inspect_pie_remote_sizes()
    files_receipt: dict[str, Any] = {}
    for rel_path in PIE_SMALL_FILES:
        local_path = Path(
            hf_hub_download(
                repo_id=PIE_REPO_ID,
                repo_type="dataset",
                filename=rel_path,
                local_dir=str(pie_dir),
            )
        )
        files_receipt[rel_path] = {
            "path": str(local_path),
            "bytes": local_path.stat().st_size,
            "sha256": sha256_file(local_path),
        }

    meta = json.loads((pie_dir / "preprocessed/meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "preprocessed/pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "preprocessed/ctx_ids.npy", allow_pickle=False)

    ctx_keys = _extract_vocab_keys(meta, ["context_to_id", "contexts", "ctx_to_id", "cell_lines"])
    pert_keys = _extract_vocab_keys(meta, ["pert_to_id", "perts", "pertubations", "drugs"])
    gene_keys = _extract_vocab_keys(meta, ["genes", "gene_names", "gene_to_id", "var_names"])

    summary: dict[str, Any] = {
        "remote_sizes": remote_sizes,
        "downloaded_files": files_receipt,
        "meta_top_level_keys": list(meta.keys()),
        "n_rows_pert_ids": int(pert_ids.shape[0]),
        "n_rows_ctx_ids": int(ctx_ids.shape[0]),
        "n_unique_ctx_ids": int(len(np.unique(ctx_ids))),
        "n_unique_pert_ids": int(len(np.unique(pert_ids))),
        "n_genes_in_meta": len(gene_keys),
        "sample_context_keys": ctx_keys[:10],
        "sample_pert_keys": pert_keys[:15],
        "sample_gene_keys": gene_keys[:10],
    }
    out_path = raw_dir / "phase0_pie_schema.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def audit_sequenced_strata(
    drug_df: pd.DataFrame,
    expr_sequenced: pd.DataFrame,
    null_max: float,
    high_min: float,
    min_null: int,
    min_high: int,
    global_null_min_frac: float = 0.80,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Classify drugs into Stratum A (contrastive), B (globally null), and C (multi-target null)."""
    dedup = _as_dataframe(drug_df.drop_duplicates(subset=["drug"])).copy()
    gene_set = set(expr_sequenced.columns.tolist())
    n_seq = int(expr_sequenced.shape[0])

    counts = {
        "n_sequenced_lines_in_depmap": n_seq,
        "n_unique_drugs": int(len(dedup)),
        "stratum_a_contrastive_single_target": 0,
        "stratum_a_unique_targets": 0,
        "stratum_b_globally_null_single_target": 0,
        "stratum_b_unique_targets": 0,
        "stratum_c_multi_target_all_null": 0,
        "ubiquitous_single_target": 0,
    }
    a_targets: set[str] = set()
    b_targets: set[str] = set()
    rows: list[dict[str, Any]] = []

    for _, row in dedup.iterrows():
        drug_name = str(row["drug"])
        targets = parse_targets(row["targets"])
        if not targets:
            continue

        present = [t for t in targets if t in gene_set]
        if len(present) != len(targets):
            continue

        if len(present) == 1:
            t = present[0]
            vals = _as_series(expr_sequenced, t).dropna()
            n_meas = int(len(vals))
            if n_meas == 0:
                continue
            n_null = int((vals <= null_max).sum())
            n_high = int((vals >= high_min).sum())
            null_frac = n_null / n_meas

            if n_null >= min_null and n_high >= min_high:
                stratum = "A_contrastive_single"
                counts["stratum_a_contrastive_single_target"] += 1
                a_targets.add(t)
            elif null_frac >= global_null_min_frac:
                stratum = "B_globally_null_single"
                counts["stratum_b_globally_null_single_target"] += 1
                b_targets.add(t)
            else:
                stratum = "D_ubiquitous_or_mid_single"
                counts["ubiquitous_single_target"] += 1
        else:
            sub = _as_dataframe(expr_sequenced[present])
            max_expr = sub.max(axis=1).dropna()
            n_meas = int(len(max_expr))
            if n_meas == 0:
                continue
            n_null = int((max_expr <= null_max).sum())
            n_high = int((max_expr >= high_min).sum())
            null_frac = n_null / n_meas
            if n_null >= min_null:
                stratum = "C_multi_target_all_null"
                counts["stratum_c_multi_target_all_null"] += 1
            else:
                stratum = "E_multi_target_expressed"

        rows.append(
            {
                "drug": drug_name,
                "targets": ";".join(present),
                "n_targets": len(present),
                "stratum": stratum,
                "n_lines_measured": n_meas,
                "n_null_lines": n_null,
                "n_high_lines": n_high,
                "null_fraction": round(float(null_frac), 4),
            }
        )

    counts["stratum_a_unique_targets"] = len(a_targets)
    counts["stratum_b_unique_targets"] = len(b_targets)
    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["stratum", "n_null_lines", "drug"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
    return out_df, counts


def run_phase0_pie_inspection(cfg: ExperimentConfig) -> dict[str, Any]:
    """Fetch PIE small metadata and re-audit drug strata on the exact sequenced cell lines."""
    raw_dir = cfg.paths.raw_dir
    out_dir = cfg.paths.results_dir / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    pie_schema = fetch_pie_small_metadata(raw_dir)
    meta = json.loads(
        (raw_dir / "pie_tahoe100m/preprocessed/meta.json").read_text(encoding="utf-8")
    )
    ctx_keys = _extract_vocab_keys(meta, ["context_to_id", "contexts", "ctx_to_id", "cell_lines"])

    cell_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/cell_line_metadata.parquet")
    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )

    # Match PIE context keys (typically CVCL_xxxx) against any matching column in cell_line_metadata
    matched_col: str | None = None
    best_overlap = 0
    ctx_set = set(ctx_keys)
    for col in cell_df.columns:
        vals = set(_as_series(cell_df, col).dropna().astype(str).str.strip().tolist())
        overlap = len(ctx_set & vals)
        if overlap > best_overlap:
            best_overlap = overlap
            matched_col = col

    if matched_col is None:
        raise ValueError(
            f"Could not match PIE context keys {ctx_keys[:5]} to cell_line_metadata columns "
            f"{list(cell_df.columns)}"
        )

    col_vals = _as_series(cell_df, matched_col).astype(str).str.strip()
    seq_cells = _as_dataframe(cell_df[col_vals.isin(ctx_keys)]).drop_duplicates(
        subset=["Cell_ID_DepMap"]
    )
    seq_depmap_ids = [
        cid
        for cid in _as_series(seq_cells, "Cell_ID_DepMap").dropna().astype(str).str.strip().tolist()
        if cid in expr_df.index
    ]
    expr_seq = _as_dataframe(expr_df.loc[seq_depmap_ids])

    kcfg = cfg.phase0_kill_test
    strata_df, strata_counts = audit_sequenced_strata(
        drug_df=drug_df,
        expr_sequenced=expr_seq,
        null_max=kcfg.target_null_max_log2_tpm1,
        high_min=kcfg.target_high_min_log2_tpm1,
        min_null=kcfg.min_null_lines_per_drug,
        min_high=kcfg.min_high_lines_per_drug,
    )

    strata_df.to_csv(out_dir / "phase0_sequenced_drug_strata.csv", index=False)
    report: dict[str, Any] = {
        "pie_schema": pie_schema,
        "context_join": {
            "matched_cell_metadata_column": matched_col,
            "n_pie_contexts": len(ctx_keys),
            "n_matched_cell_metadata": best_overlap,
            "n_matched_depmap_expression": len(seq_depmap_ids),
        },
        "sequenced_strata_counts": strata_counts,
    }
    (out_dir / "phase0_pie_inspection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
