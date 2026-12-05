"""Phase 0B Gate 2: Target-null persistence, cross-well replication, and shared subspace audit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_fetch import PIE_REPO_ID, sha256_file
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets

PIE_MATRIX_FILES = [
    "preprocessed/lfc_true.npy",
    "preprocessed/fdr.npy",
]
PERT_DOSE_RE = re.compile(r"^(.+)_([0-9.]+)\s*uM$")


def fetch_pie_matrices(raw_dir: Path) -> dict[str, Any]:
    """Download PIE_tahoe100m lfc_true.npy and fdr.npy (with SHA-256 verification)."""
    pie_dir = raw_dir / "pie_tahoe100m"
    pie_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {}
    for rel_path in PIE_MATRIX_FILES:
        local_path = Path(
            hf_hub_download(
                repo_id=PIE_REPO_ID,
                repo_type="dataset",
                filename=rel_path,
                local_dir=str(pie_dir),
            )
        )
        receipt[rel_path] = {
            "path": str(local_path),
            "bytes": local_path.stat().st_size,
            "sha256": sha256_file(local_path),
        }
    out_path = raw_dir / "phase0_pie_matrices_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def parse_pert_key(pert_key: str) -> tuple[str, float | None]:
    """Split PIE pert key like 'Erlotinib_5.0uM' into (drug_name, dose_uM)."""
    match = PERT_DOSE_RE.match(pert_key.strip())
    if not match:
        return pert_key.strip(), None
    return match.group(1), float(match.group(2))


def cosine_similarity_vec(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity over jointly finite entries; return NaN if degenerate."""
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 50:
        return float("nan")
    av = a[mask].astype(np.float64, copy=False)
    bv = b[mask].astype(np.float64, copy=False)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(av, bv) / denom)


def summarize_subspace_svd(
    matrix: np.ndarray,
    gene_names: list[str],
    top_k_genes: int = 12,
) -> dict[str, Any]:
    """Run mean-centered SVD on active target-null drug profiles and return PC variance/loadings."""
    if matrix.ndim != 2 or matrix.shape[0] < 5:
        return {"n_profiles": int(matrix.shape[0]) if matrix.ndim == 2 else 0, "skipped": True}

    x = np.nan_to_num(matrix.astype(np.float64, copy=False), nan=0.0)
    x_centered = x - x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(x_centered, full_matrices=False)
    var = s**2
    total = float(var.sum())
    if total <= 1e-12:
        return {"n_profiles": int(matrix.shape[0]), "skipped": True}

    evr = var / total
    cum = np.cumsum(evr)

    def _top_loadings(pc_idx: int) -> dict[str, list[str]]:
        if pc_idx >= vt.shape[0]:
            return {"pos": [], "neg": []}
        vec = vt[pc_idx]
        order = np.argsort(vec)
        neg_idx = order[:top_k_genes].tolist()
        pos_idx = order[-top_k_genes:][::-1].tolist()
        return {
            "pos": [gene_names[i] for i in pos_idx],
            "neg": [gene_names[i] for i in neg_idx],
        }

    return {
        "n_profiles": int(matrix.shape[0]),
        "n_genes": int(matrix.shape[1]),
        "pc1_var_frac": round(float(evr[0]), 4),
        "pc1_to_3_cum_var": round(float(cum[min(2, len(cum) - 1)]), 4),
        "pc1_to_5_cum_var": round(float(cum[min(4, len(cum) - 1)]), 4),
        "pc1_to_10_cum_var": round(float(cum[min(9, len(cum) - 1)]), 4),
        "pc1_top_genes": _top_loadings(0),
        "pc2_top_genes": _top_loadings(1),
    }


def _compute_row_stats(
    lfc_mmap: np.ndarray,
    fdr_mmap: np.ndarray,
    fdr_thresh: float = 0.05,
    lfc_thresh: float = 0.5,
    chunk_size: int = 2048,
) -> pd.DataFrame:
    """Compute per-row DEG count and RMS LFC streaming in memory-safe chunks."""
    n_rows = int(lfc_mmap.shape[0])
    n_tested = np.zeros(n_rows, dtype=np.int32)
    n_degs = np.zeros(n_rows, dtype=np.int32)
    rms_lfc = np.zeros(n_rows, dtype=np.float32)
    rms_lfc_sig = np.zeros(n_rows, dtype=np.float32)

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        lfc_blk = np.asarray(lfc_mmap[start:end], dtype=np.float32)
        fdr_blk = np.asarray(fdr_mmap[start:end], dtype=np.float32)

        finite = np.isfinite(lfc_blk)
        tested = finite.sum(axis=1)
        n_tested[start:end] = tested

        sig = (
            finite & np.isfinite(fdr_blk) & (fdr_blk < fdr_thresh) & (np.abs(lfc_blk) >= lfc_thresh)
        )
        n_degs[start:end] = sig.sum(axis=1)

        lfc_zero = np.where(finite, lfc_blk, 0.0)
        denom = np.maximum(tested, 1).astype(np.float32)
        rms_lfc[start:end] = np.sqrt((lfc_zero * lfc_zero).sum(axis=1) / denom)

        sig_lfc = np.where(sig, lfc_blk, 0.0)
        rms_lfc_sig[start:end] = np.sqrt((sig_lfc * sig_lfc).sum(axis=1) / denom)

    return pd.DataFrame(
        {
            "row_idx": np.arange(n_rows, dtype=np.int32),
            "n_tested_genes": n_tested,
            "n_degs": n_degs,
            "rms_lfc": rms_lfc,
            "rms_lfc_sig": rms_lfc_sig,
        }
    )


def _build_well_plate_map(sample_df: pd.DataFrame) -> dict[tuple[str, float], dict[str, Any]]:
    """Map (drug, dose_uM) to unique plates/wells from Tahoe sample_metadata.parquet."""
    out: dict[tuple[str, float], dict[str, Any]] = {}
    for _, row in sample_df.iterrows():
        raw_dc = str(row["drugname_drugconc"])
        # Format in sample_metadata is typically "[('Drug', 5.0, 'uM')]"
        match = re.search(r"\(['\"](.+?)['\"],\s*([0-9.]+),\s*['\"]uM['\"]\)", raw_dc)
        if not match:
            continue
        key = (match.group(1), float(match.group(2)))
        entry = out.setdefault(key, {"plates": set(), "samples": set()})
        entry["plates"].add(str(row["plate"]))
        entry["samples"].add(str(row["sample"]))
    return {
        k: {
            "n_plates": len(v["plates"]),
            "plates": sorted(v["plates"]),
            "n_wells": len(v["samples"]),
        }
        for k, v in out.items()
    }


def run_gate2_kill_test(
    cfg: ExperimentConfig,
    fdr_thresh: float = 0.05,
    lfc_thresh: float = 0.5,
    active_deg_thresh: int = 25,
) -> dict[str, Any]:
    """Execute Phase 0B Gate 2 target-null persistence, cross-well, and SVD subspace audit."""
    raw_dir = cfg.paths.raw_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")
    fdr_mmap = np.load(pie_dir / "fdr.npy", mmap_mode="r")

    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}
    genes = [str(g) for g in meta["genes"]]

    # Map CVCL context -> DepMap ModelID
    cell_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/cell_line_metadata.parquet")
    cell_dedup = _as_dataframe(cell_df.drop_duplicates(subset=["Cell_ID_Cellosaur"]))
    cvcl_to_depmap = dict(
        zip(
            _as_series(cell_dedup, "Cell_ID_Cellosaur").astype(str).str.strip().tolist(),
            _as_series(cell_dedup, "Cell_ID_DepMap").astype(str).str.strip().tolist(),
            strict=True,
        )
    )

    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    expr_genes = set(expr_df.columns.tolist())

    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    drug_dedup = _as_dataframe(drug_df.drop_duplicates(subset=["drug"]))
    drug_to_targets: dict[str, list[str]] = {
        str(row["drug"]): parse_targets(row["targets"]) for _, row in drug_dedup.iterrows()
    }

    strata_df = pd.read_csv(out_dir / "phase0_sequenced_drug_strata.csv")
    drug_to_stratum = dict(
        zip(
            _as_series(strata_df, "drug").astype(str).tolist(),
            _as_series(strata_df, "stratum").astype(str).tolist(),
            strict=True,
        )
    )

    sample_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/sample_metadata.parquet")
    well_plate_map = _build_well_plate_map(sample_df)

    # 1. Stream row-level DEG and RMS LFC stats across all 56,827 rows
    row_stats = _compute_row_stats(
        lfc_mmap=lfc_mmap,
        fdr_mmap=fdr_mmap,
        fdr_thresh=fdr_thresh,
        lfc_thresh=lfc_thresh,
    )
    row_stats["ctx_cvcl"] = [id_to_ctx[int(i)] for i in ctx_ids]
    row_stats["depmap_id"] = [cvcl_to_depmap.get(c, "") for c in row_stats["ctx_cvcl"].tolist()]
    row_stats["pert_key"] = [id_to_pert[int(i)] for i in pert_ids]

    parsed_perts = [parse_pert_key(pk) for pk in row_stats["pert_key"].tolist()]
    row_stats["drug"] = [p[0] for p in parsed_perts]
    row_stats["dose_uM"] = [p[1] for p in parsed_perts]
    row_stats["stratum"] = [
        drug_to_stratum.get(d, "unannotated") for d in row_stats["drug"].tolist()
    ]

    # 2. Assign target expression status per (drug, depmap_id)
    kcfg = cfg.phase0_kill_test
    null_max = kcfg.target_null_max_log2_tpm1
    high_min = kcfg.target_high_min_log2_tpm1
    valid_models = set(expr_df.index.tolist())

    status_list: list[str] = []
    max_target_expr_list: list[float] = []
    for drug_name, depmap_id in zip(
        row_stats["drug"].tolist(), row_stats["depmap_id"].tolist(), strict=True
    ):
        if depmap_id not in valid_models:
            status_list.append("unmapped_cell")
            max_target_expr_list.append(float("nan"))
            continue
        targets = drug_to_targets.get(drug_name, [])
        if not targets or not all(t in expr_genes for t in targets):
            status_list.append("unannotated")
            max_target_expr_list.append(float("nan"))
            continue
        vals = [float(expr_df.at[depmap_id, t]) for t in targets]
        max_v = max(vals)
        min_v = min(vals)
        max_target_expr_list.append(max_v)
        if max_v <= null_max:
            status_list.append("null")
        elif min_v >= high_min:
            status_list.append("high")
        else:
            status_list.append("mid")

    row_stats["target_status"] = status_list
    row_stats["max_target_expr"] = max_target_expr_list

    # 3. Per-(drug, dose) summary for Strata A, B, C, and D/E
    drug_dose_rows: list[dict[str, Any]] = []
    for group_key, grp in row_stats.groupby(["drug", "dose_uM"], dropna=False):
        if not isinstance(group_key, tuple) or len(group_key) != 2:
            raise TypeError(f"Expected (drug, dose_uM) group key, got {group_key!r}")
        drug_name, dose_val = group_key
        stratum = str(_as_series(grp, "stratum").iloc[0])
        null_grp = _as_dataframe(grp[_as_series(grp, "target_status") == "null"])
        high_grp = _as_dataframe(grp[_as_series(grp, "target_status") == "high"])
        all_mapped = _as_dataframe(
            grp[_as_series(grp, "target_status").isin(["null", "mid", "high"])]
        )

        n_null = int(len(null_grp))
        n_high = int(len(high_grp))
        med_null_degs = (
            float(_as_series(null_grp, "n_degs").median()) if n_null > 0 else float("nan")
        )
        med_high_degs = (
            float(_as_series(high_grp, "n_degs").median()) if n_high > 0 else float("nan")
        )
        med_null_rms = (
            float(_as_series(null_grp, "rms_lfc").median()) if n_null > 0 else float("nan")
        )
        med_high_rms = (
            float(_as_series(high_grp, "rms_lfc").median()) if n_high > 0 else float("nan")
        )
        med_all_degs = (
            float(_as_series(all_mapped, "n_degs").median())
            if len(all_mapped) > 0
            else float("nan")
        )

        dose_f = float(dose_val) if pd.notna(dose_val) else float("nan")
        wp = well_plate_map.get(
            (str(drug_name), dose_f), {"n_plates": 0, "plates": [], "n_wells": 0}
        )
        drug_dose_rows.append(
            {
                "drug": str(drug_name),
                "dose_uM": dose_f,
                "stratum": stratum,
                "targets": ";".join(drug_to_targets.get(str(drug_name), [])),
                "n_null_lines": n_null,
                "n_high_lines": n_high,
                "median_null_degs": round(med_null_degs, 2)
                if np.isfinite(med_null_degs)
                else np.nan,
                "median_high_degs": round(med_high_degs, 2)
                if np.isfinite(med_high_degs)
                else np.nan,
                "median_all_degs": round(med_all_degs, 2) if np.isfinite(med_all_degs) else np.nan,
                "median_null_rms_lfc": (
                    round(med_null_rms, 5) if np.isfinite(med_null_rms) else np.nan
                ),
                "median_high_rms_lfc": (
                    round(med_high_rms, 5) if np.isfinite(med_high_rms) else np.nan
                ),
                "null_to_high_rms_ratio": (
                    round(med_null_rms / med_high_rms, 4)
                    if (
                        np.isfinite(med_null_rms) and np.isfinite(med_high_rms) and med_high_rms > 0
                    )
                    else np.nan
                ),
                "plates": ";".join(wp["plates"]),
                "n_wells": int(wp["n_wells"]),
            }
        )

    dd_df = pd.DataFrame(drug_dose_rows)

    # 4. Cross-dose independent-well cosine replication strictly inside target-null lines
    target_null_strata = {
        "A_contrastive_single",
        "B_globally_null_single",
        "C_multi_target_all_null",
    }
    auditable_drugs = sorted(
        _as_series(
            _as_dataframe(dd_df[_as_series(dd_df, "stratum").isin(list(target_null_strata))]),
            "drug",
        )
        .unique()
        .tolist()
    )

    cross_dose_rows: list[dict[str, Any]] = []
    null_mean_profiles: list[np.ndarray] = []
    null_profile_drugs: list[str] = []

    for drug_name in auditable_drugs:
        sub = _as_dataframe(
            row_stats[
                (_as_series(row_stats, "drug") == drug_name)
                & (_as_series(row_stats, "target_status") == "null")
            ]
        )
        if sub.empty:
            continue

        stratum = str(_as_series(sub, "stratum").iloc[0])
        doses = sorted([float(d) for d in _as_series(sub, "dose_uM").dropna().unique().tolist()])
        if len(doses) < 2:
            continue

        # Use highest two doses (typically 0.5 uM vs 5.0 uM) across shared target-null lines
        d_low, d_high = doses[-2], doses[-1]
        sub_low = _as_dataframe(sub[_as_series(sub, "dose_uM") == d_low])
        sub_high = _as_dataframe(sub[_as_series(sub, "dose_uM") == d_high])

        map_low = dict(
            zip(
                _as_series(sub_low, "depmap_id").tolist(),
                _as_series(sub_low, "row_idx").astype(int).tolist(),
                strict=True,
            )
        )
        map_high = dict(
            zip(
                _as_series(sub_high, "depmap_id").tolist(),
                _as_series(sub_high, "row_idx").astype(int).tolist(),
                strict=True,
            )
        )
        shared_lines = sorted(set(map_low) & set(map_high))
        if len(shared_lines) < 3:
            continue

        idx_low = [map_low[cid] for cid in shared_lines]
        idx_high = [map_high[cid] for cid in shared_lines]
        mat_low = np.asarray(lfc_mmap[idx_low], dtype=np.float32)
        mat_high = np.asarray(lfc_mmap[idx_high], dtype=np.float32)

        line_cosines = [
            cosine_similarity_vec(mat_low[i], mat_high[i]) for i in range(len(shared_lines))
        ]
        finite_cos = [c for c in line_cosines if np.isfinite(c)]
        med_line_cos = float(np.median(finite_cos)) if finite_cos else float("nan")

        # Consensus (mean across target-null lines) cross-dose cosine
        mean_low = np.nanmean(mat_low, axis=0)
        mean_high = np.nanmean(mat_high, axis=0)
        consensus_cos = cosine_similarity_vec(mean_low, mean_high)

        med_degs_high = float(_as_series(sub_high, "n_degs").median())
        med_degs_low = float(_as_series(sub_low, "n_degs").median())
        med_rms_high = float(_as_series(sub_high, "rms_lfc").median())

        plates_low = set(well_plate_map.get((drug_name, d_low), {}).get("plates", []))
        plates_high = set(well_plate_map.get((drug_name, d_high), {}).get("plates", []))
        cross_plate = bool(plates_low and plates_high and plates_low.isdisjoint(plates_high))

        is_persistent = (
            med_degs_high >= active_deg_thresh
            and np.isfinite(consensus_cos)
            and consensus_cos >= kcfg.min_cross_well_replicate_cosine
        )
        if med_degs_high >= active_deg_thresh:
            null_mean_profiles.append(mean_high)
            null_profile_drugs.append(drug_name)

        cross_dose_rows.append(
            {
                "drug": drug_name,
                "stratum": stratum,
                "targets": ";".join(drug_to_targets.get(drug_name, [])),
                "dose_low_uM": d_low,
                "dose_high_uM": d_high,
                "cross_plate_doses": cross_plate,
                "n_shared_null_lines": len(shared_lines),
                "median_null_degs_low": round(med_degs_low, 2),
                "median_null_degs_high": round(med_degs_high, 2),
                "median_null_rms_high": round(med_rms_high, 5),
                "median_per_line_cross_dose_cosine": (
                    round(med_line_cos, 4) if np.isfinite(med_line_cos) else np.nan
                ),
                "consensus_cross_dose_cosine": (
                    round(consensus_cos, 4) if np.isfinite(consensus_cos) else np.nan
                ),
                "persistent_target_null": is_persistent,
            }
        )

    cd_df = (
        pd.DataFrame(cross_dose_rows)
        .sort_values(
            by=["persistent_target_null", "median_null_degs_high", "consensus_cross_dose_cosine"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    # 5. Random-drug cross-dose null baseline (same-dose-pair mismatch across unrelated drugs)
    rng = np.random.default_rng(cfg.seed)
    random_cosines: list[float] = []
    if len(null_mean_profiles) >= 6:
        n_prof = len(null_mean_profiles)
        for _ in range(min(500, n_prof * (n_prof - 1) // 2)):
            i, j = rng.choice(n_prof, size=2, replace=False)
            if drug_to_targets.get(null_profile_drugs[int(i)]) == drug_to_targets.get(
                null_profile_drugs[int(j)]
            ):
                continue
            c = cosine_similarity_vec(null_mean_profiles[int(i)], null_mean_profiles[int(j)])
            if np.isfinite(c):
                random_cosines.append(c)

    # 6. SVD shared subspace across active target-null drug profiles
    svd_summary = (
        summarize_subspace_svd(np.vstack(null_mean_profiles), genes)
        if len(null_mean_profiles) >= 5
        else {"n_profiles": len(null_mean_profiles), "skipped": True}
    )

    n_auditable = int(len(cd_df))
    n_persistent = int(_as_series(cd_df, "persistent_target_null").sum()) if n_auditable > 0 else 0
    persistent_frac = (n_persistent / n_auditable) if n_auditable > 0 else 0.0

    stratum_breakdown: dict[str, dict[str, Any]] = {}
    for st, grp in cd_df.groupby("stratum"):
        n_st = int(len(grp))
        n_act = int((_as_series(grp, "median_null_degs_high") >= active_deg_thresh).sum())
        n_pers = int(_as_series(grp, "persistent_target_null").sum())
        stratum_breakdown[str(st)] = {
            "n_drugs": n_st,
            "n_active_ge_thresh_degs": n_act,
            "n_persistent_cross_dose": n_pers,
            "persistent_fraction": round(n_pers / n_st, 4) if n_st > 0 else 0.0,
            "median_null_degs_high": round(
                float(_as_series(grp, "median_null_degs_high").median()), 2
            ),
            "median_consensus_cosine": round(
                float(_as_series(grp, "consensus_cross_dose_cosine").median()), 4
            ),
        }

    # Positive-control benchmark: ubiquitous single-target drugs at 5.0 uM
    ubiq_5 = _as_dataframe(
        dd_df[
            (_as_series(dd_df, "stratum") == "D_ubiquitous_or_mid_single")
            & (_as_series(dd_df, "dose_uM") == 5.0)
        ]
    )

    gate2_passed = persistent_frac >= kcfg.min_target_null_persistent_fraction

    summary: dict[str, Any] = {
        "gate2_passed": gate2_passed,
        "gate2_threshold_persistent_frac": kcfg.min_target_null_persistent_fraction,
        "active_deg_threshold": active_deg_thresh,
        "fdr_threshold": fdr_thresh,
        "lfc_threshold": lfc_thresh,
        "overall_target_null_audit": {
            "n_auditable_drugs_strata_abc": n_auditable,
            "n_persistent_target_null_drugs": n_persistent,
            "persistent_fraction": round(persistent_frac, 4),
            "n_active_ge_thresh_degs": len(null_mean_profiles),
            "random_unrelated_drug_cosine_median": (
                round(float(np.median(random_cosines)), 4) if random_cosines else None
            ),
            "random_unrelated_drug_cosine_p90": (
                round(float(np.quantile(random_cosines, 0.90)), 4) if random_cosines else None
            ),
        },
        "stratum_breakdown": stratum_breakdown,
        "ubiquitous_5uM_reference": {
            "n_drugs": int(len(ubiq_5)),
            "median_all_degs": (
                round(float(_as_series(ubiq_5, "median_all_degs").median()), 2)
                if not ubiq_5.empty
                else None
            ),
            "pct_ge_25_degs": (
                round(float((_as_series(ubiq_5, "median_all_degs") >= active_deg_thresh).mean()), 4)
                if not ubiq_5.empty
                else None
            ),
        },
        "target_null_shared_subspace_svd": svd_summary,
        "top_15_persistent_target_null_drugs": cd_df.head(15).to_dict(orient="records"),
    }

    dd_df.to_csv(out_dir / "phase0_gate2_drug_dose_stats.csv", index=False)
    cd_df.to_csv(out_dir / "phase0_gate2_cross_dose_audit.csv", index=False)
    (out_dir / "phase0_gate2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
