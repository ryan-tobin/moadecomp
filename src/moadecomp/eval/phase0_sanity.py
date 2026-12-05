"""Phase 0B-Sanity: Expressed-gene filtering, drug-centering, and NR3C1 positive control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_fetch import PIE_REPO_ID, sha256_file
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets
from moadecomp.eval.phase0_gate2 import (
    cosine_similarity_vec,
    parse_pert_key,
    summarize_subspace_svd,
)

PC1_SUSPECT_GENES = ["MRGPRF", "HRH3", "OPN5", "HBZ", "MYBPC2", "DAZL", "CLCNKA"]
NR3C1_CANONICAL_TARGETS = ["FKBP5", "TSC22D3", "SGK1", "PER1", "ZBTB16", "ERRFI1"]


def fetch_ctrl_means(raw_dir: Path) -> Path:
    """Download PIE_tahoe100m preprocessed/ctrl_means.npy (3.46 MB)."""
    pie_dir = raw_dir / "pie_tahoe100m"
    pie_dir.mkdir(parents=True, exist_ok=True)
    local_path = Path(
        hf_hub_download(
            repo_id=PIE_REPO_ID,
            repo_type="dataset",
            filename="preprocessed/ctrl_means.npy",
            local_dir=str(pie_dir),
        )
    )
    receipt_path = raw_dir / "phase0_ctrl_means_receipt.json"
    receipt = {
        "file": "preprocessed/ctrl_means.npy",
        "path": str(local_path),
        "bytes": local_path.stat().st_size,
        "sha256": sha256_file(local_path),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return local_path


def run_phase0_sanity_audit(
    cfg: ExperimentConfig,
    expr_min_ctrl_mean: float = 0.1,
    fdr_thresh: float = 0.05,
    lfc_thresh: float = 0.5,
    active_deg_thresh: int = 25,
) -> dict[str, Any]:
    """Audit ctrl_means artifact, expressed-gene DEGs, drug-centered cosines, and NR3C1 control."""
    raw_dir = cfg.paths.raw_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctrl_path = pie_dir / "ctrl_means.npy"
    if not ctrl_path.exists():
        fetch_ctrl_means(raw_dir)

    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    ctrl_means = np.load(ctrl_path, allow_pickle=False)  # expected shape (n_ctx, n_genes)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")
    fdr_mmap = np.load(pie_dir / "fdr.npy", mmap_mode="r")

    genes = [str(g) for g in meta["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}

    # 1. Inspect ctrl_means shape & values for suspect PC1 genes vs overall distribution
    ctrl_2d = np.asarray(ctrl_means, dtype=np.float64)
    median_ctrl_per_gene = np.nanmedian(ctrl_2d, axis=0)
    suspect_ctrl = {
        g: round(float(median_ctrl_per_gene[gene_to_idx[g]]), 6)
        for g in PC1_SUSPECT_GENES
        if g in gene_to_idx
    }
    ctrl_quantiles = {
        f"q{int(q * 100)}": round(float(np.nanquantile(median_ctrl_per_gene, q)), 6)
        for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
    }
    # Global expressed-gene mask: median ctrl_mean >= threshold across contexts
    expressed_gene_mask = np.isfinite(median_ctrl_per_gene) & (
        median_ctrl_per_gene >= expr_min_ctrl_mean
    )
    expressed_gene_idx = np.where(expressed_gene_mask)[0]
    expressed_genes = [genes[int(i)] for i in expressed_gene_idx.tolist()]

    # Map CVCL -> DepMap and load target strata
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
    valid_models = set(expr_df.index.tolist())

    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    drug_dedup = _as_dataframe(drug_df.drop_duplicates(subset=["drug"]))
    drug_to_targets = {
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

    # 2. Load expressed-gene submatrix (N x G_expr) into float32 (~0.8-1.5 GB) for exact diagnostics
    n_rows = int(lfc_mmap.shape[0])
    n_expr = int(len(expressed_gene_idx))
    lfc_expr = np.empty((n_rows, n_expr), dtype=np.float32)
    deg_all_counts = np.zeros(n_rows, dtype=np.int32)
    deg_expr_counts = np.zeros(n_rows, dtype=np.int32)
    deg_expr_strict_counts = np.zeros(n_rows, dtype=np.int32)
    rms_expr = np.zeros(n_rows, dtype=np.float32)

    # Strict cell-line-specific expressed mask on the expressed subset
    ctrl_sub = np.asarray(ctrl_2d[:, expressed_gene_idx], dtype=np.float32)
    chunk_size = 2048
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        lfc_blk = np.asarray(lfc_mmap[start:end], dtype=np.float32)
        fdr_blk = np.asarray(fdr_mmap[start:end], dtype=np.float32)

        sig_all = (
            np.isfinite(lfc_blk)
            & np.isfinite(fdr_blk)
            & (fdr_blk < fdr_thresh)
            & (np.abs(lfc_blk) >= lfc_thresh)
        )
        deg_all_counts[start:end] = sig_all.sum(axis=1)

        lfc_sub = lfc_blk[:, expressed_gene_idx]
        fdr_sub = fdr_blk[:, expressed_gene_idx]
        lfc_expr[start:end] = lfc_sub

        row_ctx = ctx_ids[start:end]
        row_ctrl = ctrl_sub[row_ctx]
        fin_sub = np.isfinite(lfc_sub) & np.isfinite(fdr_sub)
        sig_sub = fin_sub & (fdr_sub < fdr_thresh) & (np.abs(lfc_sub) >= lfc_thresh)
        deg_expr_counts[start:end] = sig_sub.sum(axis=1)
        deg_expr_strict_counts[start:end] = (sig_sub & (row_ctrl >= 0.5)).sum(axis=1)

        lfc_z = np.where(np.isfinite(lfc_sub), lfc_sub, 0.0)
        denom = np.maximum(np.isfinite(lfc_sub).sum(axis=1), 1).astype(np.float32)
        rms_expr[start:end] = np.sqrt((lfc_z * lfc_z).sum(axis=1) / denom)

    # 3. Drug-center per context (remove shared DMSO-control denominator offset per cell line!)
    lfc_centered = np.empty_like(lfc_expr)
    for cid in np.unique(ctx_ids).tolist():
        mask = ctx_ids == int(cid)
        sub = lfc_expr[mask]
        mean_vec = np.nanmean(sub, axis=0, keepdims=True)
        lfc_centered[mask] = sub - mean_vec

    # Build row metadata DataFrame
    meta_rows = pd.DataFrame(
        {
            "row_idx": np.arange(n_rows, dtype=np.int32),
            "ctx_id": ctx_ids.astype(np.int32),
            "ctx_cvcl": [id_to_ctx[int(i)] for i in ctx_ids],
            "pert_key": [id_to_pert[int(i)] for i in pert_ids],
            "n_degs_all": deg_all_counts,
            "n_degs_expr_01": deg_expr_counts,
            "n_degs_expr_05": deg_expr_strict_counts,
            "rms_expr": rms_expr,
        }
    )
    meta_rows["depmap_id"] = [
        cvcl_to_depmap.get(c, "") for c in _as_series(meta_rows, "ctx_cvcl").tolist()
    ]
    parsed = [parse_pert_key(pk) for pk in _as_series(meta_rows, "pert_key").tolist()]
    meta_rows["drug"] = [p[0] for p in parsed]
    meta_rows["dose_uM"] = [p[1] for p in parsed]
    meta_rows["stratum"] = [
        drug_to_stratum.get(d, "unannotated") for d in _as_series(meta_rows, "drug").tolist()
    ]

    kcfg = cfg.phase0_kill_test
    statuses: list[str] = []
    for d, mid in zip(
        _as_series(meta_rows, "drug").tolist(),
        _as_series(meta_rows, "depmap_id").tolist(),
        strict=True,
    ):
        if mid not in valid_models:
            statuses.append("unmapped_cell")
            continue
        tlist = drug_to_targets.get(d, [])
        if not tlist or not all(t in expr_genes for t in tlist):
            statuses.append("unannotated")
            continue
        vals = [float(expr_df.at[mid, t]) for t in tlist]
        if max(vals) <= kcfg.target_null_max_log2_tpm1:
            statuses.append("null")
        elif min(vals) >= kcfg.target_high_min_log2_tpm1:
            statuses.append("high")
        else:
            statuses.append("mid")
    meta_rows["target_status"] = statuses

    # 4. Positive control: Dexamethasone (5.0 uM) in NR3C1-high vs NR3C1-null lines
    dex_sub = _as_dataframe(
        meta_rows[
            (_as_series(meta_rows, "drug") == "Dexamethasone")
            & (_as_series(meta_rows, "dose_uM") == 5.0)
        ]
    )
    dex_high = _as_dataframe(dex_sub[_as_series(dex_sub, "target_status") == "high"])
    dex_null = _as_dataframe(dex_sub[_as_series(dex_sub, "target_status") == "null"])
    expr_idx_map = {g: i for i, g in enumerate(expressed_genes)}
    dex_gene_check: dict[str, dict[str, float]] = {}
    for g in NR3C1_CANONICAL_TARGETS:
        if g not in expr_idx_map:
            continue
        gi = expr_idx_map[g]
        h_idx = _as_series(dex_high, "row_idx").astype(int).tolist()
        n_idx = _as_series(dex_null, "row_idx").astype(int).tolist()
        dex_gene_check[g] = {
            "mean_lfc_nr3c1_high": round(float(np.nanmean(lfc_expr[h_idx, gi])), 4),
            "mean_lfc_nr3c1_null": round(float(np.nanmean(lfc_expr[n_idx, gi])), 4),
        }

    dex_control = {
        "n_nr3c1_high_lines": int(len(dex_high)),
        "n_nr3c1_null_lines": int(len(dex_null)),
        "median_degs_expr01_high": round(float(_as_series(dex_high, "n_degs_expr_01").median()), 2),
        "median_degs_expr01_null": round(float(_as_series(dex_null, "n_degs_expr_01").median()), 2),
        "median_degs_expr05_high": round(float(_as_series(dex_high, "n_degs_expr_05").median()), 2),
        "median_degs_expr05_null": round(float(_as_series(dex_null, "n_degs_expr_05").median()), 2),
        "canonical_nr3c1_genes": dex_gene_check,
    }

    # 5. Re-evaluate Strata A+B+C cross-dose replication on expressed & drug-centered LFCs
    target_null_strata = [
        "A_contrastive_single",
        "B_globally_null_single",
        "C_multi_target_all_null",
    ]
    auditable_drugs = sorted(
        _as_series(
            _as_dataframe(meta_rows[_as_series(meta_rows, "stratum").isin(target_null_strata)]),
            "drug",
        )
        .unique()
        .tolist()
    )

    centered_rows: list[dict[str, Any]] = []
    active_centered_profiles: list[np.ndarray] = []
    active_centered_drugs: list[str] = []

    for drug_name in auditable_drugs:
        sub = _as_dataframe(
            meta_rows[
                (_as_series(meta_rows, "drug") == drug_name)
                & (_as_series(meta_rows, "target_status") == "null")
            ]
        )
        doses = sorted([float(d) for d in _as_series(sub, "dose_uM").dropna().unique().tolist()])
        if len(doses) < 2:
            continue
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
        shared = sorted(set(map_low) & set(map_high))
        if len(shared) < 3:
            continue

        idx_low = [map_low[c] for c in shared]
        idx_high = [map_high[c] for c in shared]

        raw_cos = cosine_similarity_vec(
            np.nanmean(lfc_expr[idx_low], axis=0),
            np.nanmean(lfc_expr[idx_high], axis=0),
        )
        mean_c_low = np.nanmean(lfc_centered[idx_low], axis=0)
        mean_c_high = np.nanmean(lfc_centered[idx_high], axis=0)
        centered_cos = cosine_similarity_vec(mean_c_low, mean_c_high)

        line_c_cos = [
            cosine_similarity_vec(lfc_centered[il], lfc_centered[ih])
            for il, ih in zip(idx_low, idx_high, strict=True)
        ]
        fin_line = [c for c in line_c_cos if np.isfinite(c)]
        med_line_c_cos = float(np.median(fin_line)) if fin_line else float("nan")

        med_degs_01 = float(_as_series(sub_high, "n_degs_expr_01").median())
        med_degs_05 = float(_as_series(sub_high, "n_degs_expr_05").median())
        med_degs_all = float(_as_series(sub_high, "n_degs_all").median())
        med_rms_e = float(_as_series(sub_high, "rms_expr").median())

        is_true_persistent = (
            med_degs_01 >= active_deg_thresh
            and np.isfinite(centered_cos)
            and centered_cos >= kcfg.min_cross_well_replicate_cosine
        )
        if is_true_persistent:
            active_centered_profiles.append(mean_c_high)
            active_centered_drugs.append(drug_name)

        centered_rows.append(
            {
                "drug": drug_name,
                "stratum": str(_as_series(sub, "stratum").iloc[0]),
                "targets": ";".join(drug_to_targets.get(drug_name, [])),
                "n_shared_null_lines": len(shared),
                "median_degs_all_genes": round(med_degs_all, 1),
                "median_degs_expr01": round(med_degs_01, 1),
                "median_degs_expr05": round(med_degs_05, 1),
                "median_rms_expr01": round(med_rms_e, 5),
                "raw_expr_cross_dose_cos": round(raw_cos, 4) if np.isfinite(raw_cos) else np.nan,
                "centered_expr_cross_dose_cos": (
                    round(centered_cos, 4) if np.isfinite(centered_cos) else np.nan
                ),
                "median_per_line_centered_cos": (
                    round(med_line_c_cos, 4) if np.isfinite(med_line_c_cos) else np.nan
                ),
                "true_persistent_target_null": is_true_persistent,
            }
        )

    res_df = (
        pd.DataFrame(centered_rows)
        .sort_values(
            by=[
                "true_persistent_target_null",
                "centered_expr_cross_dose_cos",
                "median_degs_expr05",
            ],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    # Random unrelated-drug cosine AFTER centering on expressed genes
    rng = np.random.default_rng(cfg.seed)
    all_drug_means: list[tuple[str, np.ndarray]] = []
    for drug_name in auditable_drugs:
        sub_h = _as_dataframe(
            meta_rows[
                (_as_series(meta_rows, "drug") == drug_name)
                & (_as_series(meta_rows, "target_status") == "null")
                & (_as_series(meta_rows, "dose_uM") == 5.0)
            ]
        )
        if len(sub_h) >= 3:
            idxs = _as_series(sub_h, "row_idx").astype(int).tolist()
            all_drug_means.append((drug_name, np.nanmean(lfc_centered[idxs], axis=0)))

    rand_centered: list[float] = []
    if len(all_drug_means) >= 6:
        for _ in range(500):
            i, j = rng.choice(len(all_drug_means), size=2, replace=False)
            d1, v1 = all_drug_means[int(i)]
            d2, v2 = all_drug_means[int(j)]
            if drug_to_targets.get(d1) == drug_to_targets.get(d2):
                continue
            c = cosine_similarity_vec(v1, v2)
            if np.isfinite(c):
                rand_centered.append(c)

    svd_expr = (
        summarize_subspace_svd(np.vstack(active_centered_profiles), expressed_genes)
        if len(active_centered_profiles) >= 5
        else {"n_profiles": len(active_centered_profiles), "skipped": True}
    )

    n_tot = int(len(res_df))
    n_true = int(_as_series(res_df, "true_persistent_target_null").sum()) if n_tot > 0 else 0

    summary: dict[str, Any] = {
        "ctrl_means_shape": list(ctrl_2d.shape),
        "ctrl_means_quantiles_across_genes": ctrl_quantiles,
        "suspect_pc1_genes_median_ctrl_mean": suspect_ctrl,
        "n_genes_total": len(genes),
        "n_genes_expressed_ge_01": n_expr,
        "median_degs_drop_all_to_expr01_to_expr05": {
            "all_18151_genes": round(
                float(_as_series(res_df, "median_degs_all_genes").median()), 1
            ),
            "expressed_ge_01": round(float(_as_series(res_df, "median_degs_expr01").median()), 1),
            "expressed_ge_05": round(float(_as_series(res_df, "median_degs_expr05").median()), 1),
        },
        "dexamethasone_nr3c1_positive_control": dex_control,
        "expressed_centered_gate2": {
            "n_auditable_drugs": n_tot,
            "n_true_persistent": n_true,
            "true_persistent_fraction": round(n_true / n_tot, 4) if n_tot > 0 else 0.0,
            "median_self_centered_cosine": round(
                float(_as_series(res_df, "centered_expr_cross_dose_cos").median()), 4
            ),
            "random_unrelated_centered_cosine_median": (
                round(float(np.median(rand_centered)), 4) if rand_centered else None
            ),
            "random_unrelated_centered_cosine_p90": (
                round(float(np.quantile(rand_centered, 0.90)), 4) if rand_centered else None
            ),
        },
        "expressed_centered_svd": svd_expr,
        "top_15_true_persistent_drugs": res_df.head(15).to_dict(orient="records"),
        "bottom_10_drugs": res_df.tail(10).to_dict(orient="records"),
    }

    res_df.to_csv(out_dir / "phase0_sanity_expressed_centered.csv", index=False)
    (out_dir / "phase0_sanity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
