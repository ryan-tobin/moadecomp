"""Phase 0C Gate 3: Cross-modality Replogle Perturb-seq target retrieval ablation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets
from moadecomp.eval.phase0_gate2 import _build_well_plate_map, parse_pert_key


def orthogonal_project_out(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project out orthonormal row basis (k, d) from vector (d,)."""
    if basis.size == 0:
        return vec.copy()
    coeffs = basis @ vec
    return vec - coeffs @ basis


def fit_subspace_basis(profiles: np.ndarray, k: int, center: bool = True) -> np.ndarray:
    """Fit top-k orthonormal right singular vectors from profile matrix."""
    if k <= 0 or profiles.ndim != 2 or profiles.shape[0] < 2:
        return np.empty((0, profiles.shape[1] if profiles.ndim == 2 else 0), dtype=np.float64)
    x = np.nan_to_num(profiles.astype(np.float64, copy=False), nan=0.0)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    k_eff = min(k, int(vt.shape[0]))
    return np.asarray(vt[:k_eff], dtype=np.float64)


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap mean difference (a - b) with 95% CI and two-sided p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    return {
        "mean_diff": round(obs, 5),
        "ci95_lo": round(float(ci_lo), 5),
        "ci95_hi": round(float(ci_hi), 5),
        "p_two_sided": round(min(p_two, 1.0), 5),
    }


def _load_replogle_bulk_matrix(
    h5ad_path: Path,
) -> tuple[np.ndarray, list[str], list[str], int]:
    """Load Replogle pseudobulk .h5ad, dropping degenerate zero-norm target rows."""
    adata = ad.read_h5ad(h5ad_path)
    x_raw = adata.X
    if x_raw is None:
        raise ValueError(f"Empty .X matrix in {h5ad_path}")
    to_array = getattr(x_raw, "toarray", None)
    x_dense = np.asarray(
        to_array() if callable(to_array) else x_raw,
        dtype=np.float32,
    )
    obs_df = adata.obs if isinstance(adata.obs, pd.DataFrame) else adata.obs.to_memory()
    var_df = adata.var if isinstance(adata.var, pd.DataFrame) else adata.var.to_memory()

    target_syms: list[str]
    if "gene" in obs_df.columns:
        target_syms = _as_series(obs_df, "gene").astype(str).str.upper().tolist()
    else:
        target_syms = []
        for idx_name in obs_df.index.astype(str).tolist():
            parts = idx_name.split("_")
            sym = parts[1] if len(parts) >= 2 and parts[0].isdigit() else parts[0]
            target_syms.append(sym.upper())

    if "gene_name" in var_df.columns:
        gene_syms = _as_series(var_df, "gene_name").astype(str).str.upper().tolist()
    elif "gene_symbol" in var_df.columns:
        gene_syms = _as_series(var_df, "gene_symbol").astype(str).str.upper().tolist()
    else:
        gene_syms = [str(g).upper() for g in var_df.index.tolist()]

    grouped: dict[str, list[int]] = {}
    for i, sym in enumerate(target_syms):
        if sym in {"NON-TARGETING", "NTC", "CONTROL", "NAN", ""}:
            continue
        grouped.setdefault(sym, []).append(i)

    valid_targets: list[str] = []
    valid_rows: list[np.ndarray] = []
    n_dropped_zero = 0
    for t in sorted(grouped):
        row = np.nanmean(x_dense[grouped[t]], axis=0)
        row_clean = np.nan_to_num(row, nan=0.0)
        if float(np.linalg.norm(row_clean)) <= 1e-6:
            n_dropped_zero += 1
            continue
        valid_targets.append(t)
        valid_rows.append(row_clean.astype(np.float32))

    collapsed = np.vstack(valid_rows)
    return collapsed, valid_targets, gene_syms, n_dropped_zero


def _row_l2_normalize(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize rows and return (normed_matrix, valid_nonzero_mask)."""
    x = np.nan_to_num(mat.astype(np.float64, copy=False), nan=0.0)
    norms = np.linalg.norm(x, axis=1)
    valid = norms > 1e-6
    safe_norms = np.where(valid, norms, 1.0)[:, None]
    return x / safe_norms, valid


def _rank_target_cosine(
    query_vec: np.ndarray,
    ref_normed: np.ndarray,
    target_idx: int,
) -> tuple[float, float, int]:
    """Return (percentile_rank [0..1, higher=better], cosine, 1-based rank) of true target."""
    q = np.nan_to_num(query_vec.astype(np.float64, copy=False), nan=0.0)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        return 0.5, 0.0, int(ref_normed.shape[0] // 2)
    sims = ref_normed @ (q / q_norm)
    target_sim = float(sims[target_idx])
    rank_1based = int((sims > target_sim).sum()) + 1
    pct_rank = 1.0 - (rank_1based - 1) / max(int(len(sims)) - 1, 1)
    return pct_rank, target_sim, rank_1based


def run_gate3_replogle_ablation(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    subspace_ks: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate C0/C1/C2/C3_on_C1/C3_on_C2 target retrieval in Replogle K562 Perturb-seq."""
    ks = subspace_ks or [1, 3, 5, 10]
    raw_dir = cfg.paths.raw_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    rep_path = raw_dir / "replogle2022/K562_gwps_normalized_bulk_01.h5ad"
    rep_mat, rep_targets, rep_genes, n_rep_zero_full = _load_replogle_bulk_matrix(rep_path)
    rep_gene_to_idx = {g: i for i, g in enumerate(rep_genes)}

    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    ctrl_means = np.load(pie_dir / "ctrl_means.npy", allow_pickle=False)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")

    pie_genes = [str(g).upper() for g in meta["genes"]]
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}

    shared_all_pairs = [
        (i, rep_gene_to_idx[g]) for i, g in enumerate(pie_genes) if g in rep_gene_to_idx
    ]
    pie_idx_all = np.array([p[0] for p in shared_all_pairs], dtype=np.int32)
    rep_idx_all = np.array([p[1] for p in shared_all_pairs], dtype=np.int32)

    median_ctrl = np.nanmedian(np.asarray(ctrl_means, dtype=np.float64), axis=0)
    shared_expr_pairs = [
        (i, rep_gene_to_idx[g])
        for i, g in enumerate(pie_genes)
        if g in rep_gene_to_idx
        and np.isfinite(median_ctrl[i])
        and float(median_ctrl[i]) >= expr_min_ctrl_mean
    ]
    pie_idx_expr = np.array([p[0] for p in shared_expr_pairs], dtype=np.int32)
    rep_idx_expr = np.array([p[1] for p in shared_expr_pairs], dtype=np.int32)

    # Filter Replogle rows to strictly non-zero in BOTH all-shared and expressed-shared spaces
    rep_all_norm_raw, valid_all = _row_l2_normalize(rep_mat[:, rep_idx_all])
    rep_expr_norm_raw, valid_expr = _row_l2_normalize(rep_mat[:, rep_idx_expr])
    valid_both = valid_all & valid_expr
    n_rep_zero_shared = int((~valid_both).sum())

    rep_all_norm = rep_all_norm_raw[valid_both]
    rep_expr_norm = rep_expr_norm_raw[valid_both]
    valid_rep_targets = [
        t for t, keep in zip(rep_targets, valid_both.tolist(), strict=True) if keep
    ]
    rep_target_to_idx = {t: i for i, t in enumerate(valid_rep_targets)}

    # Load plate mapping, DepMap expression, and drug targets
    sample_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/sample_metadata.parquet")
    well_plate_map = _build_well_plate_map(sample_df)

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
    valid_models = set(expr_df.index.tolist())
    depmap_genes = set(expr_df.columns.tolist())

    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    drug_dedup = _as_dataframe(drug_df.drop_duplicates(subset=["drug"]))
    drug_to_targets = {
        str(row["drug"]): parse_targets(row["targets"]) for _, row in drug_dedup.iterrows()
    }

    pert_keys = [id_to_pert[int(i)] for i in pert_ids]
    parsed = [parse_pert_key(pk) for pk in pert_keys]
    row_drugs = [p[0] for p in parsed]
    row_doses = [p[1] for p in parsed]
    dose_mask = np.array([d is not None and abs(float(d) - dose_uM) < 1e-6 for d in row_doses])
    dose_rows = np.where(dose_mask)[0]

    lfc_all_dose = np.asarray(lfc_mmap[dose_rows][:, pie_idx_all], dtype=np.float32)
    lfc_expr_dose = np.asarray(lfc_mmap[dose_rows][:, pie_idx_expr], dtype=np.float32)
    ctx_dose = ctx_ids[dose_rows].astype(np.int32)
    drugs_dose = [row_drugs[int(r)] for r in dose_rows.tolist()]

    plates_dose: list[str] = []
    for d in drugs_dose:
        wp = well_plate_map.get((d, float(dose_uM)))
        if not wp or not wp["plates"]:
            plates_dose.append("UNKNOWN")
        elif len(wp["plates"]) == 1:
            plates_dose.append(str(wp["plates"][0]))
        else:
            plates_dose.append("MULTI:" + "+".join(wp["plates"]))

    # C2: within-(context, plate) centering across all drugs
    lfc_pc_dose = np.empty_like(lfc_expr_dose)
    g_df = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_id": ctx_dose,
            "plate": plates_dose,
        }
    )
    for _, grp in g_df.groupby(["ctx_id", "plate"], sort=False):
        idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
        sub = lfc_expr_dose[idxs]
        if len(idxs) >= 5:
            lfc_pc_dose[idxs] = sub - np.nanmean(sub, axis=0, keepdims=True)
        else:
            c_mask = ctx_dose == int(_as_series(grp, "ctx_id").iloc[0])
            lfc_pc_dose[idxs] = sub - np.nanmean(lfc_expr_dose[c_mask], axis=0, keepdims=True)

    local_df = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(c)] for c in ctx_dose.tolist()],
            "drug": drugs_dose,
        }
    )
    local_df["depmap_id"] = [
        cvcl_to_depmap.get(c, "") for c in _as_series(local_df, "ctx_cvcl").tolist()
    ]

    # Build BOTH target-null pools: uncentered C1 (captures shared DMSO + stress!) and C2 (stress)
    kcfg = cfg.phase0_kill_test
    null_c1_vecs: list[np.ndarray] = []
    null_c2_vecs: list[np.ndarray] = []
    null_pool_targets: list[set[str]] = []
    null_pool_drugs: list[str] = []

    for d_name, grp in local_df.groupby("drug", sort=False):
        d_str = str(d_name)
        tlist = drug_to_targets.get(d_str, [])
        if not tlist or not all(t in depmap_genes for t in tlist):
            continue
        null_idxs: list[int] = []
        for l_idx, mid in zip(
            _as_series(grp, "local_idx").astype(int).tolist(),
            _as_series(grp, "depmap_id").tolist(),
            strict=True,
        ):
            if mid in valid_models:
                vals = [float(expr_df.at[mid, t]) for t in tlist]
                if max(vals) <= kcfg.target_null_max_log2_tpm1:
                    null_idxs.append(l_idx)
        if len(null_idxs) >= 5:
            null_c1_vecs.append(np.nanmean(lfc_expr_dose[null_idxs], axis=0))
            null_c2_vecs.append(np.nanmean(lfc_pc_dose[null_idxs], axis=0))
            null_pool_targets.append(set(tlist))
            null_pool_drugs.append(d_str)

    null_c1_mat = np.vstack(null_c1_vecs)
    null_c2_mat = np.vstack(null_c2_vecs)

    eval_rows: list[dict[str, Any]] = []
    for d_name, grp in local_df.groupby("drug", sort=True):
        d_str = str(d_name)
        tlist = drug_to_targets.get(d_str, [])
        if len(tlist) != 1:
            continue
        target = tlist[0]
        if target not in rep_target_to_idx:
            continue
        t_idx = rep_target_to_idx[target]

        all_idxs = _as_series(grp, "local_idx").astype(int).tolist()
        expr_idxs: list[int] = []
        for l_idx, mid in zip(all_idxs, _as_series(grp, "depmap_id").tolist(), strict=True):
            if mid in valid_models and target in depmap_genes:
                if float(expr_df.at[mid, target]) > kcfg.target_null_max_log2_tpm1:
                    expr_idxs.append(l_idx)
        use_idxs = expr_idxs if len(expr_idxs) >= 5 else all_idxs
        used_expressing = len(expr_idxs) >= 5

        v_c0 = np.nanmean(lfc_all_dose[use_idxs], axis=0)
        v_c1 = np.nanmean(lfc_expr_dose[use_idxs], axis=0)
        v_c2 = np.nanmean(lfc_pc_dose[use_idxs], axis=0)

        p0, s0, r0 = _rank_target_cosine(v_c0, rep_all_norm, t_idx)
        p1, s1, r1 = _rank_target_cosine(v_c1, rep_expr_norm, t_idx)
        p2, s2, r2 = _rank_target_cosine(v_c2, rep_expr_norm, t_idx)

        rec: dict[str, Any] = {
            "drug": d_str,
            "target": target,
            "used_target_expressing_lines": used_expressing,
            "n_lines_used": len(use_idxs),
            "c0_raw_pct": round(p0, 5),
            "c0_raw_rank": r0,
            "c0_raw_cos": round(s0, 5),
            "c1_expr_pct": round(p1, 5),
            "c1_expr_rank": r1,
            "c1_expr_cos": round(s1, 5),
            "c2_plate_centered_pct": round(p2, 5),
            "c2_plate_centered_rank": r2,
            "c2_plate_centered_cos": round(s2, 5),
        }

        keep_mask = [
            (pdrug != d_str) and (target not in ptargets)
            for pdrug, ptargets in zip(null_pool_drugs, null_pool_targets, strict=True)
        ]
        # C3_on_C1: uncentered SVD on target-null C1 profiles removes shared DMSO + generic stress!
        train_null_c1 = null_c1_mat[keep_mask]
        train_null_c2 = null_c2_mat[keep_mask]
        v_c1_clean = np.nan_to_num(v_c1.astype(np.float64), nan=0.0)
        v_c2_clean = np.nan_to_num(v_c2.astype(np.float64), nan=0.0)

        for k in ks:
            basis_c1 = fit_subspace_basis(train_null_c1, k=k, center=False)
            v_c3_c1 = orthogonal_project_out(v_c1_clean, basis_c1)
            pk1, sk1, rk1 = _rank_target_cosine(v_c3_c1, rep_expr_norm, t_idx)
            rec[f"c3_on_c1_k{k}_pct"] = round(pk1, 5)
            rec[f"c3_on_c1_k{k}_rank"] = rk1
            rec[f"c3_on_c1_k{k}_cos"] = round(sk1, 5)

            basis_c2 = fit_subspace_basis(train_null_c2, k=k, center=True)
            v_c3_c2 = orthogonal_project_out(v_c2_clean, basis_c2)
            pk2, sk2, rk2 = _rank_target_cosine(v_c3_c2, rep_expr_norm, t_idx)
            rec[f"c3_on_c2_k{k}_pct"] = round(pk2, 5)
            rec[f"c3_on_c2_k{k}_rank"] = rk2
            rec[f"c3_on_c2_k{k}_cos"] = round(sk2, 5)

        eval_rows.append(rec)

    eval_df = pd.DataFrame(eval_rows)
    if eval_df.empty:
        raise ValueError("No valid non-zero Replogle targets matched single-target Tahoe drugs.")

    def _cond_metrics(df_sub: pd.DataFrame, col_pct: str, col_rank: str) -> dict[str, float]:
        pcts = _as_series(df_sub, col_pct).to_numpy(dtype=np.float64)
        ranks = _as_series(df_sub, col_rank).to_numpy(dtype=np.float64)
        return {
            "n_drugs": int(len(df_sub)),
            "mean_pct_rank": round(float(np.mean(pcts)), 4),
            "median_pct_rank": round(float(np.median(pcts)), 4),
            "top1pct_recall": round(float(np.mean(pcts >= 0.99)), 4),
            "top5pct_recall": round(float(np.mean(pcts >= 0.95)), 4),
            "mrr": round(float(np.mean(1.0 / np.maximum(ranks, 1.0))), 5),
        }

    expr_only = _as_dataframe(eval_df[_as_series(eval_df, "used_target_expressing_lines")])
    subsets = {"all_valid_single_target": eval_df, "target_expressing_only": expr_only}
    ablation_summary: dict[str, Any] = {}

    for sub_name, df_sub in subsets.items():
        if df_sub.empty:
            continue
        conds: dict[str, Any] = {
            "C0_raw": _cond_metrics(df_sub, "c0_raw_pct", "c0_raw_rank"),
            "C1_expressed": _cond_metrics(df_sub, "c1_expr_pct", "c1_expr_rank"),
            "C2_plate_centered": _cond_metrics(
                df_sub, "c2_plate_centered_pct", "c2_plate_centered_rank"
            ),
        }
        for k in ks:
            conds[f"C3_on_C1_k{k}"] = _cond_metrics(
                df_sub, f"c3_on_c1_k{k}_pct", f"c3_on_c1_k{k}_rank"
            )
            conds[f"C3_on_C2_k{k}"] = _cond_metrics(
                df_sub, f"c3_on_c2_k{k}_pct", f"c3_on_c2_k{k}_rank"
            )

        c0_v = _as_series(df_sub, "c0_raw_pct").to_numpy(dtype=np.float64)
        c1_v = _as_series(df_sub, "c1_expr_pct").to_numpy(dtype=np.float64)
        c0_top5 = (c0_v >= 0.95).astype(np.float64)
        n_boot = cfg.phase0_kill_test.bootstrap_resamples
        boots: dict[str, Any] = {
            "C1_minus_C0_pct": paired_bootstrap_diff(c1_v, c0_v, n_resamples=n_boot, seed=cfg.seed),
        }
        for k in ks:
            ck1 = _as_series(df_sub, f"c3_on_c1_k{k}_pct").to_numpy(dtype=np.float64)
            ck1_top5 = (ck1 >= 0.95).astype(np.float64)
            boots[f"C3_on_C1_k{k}_minus_C0_pct"] = paired_bootstrap_diff(
                ck1, c0_v, n_resamples=n_boot, seed=cfg.seed
            )
            boots[f"C3_on_C1_k{k}_minus_C1_pct"] = paired_bootstrap_diff(
                ck1, c1_v, n_resamples=n_boot, seed=cfg.seed
            )
            boots[f"C3_on_C1_k{k}_minus_C0_top5"] = paired_bootstrap_diff(
                ck1_top5, c0_top5, n_resamples=n_boot, seed=cfg.seed
            )
        ablation_summary[sub_name] = {"conditions": conds, "paired_bootstrap": boots}

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "n_replogle_targets_valid": len(valid_rep_targets),
        "n_replogle_zero_norm_dropped_full": n_rep_zero_full,
        "n_replogle_zero_norm_dropped_shared": n_rep_zero_shared,
        "n_shared_genes_all": int(len(pie_idx_all)),
        "n_shared_genes_expressed": int(len(pie_idx_expr)),
        "n_null_pool_drugs_for_basis": len(null_pool_drugs),
        "ablation": ablation_summary,
    }

    eval_df.to_csv(out_dir / "phase0_gate3_replogle_per_drug.csv", index=False)
    (out_dir / "phase0_gate3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
