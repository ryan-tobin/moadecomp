"""Strict 5-fold target-family & frozen-deployment cross-modality ablation on Replogle K562."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json
from moadecomp.eval.shortcut_audit import _proj_out, _svd_basis, _umi_slope_vec, _unit_vec
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import parse_pert_key
from moadecomp.features.subspaces import (
    JointMoADecomposer,
    PrismViabilityDecomposer,
    TargetNullSubspaceDecomposer,
)


def _load_replogle_collapsed(h5ad_path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Load Replogle pseudobulk .h5ad collapsed to unique target symbols (float64-safe)."""
    adata = ad.read_h5ad(h5ad_path)
    obs_df = adata.obs if isinstance(adata.obs, pd.DataFrame) else adata.obs.to_memory()
    var_df = adata.var if isinstance(adata.var, pd.DataFrame) else adata.var.to_memory()

    x_raw = adata.X
    if x_raw is None:
        raise ValueError(f"Empty .X matrix in {h5ad_path}")
    to_array = getattr(x_raw, "toarray", None)
    x_dense = np.asarray(to_array() if callable(to_array) else x_raw, dtype=np.float32)

    if "gene" in obs_df.columns:
        t_syms = _as_series(obs_df, "gene").astype(str).str.upper().tolist()
    else:
        t_syms = []
        for idx_name in obs_df.index.astype(str).tolist():
            parts = idx_name.split("_")
            sym = parts[1] if len(parts) >= 2 and parts[0].isdigit() else parts[0]
            t_syms.append(sym.upper())

    if "gene_name" in var_df.columns:
        g_syms = _as_series(var_df, "gene_name").astype(str).str.upper().tolist()
    elif "gene_symbol" in var_df.columns:
        g_syms = _as_series(var_df, "gene_symbol").astype(str).str.upper().tolist()
    else:
        g_syms = [str(g).upper() for g in var_df.index.tolist()]

    grouped: dict[str, list[int]] = {}
    for i, sym in enumerate(t_syms):
        if sym in {"NON-TARGETING", "NTC", "CONTROL", "NAN", ""}:
            continue
        grouped.setdefault(sym, []).append(i)

    targets = sorted(grouped)
    rows = [
        np.nan_to_num(np.nanmean(x_dense[grouped[t]], axis=0), nan=0.0).astype(np.float32)
        for t in targets
    ]
    return np.vstack(rows), targets, g_syms


def _row_l2_normalize(mat: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(mat.astype(np.float64, copy=False), nan=0.0)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return x / safe


def _rank_single_target(
    query_vec: np.ndarray,
    ref_normed: np.ndarray,
    target_idx: int,
) -> tuple[float, int, float]:
    """Return (percentile_rank [0..1], 1-based rank, cosine) for target_idx."""
    q = np.nan_to_num(query_vec.astype(np.float64, copy=False), nan=0.0)
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12:
        return 0.5, int(ref_normed.shape[0] // 2), 0.0
    sims = ref_normed @ (q / qn)
    t_sim = float(sims[target_idx])
    rank_1 = int((sims > t_sim).sum()) + 1
    pct = 1.0 - (rank_1 - 1) / max(int(len(sims)) - 1, 1)
    return pct, rank_1, t_sim


def benjamini_hochberg_fdr(pvals: dict[str, float]) -> dict[str, float]:
    """Compute Benjamini-Hochberg FDR q-values for a mapping of contrast -> two-sided p."""
    keys = list(pvals.keys())
    m = len(keys)
    if m == 0:
        return {}
    order = sorted(range(m), key=lambda i: float(pvals[keys[i]]))
    raw_q = np.empty(m, dtype=np.float64)
    for rank_0, idx in enumerate(order):
        raw_q[rank_0] = float(pvals[keys[idx]]) * float(m) / float(rank_0 + 1)
    # Enforce monotonicity from largest rank down to smallest
    for rank_0 in range(m - 2, -1, -1):
        raw_q[rank_0] = min(raw_q[rank_0], raw_q[rank_0 + 1])
    out: dict[str, float] = {}
    for rank_0, idx in enumerate(order):
        out[keys[idx]] = round(float(min(max(raw_q[rank_0], 0.0), 1.0)), 4)
    return out


def target_cluster_boot_ci(
    vals: np.ndarray,
    targets: list[str],
    n_boot: int,
    seed: int,
) -> list[float]:
    """Cluster-bootstrap 95% CI for mean(vals) over unique protein targets."""
    arr = np.asarray(vals, dtype=np.float64)
    t_to_idx: dict[str, list[int]] = {}
    for i, t in enumerate(targets):
        t_to_idx.setdefault(t, []).append(i)
    uniq_t = sorted(t_to_idx)
    n_t = len(uniq_t)
    if n_t < 2:
        m = round(float(np.mean(arr)), 4)
        return [m, m]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, n_t, size=n_t)
        idxs = [ix for p in pick.tolist() for ix in t_to_idx[uniq_t[p]]]
        boots[bi] = float(np.mean(arr[idxs]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def target_cluster_boot_diff(
    a: np.ndarray,
    b: np.ndarray,
    targets: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unique-target cluster-bootstrapped paired difference (a - b) with 95% CI and p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    t_to_idx: dict[str, list[int]] = {}
    for i, t in enumerate(targets):
        t_to_idx.setdefault(t, []).append(i)
    uniq_t = sorted(t_to_idx)
    n_t = len(uniq_t)
    obs = float(np.mean(diff))
    if n_t < 2:
        return {
            "n_clusters": n_t,
            "mean_diff": round(obs, 4),
            "ci95_lo": round(obs, 4),
            "ci95_hi": round(obs, 4),
            "p_two_sided": 1.0,
        }
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, n_t, size=n_t)
        idxs = [ix for p in pick.tolist() for ix in t_to_idx[uniq_t[p]]]
        boots[bi] = float(np.mean(diff[idxs]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p_two = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {
        "n_clusters": n_t,
        "mean_diff": round(obs, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "p_two_sided": round(min(p_two, 1.0), 4),
    }


def deduplicate_by_stereo_parent(
    df: pd.DataFrame,
    condition_names: list[str],
    active_col: str,
) -> pd.DataFrame:
    """Collapse salt siblings by unique (parent_stereo_id, target), averaging pct & rank."""
    rows: list[dict[str, Any]] = []
    for gkey, grp in df.groupby(["parent_stereo_id", "target"], sort=True):
        if not isinstance(gkey, tuple) or len(gkey) != 2:
            continue
        psid, target = gkey
        drugs_sorted = sorted(_as_series(grp, "drug").astype(str).unique().tolist())
        rec: dict[str, Any] = {
            "drug": drugs_sorted[0],
            "salt_forms": "; ".join(drugs_sorted),
            "n_salt_forms": len(drugs_sorted),
            "parent_id": str(_as_series(grp, "parent_id").iloc[0]),
            "parent_stereo_id": str(psid),
            "target": str(target),
            "target_concordance": str(_as_series(grp, "target_concordance").iloc[0]),
            "used_target_expressing_lines": bool(
                _as_series(grp, "used_target_expressing_lines").any()
            ),
            active_col: bool(_as_series(grp, active_col).any()),
        }
        for cname in condition_names:
            rec[f"{cname}_pct"] = round(float(_as_series(grp, f"{cname}_pct").mean()), 5)
            rec[f"{cname}_rank"] = round(float(_as_series(grp, f"{cname}_rank").mean()), 2)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(by=["drug"]).reset_index(drop=True)


def _summarize_condition_clustered(
    df_sub: pd.DataFrame,
    pct_col: str,
    rank_col: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    pcts = _as_series(df_sub, pct_col).to_numpy(dtype=np.float64)
    ranks = _as_series(df_sub, rank_col).to_numpy(dtype=np.float64)
    targets = _as_series(df_sub, "target").astype(str).tolist()
    mrr_vec = 1.0 / np.maximum(ranks, 1.0)
    top5_vec = (pcts >= 0.95).astype(np.float64)
    return {
        "n_drugs": int(len(pcts)),
        "n_unique_targets": len(set(targets)),
        "mean_pct_rank": round(float(np.mean(pcts)), 4),
        "mean_pct_ci95": target_cluster_boot_ci(pcts, targets, n_boot=n_boot, seed=seed),
        "median_pct_rank": round(float(np.median(pcts)), 4),
        "top1pct_recall": round(float(np.mean(pcts >= 0.99)), 4),
        "top5pct_recall": round(float(np.mean(top5_vec)), 4),
        "top5pct_ci95": target_cluster_boot_ci(top5_vec, targets, n_boot=n_boot, seed=seed),
        "top10pct_recall": round(float(np.mean(pcts >= 0.90)), 4),
        "mrr": round(float(np.mean(mrr_vec)), 5),
        "mrr_ci95": target_cluster_boot_ci(mrr_vec, targets, n_boot=n_boot, seed=seed),
    }


def summarize_replogle_strata(
    eval_df: pd.DataFrame,
    condition_names: list[str],
    active_col: str,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Collapse salts by (parent_stereo_id, target) and run target-cluster bootstraps + BH-FDR."""
    dedup_df = deduplicate_by_stereo_parent(eval_df, condition_names, active_col=active_col)
    subsets: dict[str, pd.DataFrame] = {
        "all_dedup_parents": dedup_df,
        "target_expressing_dedup_parents": _as_dataframe(
            dedup_df[_as_series(dedup_df, "used_target_expressing_lines")]
        ),
        "active_dedup_parents": _as_dataframe(
            dedup_df[
                _as_series(dedup_df, "used_target_expressing_lines")
                & _as_series(dedup_df, active_col)
            ]
        ),
        "clean_excluding_discordant_dedup_parents": _as_dataframe(
            dedup_df[
                _as_series(dedup_df, "used_target_expressing_lines")
                & (_as_series(dedup_df, "target_concordance") != "discordant")
            ]
        ),
    }

    contrast_pairs: list[tuple[str, str, str]] = [
        ("GlobalMeanProj_k1_minus_M0", "GlobalMeanProj_k1", "M0_raw"),
        ("M4_null_proj_k1_minus_M0", "M4_null_proj_k1", "M0_raw"),
        ("M4_null_proj_k5_minus_M0", "M4_null_proj_k5", "M0_raw"),
        ("AllDrugs_SVD_k1_minus_M0", "AllDrugs_SVD_k1", "M0_raw"),
        ("AllDrugs_SVD_k5_minus_M0", "AllDrugs_SVD_k5", "M0_raw"),
        ("TargetExprDE_k5_minus_M0", "TargetExprDE_k5", "M0_raw"),
        ("GlobalMeanProj_k1_minus_M1", "GlobalMeanProj_k1", "M1_expressed"),
        ("M4_null_proj_k1_minus_M1", "M4_null_proj_k1", "M1_expressed"),
        ("M4_null_proj_k5_minus_M1", "M4_null_proj_k5", "M1_expressed"),
        ("AllDrugs_SVD_k1_minus_M1", "AllDrugs_SVD_k1", "M1_expressed"),
        ("AllDrugs_SVD_k5_minus_M1", "AllDrugs_SVD_k5", "M1_expressed"),
        ("TargetExprDE_k5_minus_M1", "TargetExprDE_k5", "M1_expressed"),
        ("M4_null_proj_k1_minus_GlobalMeanProj_k1", "M4_null_proj_k1", "GlobalMeanProj_k1"),
        ("M4_null_proj_k5_minus_GlobalMeanProj_k1", "M4_null_proj_k5", "GlobalMeanProj_k1"),
        ("M4_null_proj_k5_minus_AllDrugs_SVD_k5", "M4_null_proj_k5", "AllDrugs_SVD_k5"),
        ("M4_null_proj_k5_minus_TargetExprDE_k5", "M4_null_proj_k5", "TargetExprDE_k5"),
        ("M4_null_proj_k5_minus_GlobalMeanSub", "M4_null_proj_k5", "GlobalMeanSub"),
        ("AllDrugs_SVD_k5_minus_GlobalMeanSub", "AllDrugs_SVD_k5", "GlobalMeanSub"),
        ("GMSub_plus_AllC4_minus_GlobalMeanSub", "GMSub_plus_AllC4", "GlobalMeanSub"),
        ("GMSub_plus_NullC4_minus_GlobalMeanSub", "GMSub_plus_NullC4", "GlobalMeanSub"),
    ]

    strata_results: dict[str, Any] = {}
    for sname, df_sub in subsets.items():
        if df_sub.empty:
            continue
        cond_table: dict[str, Any] = {}
        for cname in condition_names:
            cond_table[cname] = _summarize_condition_clustered(
                df_sub, f"{cname}_pct", f"{cname}_rank", n_boot=n_boot, seed=seed
            )

        targets = _as_series(df_sub, "target").astype(str).tolist()
        contrasts: dict[str, Any] = {}
        pvals_for_bh: dict[str, float] = {}
        for lbl, c_a, c_b in contrast_pairs:
            if f"{c_a}_pct" not in df_sub.columns or f"{c_b}_pct" not in df_sub.columns:
                continue
            a_arr = _as_series(df_sub, f"{c_a}_pct").to_numpy(dtype=np.float64)
            b_arr = _as_series(df_sub, f"{c_b}_pct").to_numpy(dtype=np.float64)
            res = target_cluster_boot_diff(a_arr, b_arr, targets, n_boot=n_boot, seed=seed)
            contrasts[lbl] = res
            pvals_for_bh[lbl] = float(res["p_two_sided"])

        qvals = benjamini_hochberg_fdr(pvals_for_bh)
        for lbl, qv in qvals.items():
            contrasts[lbl]["bh_q"] = qv

        strata_results[sname] = {
            "n_unique_parents": int(len(df_sub)),
            "n_unique_targets": len(set(targets)),
            "conditions": cond_table,
            "cluster_boot_contrasts": contrasts,
        }
    return strata_results, dedup_df


def run_replogle_k562_ablation(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Run strict 5-fold target_family & frozen-deployment ablation on Replogle K562."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    rep_mat, rep_targets, rep_genes = _load_replogle_collapsed(
        raw_dir / "replogle2022/K562_gwps_normalized_bulk_01.h5ad"
    )
    rep_target_to_idx = {t: i for i, t in enumerate(rep_targets)}
    rep_gene_to_idx = {g: i for i, g in enumerate(rep_genes)}

    rep_meta = pd.read_parquet(proc_dir / "replogle_targets_canonical.parquet")
    k562_meta = _as_dataframe(rep_meta[_as_series(rep_meta, "screen") == "K562_gwps"])
    active_k562_targets = set(
        _as_series(_as_dataframe(k562_meta[_as_series(k562_meta, "is_crispri_active")]), "target")
        .astype(str)
        .tolist()
    )

    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    ctrl_means = np.load(pie_dir / "ctrl_means.npy", allow_pickle=False)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")

    pie_genes = [str(g).upper() for g in meta["genes"]]
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}

    all_pairs = [(i, rep_gene_to_idx[g]) for i, g in enumerate(pie_genes) if g in rep_gene_to_idx]
    pie_idx_all = np.array([p[0] for p in all_pairs], dtype=np.int32)
    rep_idx_all = np.array([p[1] for p in all_pairs], dtype=np.int32)

    median_ctrl = np.nanmedian(np.asarray(ctrl_means, dtype=np.float64), axis=0)
    expr_pairs = [
        (i, rep_gene_to_idx[g])
        for i, g in enumerate(pie_genes)
        if g in rep_gene_to_idx
        and np.isfinite(median_ctrl[i])
        and float(median_ctrl[i]) >= expr_min_ctrl_mean
    ]
    pie_idx_expr = np.array([p[0] for p in expr_pairs], dtype=np.int32)
    rep_idx_expr = np.array([p[1] for p in expr_pairs], dtype=np.int32)

    rep_all_norm = _row_l2_normalize(rep_mat[:, rep_idx_all])
    rep_expr_norm = _row_l2_normalize(rep_mat[:, rep_idx_expr])

    parsed = [parse_pert_key(id_to_pert[int(i)]) for i in pert_ids.tolist()]
    dose_rows = np.where(
        np.array([d is not None and abs(float(d) - dose_uM) < 1e-6 for _, d in parsed])
    )[0]
    x_all = np.nan_to_num(
        np.asarray(lfc_mmap[dose_rows][:, pie_idx_all], dtype=np.float32), nan=0.0
    )
    x_expr = np.nan_to_num(
        np.asarray(lfc_mmap[dose_rows][:, pie_idx_expr], dtype=np.float32), nan=0.0
    )

    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
    samples_df = pd.read_parquet(proc_dir / "samples_canonical.parquet")
    prism_df = pd.read_parquet(proc_dir / "prism_tahoe_viability.parquet")
    splits_drugs = pd.read_parquet(proc_dir / "splits_drugs.parquet")

    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    valid_models = set(expr_df.index.tolist())
    depmap_genes = set(expr_df.columns.tolist())

    smp_dose = _as_dataframe(
        samples_df[
            (~_as_series(samples_df, "is_dmso_control"))
            & ((_as_series(samples_df, "dose_uM") - dose_uM).abs() < 1e-6)
        ]
    )
    drug_to_plate: dict[str, str] = {}
    drug_to_umi: dict[str, float] = {}
    for d_key, grp in smp_dose.groupby("drug", sort=False):
        plates = sorted(_as_series(grp, "plate").astype(str).unique().tolist())
        drug_to_plate[str(d_key)] = plates[0] if len(plates) == 1 else "MULTI:" + "+".join(plates)
        drug_to_umi[str(d_key)] = float(_as_series(grp, "mean_tscp_count").mean())
    med_umi = float(np.median(list(drug_to_umi.values()))) if drug_to_umi else 1.0

    row_df = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(ctx_ids[int(r)])] for r in dose_rows.tolist()],
            "drug": [parsed[int(r)][0].strip() for r in dose_rows.tolist()],
        }
    )
    row_df["plate"] = [drug_to_plate.get(d, "UNKNOWN") for d in _as_series(row_df, "drug").tolist()]
    row_df = (
        row_df.merge(_as_dataframe(cells_df[["ctx_cvcl", "depmap_id"]]), on="ctx_cvcl", how="left")
        .merge(
            _as_dataframe(
                splits_drugs[["drug", "parent_id", "parent_stereo_id", "fold_target_family"]]
            ),
            on="drug",
            how="inner",
        )
        .merge(
            _as_dataframe(drugs_df[["drug", "stratum", "target_concordance"]]),
            on="drug",
            how="left",
        )
        .merge(
            _as_dataframe(prism_df[["drug", "ctx_cvcl", "prism_lfc"]]),
            on=["drug", "ctx_cvcl"],
            how="left",
        )
    )

    x_all_pc = np.empty_like(x_expr)
    for _gkey, grp in row_df.groupby(["ctx_cvcl", "plate"], sort=False):
        idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
        sub = x_expr[idxs]
        if len(idxs) >= 5:
            x_all_pc[idxs] = sub - sub.mean(axis=0, keepdims=True)
        else:
            x_all_pc[idxs] = sub

    drug_to_targets = {
        str(d): parse_targets(t)
        for d, t in zip(
            _as_series(drugs_df, "drug").astype(str).tolist(),
            _as_series(drugs_df, "tahoe_targets").fillna("").astype(str).tolist(),
            strict=True,
        )
    }

    null_max = cfg.target_null_audit.target_null_max_log2_tpm1
    is_null_row: list[bool] = []
    for d, mid in zip(
        _as_series(row_df, "drug").astype(str).tolist(),
        _as_series(row_df, "depmap_id").fillna("").astype(str).tolist(),
        strict=True,
    ):
        tlist = drug_to_targets.get(d, [])
        if not tlist or mid not in valid_models or not all(t in depmap_genes for t in tlist):
            is_null_row.append(False)
            continue
        vals = [float(expr_df.at[mid, t]) for t in tlist]
        is_null_row.append(max(vals) <= null_max)
    row_df["is_target_null_line"] = is_null_row

    def _fit_bundle(train_df: pd.DataFrame) -> dict[str, Any]:
        tr_null = _as_dataframe(train_df[_as_series(train_df, "is_target_null_line")])
        null_vecs: list[np.ndarray] = []
        null_plates: list[str] = []
        for _d, grp in tr_null.groupby("drug", sort=False):
            if len(grp) >= 5:
                idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
                null_vecs.append(x_expr[idxs].mean(axis=0))
                null_plates.append(str(_as_series(grp, "plate").iloc[0]))
        x_null_tr = np.vstack(null_vecs)

        all_drug_vecs: list[np.ndarray] = []
        all_drug_umis: list[float] = []
        de_drug_vecs: list[np.ndarray] = []
        for d_k, grp in train_df.groupby("drug", sort=False):
            idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
            vec = x_expr[idxs].mean(axis=0)
            all_drug_vecs.append(vec)
            all_drug_umis.append(float(np.log1p(drug_to_umi.get(str(d_k), med_umi))))
            st_val = str(_as_series(grp, "stratum").iloc[0])
            if st_val in {"D_ubiquitous_or_mid_single", "E_multi_target_expressed"}:
                de_drug_vecs.append(vec)

        x_all_tr = np.vstack(all_drug_vecs).astype(np.float64)
        x_de_tr = np.vstack(de_drug_vecs).astype(np.float64)
        mu_tr = x_all_tr.mean(axis=0)

        tr_prism = _as_dataframe(train_df[_as_series(train_df, "prism_lfc").notna()])
        x_p_tr = x_expr[_as_series(tr_prism, "local_idx").astype(int).to_numpy()]
        y_p_tr = _as_series(tr_prism, "prism_lfc").to_numpy(dtype=np.float64)
        g_p_tr = _as_series(tr_prism, "parent_id").astype(str).tolist()

        return {
            "mu_tr": mu_tr,
            "b_gm1": _unit_vec(mu_tr),
            "b_umi1": _umi_slope_vec(x_all_tr, np.asarray(all_drug_umis, dtype=np.float64)),
            "b_all1": _svd_basis(x_all_tr, 1),
            "b_all5": _svd_basis(x_all_tr, 5),
            "b_de5": _svd_basis(x_de_tr, 5),
            "b_null_c4": _svd_basis(x_null_tr.astype(np.float64) - mu_tr[None, :], 4),
            "b_all_c4": _svd_basis(x_all_tr - mu_tr[None, :], 4),
            "m3_null_pc": TargetNullSubspaceDecomposer(
                n_components=0, use_null_plate_offsets=True, min_null_per_plate=3
            ).fit(x_null_tr, plates_train=null_plates),
            "m4_models": {
                k: TargetNullSubspaceDecomposer(n_components=k, center_svd=False).fit(x_null_tr)
                for k in null_ks
            },
            "m5_prism": PrismViabilityDecomposer(ridge_alpha=None).fit(
                x_p_tr, y_p_tr, drug_groups=g_p_tr
            ),
            "m6_models": {
                k: JointMoADecomposer(null_k=k, ridge_alpha=None, center_svd=False).fit(
                    x_null_tr, x_p_tr, y_p_tr, prism_drug_groups=g_p_tr
                )
                for k in (1, 5)
            },
        }

    def _evaluate_drugs(
        test_df: pd.DataFrame, bundle: dict[str, Any], fold_id: int
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        mu_tr: np.ndarray = bundle["mu_tr"]
        b_gm1: np.ndarray = bundle["b_gm1"]
        b_umi1: np.ndarray = bundle["b_umi1"]
        b_all1: np.ndarray = bundle["b_all1"]
        b_all5: np.ndarray = bundle["b_all5"]
        b_de5: np.ndarray = bundle["b_de5"]
        b_null_c4: np.ndarray = bundle["b_null_c4"]
        b_all_c4: np.ndarray = bundle["b_all_c4"]
        m3_null_pc: TargetNullSubspaceDecomposer = bundle["m3_null_pc"]
        m4_models: dict[int, TargetNullSubspaceDecomposer] = bundle["m4_models"]
        m5_prism: PrismViabilityDecomposer = bundle["m5_prism"]
        m6_models: dict[int, JointMoADecomposer] = bundle["m6_models"]

        for d_key, grp in test_df.groupby("drug", sort=True):
            d_str = str(d_key)
            tlist = drug_to_targets.get(d_str, [])
            if len(tlist) != 1 or tlist[0] not in rep_target_to_idx:
                continue
            target = tlist[0]
            t_idx = rep_target_to_idx[target]

            all_idxs = _as_series(grp, "local_idx").astype(int).tolist()
            expr_idxs: list[int] = []
            for l_idx, mid in zip(
                all_idxs, _as_series(grp, "depmap_id").fillna("").astype(str).tolist(), strict=True
            ):
                if mid in valid_models and target in depmap_genes:
                    if float(expr_df.at[mid, target]) > null_max:
                        expr_idxs.append(l_idx)
            use_idxs = expr_idxs if len(expr_idxs) >= 5 else all_idxs
            used_expressing = len(expr_idxs) >= 5
            plate_str = str(_as_series(grp, "plate").iloc[0])

            v_m0 = x_all[use_idxs].mean(axis=0)
            v_m1 = x_expr[use_idxs].mean(axis=0).astype(np.float64)
            v_m2 = x_all_pc[use_idxs].mean(axis=0)
            v_m3 = m3_null_pc.transform(v_m1[None, :], plates=[plate_str])[0]
            v_gm_sub = v_m1 - mu_tr
            _, v_m5_orth, _, _ = m5_prism.decompose(v_m1[None, :])
            v_m5 = v_m5_orth[0]

            rec: dict[str, Any] = {
                "drug": d_str,
                "parent_id": str(_as_series(grp, "parent_id").iloc[0]),
                "parent_stereo_id": str(_as_series(grp, "parent_stereo_id").iloc[0]),
                "target": target,
                "fold_target_family": int(fold_id),
                "target_concordance": str(_as_series(grp, "target_concordance").iloc[0]),
                "used_target_expressing_lines": used_expressing,
                "is_crispri_active_k562": target in active_k562_targets,
                "n_lines_used": len(use_idxs),
            }

            cond_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {
                "M0_raw": (v_m0, rep_all_norm),
                "M1_expressed": (v_m1, rep_expr_norm),
                "M2_all_plate_centered": (v_m2, rep_expr_norm),
                "M3_null_plate_centered": (v_m3, rep_expr_norm),
                "GlobalMeanSub": (v_gm_sub, rep_expr_norm),
                "GlobalMeanProj_k1": (_proj_out(v_m1[None, :], b_gm1)[0], rep_expr_norm),
                "UMI_Slope_Proj_k1": (_proj_out(v_m1[None, :], b_umi1)[0], rep_expr_norm),
                "AllDrugs_SVD_k1": (_proj_out(v_m1[None, :], b_all1)[0], rep_expr_norm),
                "AllDrugs_SVD_k5": (_proj_out(v_m1[None, :], b_all5)[0], rep_expr_norm),
                "TargetExprDE_k5": (_proj_out(v_m1[None, :], b_de5)[0], rep_expr_norm),
                "GMSub_plus_NullC4": (_proj_out(v_gm_sub[None, :], b_null_c4)[0], rep_expr_norm),
                "GMSub_plus_AllC4": (_proj_out(v_gm_sub[None, :], b_all_c4)[0], rep_expr_norm),
                "M5_prism_viab_proj": (v_m5, rep_expr_norm),
            }
            for k, model in m4_models.items():
                cond_vecs[f"M4_null_proj_k{k}"] = (model.transform(v_m1[None, :])[0], rep_expr_norm)
            for k, jmodel in m6_models.items():
                cond_vecs[f"M6_joint_k{k}"] = (
                    jmodel.decompose(v_m1[None, :]).x_residual[0],
                    rep_expr_norm,
                )

            for cname, (vec, ref) in cond_vecs.items():
                pct, r1, cos = _rank_single_target(vec, ref, t_idx)
                rec[f"{cname}_pct"] = round(pct, 5)
                rec[f"{cname}_rank"] = r1
                rec[f"{cname}_cos"] = round(cos, 5)
            rows.append(rec)
        return rows

    condition_names = [
        "M0_raw",
        "M1_expressed",
        "M2_all_plate_centered",
        "M3_null_plate_centered",
        "GlobalMeanSub",
        "GlobalMeanProj_k1",
        "UMI_Slope_Proj_k1",
        *[f"M4_null_proj_k{k}" for k in null_ks],
        "AllDrugs_SVD_k1",
        "AllDrugs_SVD_k5",
        "TargetExprDE_k5",
        "GMSub_plus_NullC4",
        "GMSub_plus_AllC4",
        "M5_prism_viab_proj",
        "M6_joint_k1",
        "M6_joint_k5",
    ]

    # 4A. Strict 5-fold target_family OOF evaluation
    oof_rows: list[dict[str, Any]] = []
    folds = sorted(_as_series(row_df, "fold_target_family").astype(int).unique().tolist())
    for fold_id in folds:
        train_df = _as_dataframe(row_df[_as_series(row_df, "fold_target_family") != fold_id])
        test_df = _as_dataframe(row_df[_as_series(row_df, "fold_target_family") == fold_id])
        bundle = _fit_bundle(train_df)
        oof_rows.extend(_evaluate_drugs(test_df, bundle, fold_id=fold_id))
    oof_df = pd.DataFrame(oof_rows).sort_values(by=["drug"]).reset_index(drop=True)

    # 4B. Frozen full-Tahoe deployment evaluation (zero Replogle K562 data used in fit)
    frozen_bundle = _fit_bundle(row_df)
    frozen_rows = _evaluate_drugs(row_df, frozen_bundle, fold_id=-1)
    frozen_df = pd.DataFrame(frozen_rows).sort_values(by=["drug"]).reset_index(drop=True)

    n_boot = cfg.target_null_audit.bootstrap_resamples
    oof_strata, oof_dedup = summarize_replogle_strata(
        oof_df,
        condition_names,
        active_col="is_crispri_active_k562",
        n_boot=n_boot,
        seed=cfg.seed,
    )
    frozen_strata, _ = summarize_replogle_strata(
        frozen_df,
        condition_names,
        active_col="is_crispri_active_k562",
        n_boot=n_boot,
        seed=cfg.seed,
    )

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "split_axis": "fold_target_family (5-fold, zero shared target or salt)",
        "deduplication": "unique (parent_stereo_id, target) with target-cluster bootstrap + BH-FDR",
        "n_replogle_k562_targets": len(rep_targets),
        "n_crispri_active_k562_targets": len(active_k562_targets),
        "n_shared_genes_all": int(len(pie_idx_all)),
        "n_shared_genes_expressed": int(len(pie_idx_expr)),
        "oof_target_family_5fold": oof_strata,
        "frozen_full_tahoe_deployment": frozen_strata,
    }

    oof_df.to_csv(out_dir / "replogle_k562_per_drug.csv", index=False)
    oof_dedup.to_csv(out_dir / "replogle_k562_dedup_parents.csv", index=False)
    (out_dir / "replogle_k562_ablation_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
