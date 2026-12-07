"""Out-of-fold PRISM viability anchoring and pan-atlas MoA decomposition."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, roc_auc_score

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import parse_pert_key
from moadecomp.features.subspaces import JointMoADecomposer, PrismViabilityDecomposer


def _safe_stat_float(val: object) -> float:
    return float(np.asarray(val, dtype=np.float64).reshape(-1)[0])


def evaluate_viability_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cluster_ids: list[str],
    cytotoxic_thresh: float = -1.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute OOF viability regression/AUROC metrics with parent-cluster bootstrap 95% CIs."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid]
    yp = yp[valid]
    clusters = [c for c, keep in zip(cluster_ids, valid.tolist(), strict=True) if keep]

    r_val = _safe_stat_float(pearsonr(yt, yp))
    rho_val = _safe_stat_float(spearmanr(yt, yp))
    r2_val = float(r2_score(yt, yp))
    rmse_val = float(np.sqrt(np.mean((yt - yp) ** 2)))

    y_bin = (yt <= cytotoxic_thresh).astype(np.int32)
    auroc_val = (
        float(roc_auc_score(y_bin, -yp))
        if int(y_bin.sum()) > 0 and int((1 - y_bin).sum()) > 0
        else float("nan")
    )

    # Cluster bootstrap over unique parent compounds (accounts for within-drug cell correlation)
    cluster_to_idxs: dict[str, list[int]] = {}
    for idx, cid in enumerate(clusters):
        cluster_to_idxs.setdefault(cid, []).append(idx)
    uniq_clusters = sorted(cluster_to_idxs)
    n_c = len(uniq_clusters)

    rng = np.random.default_rng(seed)
    boot_r: list[float] = []
    boot_rho: list[float] = []
    boot_auroc: list[float] = []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        b_idx: list[int] = []
        for si in sampled.tolist():
            b_idx.extend(cluster_to_idxs[uniq_clusters[si]])
        yt_b = yt[b_idx]
        yp_b = yp[b_idx]
        if float(np.std(yt_b)) <= 1e-12 or float(np.std(yp_b)) <= 1e-12:
            continue
        boot_r.append(_safe_stat_float(pearsonr(yt_b, yp_b)))
        boot_rho.append(_safe_stat_float(spearmanr(yt_b, yp_b)))
        yb = (yt_b <= cytotoxic_thresh).astype(np.int32)
        if int(yb.sum()) > 0 and int((1 - yb).sum()) > 0:
            boot_auroc.append(float(roc_auc_score(yb, -yp_b)))

    def _ci(vals: list[float]) -> list[float]:
        if not vals:
            return [float("nan"), float("nan")]
        lo, hi = np.quantile(vals, [0.025, 0.975])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_pairs": int(len(yt)),
        "n_clusters": n_c,
        "n_cytotoxic_pairs": int(y_bin.sum()),
        "pearson_r": round(r_val, 4),
        "pearson_r_ci95": _ci(boot_r),
        "spearman_rho": round(rho_val, 4),
        "spearman_rho_ci95": _ci(boot_rho),
        "r2": round(r2_val, 4),
        "rmse": round(rmse_val, 4),
        "cytotoxic_auroc": round(auroc_val, 4) if np.isfinite(auroc_val) else None,
        "cytotoxic_auroc_ci95": _ci(boot_auroc),
    }


def _oof_prism_viability_by_fold(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    folds: np.ndarray,
    ridge_alpha: float | None,
    drug_groups: list[str] | np.ndarray | None = None,
) -> np.ndarray:
    """Fit PrismViabilityDecomposer strictly inside each training fold and return
    OOF predictions."""
    oof = np.full(len(y_vec), np.nan, dtype=np.float64)
    g_arr = np.asarray(drug_groups) if drug_groups is not None else None
    for f in sorted(set(folds.tolist())):
        test_mask = folds == int(f)
        train_mask = ~test_mask
        if int(train_mask.sum()) < 20 or int(test_mask.sum()) == 0:
            continue
        dec = PrismViabilityDecomposer(ridge_alpha=ridge_alpha)
        tr_groups = g_arr[train_mask] if g_arr is not None else None
        dec.fit(x_mat[train_mask], y_vec[train_mask], drug_groups=tr_groups)
        oof[test_mask] = dec.predict_viability(x_mat[test_mask])
    return oof


def run_prism_deconv(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_k: int = 5,
    ridge_alpha: float | None = None,
) -> dict[str, Any]:
    """Run OOF PRISM viability validation across splits and full 379-drug MoA decomposition."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical curated and split tables
    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
    prism_df = pd.read_parquet(proc_dir / "prism_tahoe_viability.parquet")
    splits_drugs = pd.read_parquet(proc_dir / "splits_drugs.parquet")
    splits_cells = pd.read_parquet(proc_dir / "splits_cells.parquet")

    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    valid_models = set(expr_df.index.tolist())
    expr_genes_set = set(expr_df.columns.tolist())

    # 2. Load PIE expressed-gene LFC matrix at requested dose_uM
    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    ctrl_means = np.load(pie_dir / "ctrl_means.npy", allow_pickle=False)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")

    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}

    median_ctrl = np.nanmedian(np.asarray(ctrl_means, dtype=np.float64), axis=0)
    expr_idx = np.where(np.isfinite(median_ctrl) & (median_ctrl >= expr_min_ctrl_mean))[0]

    parsed = [parse_pert_key(id_to_pert[int(i)]) for i in pert_ids.tolist()]
    dose_rows = np.where(
        np.array([d is not None and abs(float(d) - dose_uM) < 1e-6 for _, d in parsed])
    )[0]
    x_dose = np.asarray(lfc_mmap[dose_rows][:, expr_idx], dtype=np.float32)
    x_dose = np.nan_to_num(x_dose, nan=0.0, posinf=0.0, neginf=0.0)

    row_meta = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(ctx_ids[int(r)])] for r in dose_rows.tolist()],
            "drug": [parsed[int(r)][0].strip() for r in dose_rows.tolist()],
        }
    )

    # Join canonical cell, drug, split, and PRISM tables
    cell_join = _as_dataframe(cells_df[["ctx_cvcl", "depmap_id", "organ"]])
    cell_split_join = _as_dataframe(splits_cells[["ctx_cvcl", "fold_cell_line", "fold_organ"]])
    drug_split_join = _as_dataframe(
        splits_drugs[
            [
                "drug",
                "parent_id",
                "stratum",
                "fold_murcko_scaffold",
                "fold_target_family",
                "fold_plate_batch",
                "fold_naive_random_audit_only",
            ]
        ]
    )
    prism_join = _as_dataframe(prism_df[["drug", "ctx_cvcl", "prism_lfc", "prism_is_cytotoxic"]])

    row_meta = (
        row_meta.merge(cell_join, on="ctx_cvcl", how="left")
        .merge(cell_split_join, on="ctx_cvcl", how="left")
        .merge(drug_split_join, on="drug", how="inner")
        .merge(prism_join, on=["drug", "ctx_cvcl"], how="left")
    )

    # Mark target-null status per (drug, depmap_id) for Tahoe-only AND strict multi-DB union
    drug_to_targets = {
        str(d): parse_targets(t)
        for d, t in zip(
            _as_series(drugs_df, "drug").astype(str).tolist(),
            _as_series(drugs_df, "tahoe_targets").fillna("").astype(str).tolist(),
            strict=True,
        )
    }
    drug_to_prism_targets = {
        str(d): parse_targets(t)
        for d, t in zip(
            _as_series(drugs_df, "drug").astype(str).tolist(),
            _as_series(drugs_df, "prism_targets").fillna("").astype(str).tolist(),
            strict=True,
        )
    }
    drug_to_concordance = {
        str(d): str(c)
        for d, c in zip(
            _as_series(drugs_df, "drug").astype(str).tolist(),
            _as_series(drugs_df, "target_concordance").fillna("neither").astype(str).tolist(),
            strict=True,
        )
    }
    null_max = cfg.target_null_audit.target_null_max_log2_tpm1
    is_target_null: list[bool] = []
    is_union_null_1_0: list[bool] = []
    is_union_null_0_05: list[bool] = []
    for d, mid in zip(
        _as_series(row_meta, "drug").astype(str).tolist(),
        _as_series(row_meta, "depmap_id").fillna("").astype(str).tolist(),
        strict=True,
    ):
        tlist = drug_to_targets.get(d, [])
        if not tlist or mid not in valid_models or not all(t in expr_genes_set for t in tlist):
            is_target_null.append(False)
        else:
            vals = [float(expr_df.at[mid, t]) for t in tlist]
            is_target_null.append(max(vals) <= null_max)

        union_t = sorted(set(tlist) | set(drug_to_prism_targets.get(d, [])))
        concord = drug_to_concordance.get(d, "neither")
        if (
            concord == "discordant"
            or not union_t
            or mid not in valid_models
            or not all(t in expr_genes_set for t in union_t)
        ):
            is_union_null_1_0.append(False)
            is_union_null_0_05.append(False)
        else:
            u_max = max(float(expr_df.at[mid, t]) for t in union_t)
            is_union_null_1_0.append(u_max <= 1.0)
            is_union_null_0_05.append(u_max <= 0.05)

    row_meta["is_target_null_line"] = is_target_null
    row_meta["is_union_null_1_0_line"] = is_union_null_1_0
    row_meta["is_union_null_0_05_line"] = is_union_null_0_05

    # 3. Part 1: Strict OOF PRISM viability validation across all split axes
    prism_rows = _as_dataframe(row_meta[_as_series(row_meta, "prism_lfc").notna()]).copy()
    p_local_idx = _as_series(prism_rows, "local_idx").astype(int).to_numpy()
    x_prism = x_dose[p_local_idx]
    y_prism = _as_series(prism_rows, "prism_lfc").to_numpy(dtype=np.float64)
    p_parents = _as_series(prism_rows, "parent_id").astype(str).tolist()
    p_drugs = _as_series(prism_rows, "drug").astype(str).tolist()

    split_cols = {
        "murcko_scaffold": "fold_murcko_scaffold",
        "target_family": "fold_target_family",
        "plate_batch": "fold_plate_batch",
        "cell_line": "fold_cell_line",
        "organ": "fold_organ",
        "naive_random_audit_only": "fold_naive_random_audit_only",
    }

    oof_viab_results: dict[str, Any] = {}
    oof_preds_by_axis: dict[str, np.ndarray] = {}
    for axis_name, col in split_cols.items():
        folds = _as_series(prism_rows, col).astype(int).to_numpy()
        preds = _oof_prism_viability_by_fold(
            x_prism, y_prism, folds=folds, ridge_alpha=ridge_alpha, drug_groups=p_parents
        )
        oof_preds_by_axis[axis_name] = preds
        metrics = evaluate_viability_predictions(
            y_true=y_prism,
            y_pred=preds,
            cluster_ids=p_parents,
            n_boot=1000,
            seed=cfg.seed,
        )

        # Within-drug cell-line Spearman rho across cytotoxic drugs (>= 5 killed lines in PRISM)
        tmp = pd.DataFrame({"drug": p_drugs, "yt": y_prism, "yp": preds})
        within_rhos: list[float] = []
        for _, grp in tmp.groupby("drug", sort=False):
            yt_g = _as_series(grp, "yt").to_numpy(dtype=np.float64)
            yp_g = _as_series(grp, "yp").to_numpy(dtype=np.float64)
            if int((yt_g <= -1.0).sum()) >= 5 and len(yt_g) >= 15:
                rho_g = _safe_stat_float(spearmanr(yt_g, yp_g))
                if np.isfinite(rho_g):
                    within_rhos.append(rho_g)
        metrics["within_cytotoxic_drug_n"] = len(within_rhos)
        metrics["within_cytotoxic_drug_median_rho"] = (
            round(float(np.median(within_rhos)), 4) if within_rhos else None
        )
        oof_viab_results[axis_name] = metrics

    # 4. Part 2: Strict OOF JointMoADecomposer (target_family folds) across ALL 379 Tahoe drugs
    n_total = int(len(row_meta))
    all_local_idx = _as_series(row_meta, "local_idx").astype(int).to_numpy()
    tfam_folds = _as_series(row_meta, "fold_target_family").astype(int).to_numpy()

    null_frac_oof = np.full(n_total, np.nan, dtype=np.float64)
    viab_frac_oof = np.full(n_total, np.nan, dtype=np.float64)
    res_frac_oof = np.full(n_total, np.nan, dtype=np.float64)
    pred_prism_oof = np.full(n_total, np.nan, dtype=np.float64)

    for fold_id in sorted(set(tfam_folds.tolist())):
        test_mask = tfam_folds == int(fold_id)
        train_df = _as_dataframe(row_meta[~test_mask])
        test_df = _as_dataframe(row_meta[test_mask])

        # Build training target-null drug consensus profiles strictly inside training fold
        train_null_df = _as_dataframe(train_df[_as_series(train_df, "is_target_null_line")])
        null_vecs: list[np.ndarray] = []
        for _, grp in train_null_df.groupby("drug", sort=False):
            if len(grp) >= 5:
                idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
                null_vecs.append(x_dose[idxs].mean(axis=0))
        x_null_train = np.vstack(null_vecs)

        # Training PRISM pairs strictly inside training fold
        train_prism_df = _as_dataframe(train_df[_as_series(train_df, "prism_lfc").notna()])
        x_p_tr = x_dose[_as_series(train_prism_df, "local_idx").astype(int).to_numpy()]
        y_p_tr = _as_series(train_prism_df, "prism_lfc").to_numpy(dtype=np.float64)
        g_p_tr = _as_series(train_prism_df, "parent_id").astype(str).tolist()

        joint = JointMoADecomposer(null_k=null_k, ridge_alpha=ridge_alpha, center_svd=False)
        joint.fit(
            x_null_train=x_null_train,
            x_prism_train=x_p_tr,
            y_prism_train=y_p_tr,
            prism_drug_groups=g_p_tr,
        )

        test_idxs = _as_series(test_df, "local_idx").astype(int).to_numpy()
        res = joint.decompose(x_dose[test_idxs])

        pos = np.where(test_mask)[0]
        null_frac_oof[pos] = res.null_energy_frac
        viab_frac_oof[pos] = res.viab_energy_frac
        res_frac_oof[pos] = res.residual_energy_frac
        pred_prism_oof[pos] = res.pred_prism_lfc

    row_meta["null_energy_frac"] = null_frac_oof
    row_meta["viab_energy_frac"] = viab_frac_oof
    row_meta["nuisance_energy_frac"] = null_frac_oof + viab_frac_oof
    row_meta["residual_energy_frac"] = res_frac_oof
    row_meta["pred_prism_lfc"] = pred_prism_oof
    row_meta["rms_lfc_expr"] = np.sqrt(np.mean(x_dose[all_local_idx] ** 2, axis=1))

    # Aggregate per-drug Pan-Atlas MoA Decomposition Table
    drug_meta_cols = _as_dataframe(
        drugs_df[
            [
                "drug",
                "parent_id",
                "parent_stereo_id",
                "stratum",
                "tahoe_targets",
                "prism_targets",
                "target_concordance",
                "moa_broad",
                "moa_fine",
                "human_approved",
                "clinical_trials",
                "n_null_lines",
                "n_high_lines",
            ]
        ]
    )

    agg_rows: list[dict[str, Any]] = []
    for d_key, grp in row_meta.groupby("drug", sort=True):
        d_str = str(d_key)
        p_sub = _as_dataframe(grp[_as_series(grp, "prism_lfc").notna()])
        null_sub = _as_dataframe(grp[_as_series(grp, "is_target_null_line")])
        null_prism = _as_dataframe(null_sub[_as_series(null_sub, "prism_lfc").notna()])
        u10_prism = _as_dataframe(
            grp[
                _as_series(grp, "is_union_null_1_0_line")
                & _as_series(grp, "prism_lfc").notna()
            ]
        )
        u05_prism = _as_dataframe(
            grp[
                _as_series(grp, "is_union_null_0_05_line")
                & _as_series(grp, "prism_lfc").notna()
            ]
        )

        n_prism_meas = int(len(p_sub))
        n_prism_cyto = (
            int((_as_series(p_sub, "prism_lfc") <= -1.0).sum()) if n_prism_meas > 0 else 0
        )
        mean_obs_prism = (
            float(_as_series(p_sub, "prism_lfc").mean()) if n_prism_meas > 0 else float("nan")
        )
        n_null_p_meas = int(len(null_prism))
        n_null_p_cyto = (
            int((_as_series(null_prism, "prism_lfc") <= -1.0).sum()) if n_null_p_meas > 0 else 0
        )
        mean_null_obs_prism = (
            float(_as_series(null_prism, "prism_lfc").mean()) if n_null_p_meas > 0 else float("nan")
        )
        med_null_obs_prism = (
            float(_as_series(null_prism, "prism_lfc").median())
            if n_null_p_meas > 0
            else float("nan")
        )

        n_u10_meas = int(len(u10_prism))
        n_u10_cyto = (
            int((_as_series(u10_prism, "prism_lfc") <= -1.0).sum()) if n_u10_meas > 0 else 0
        )
        med_u10_lfc = (
            float(_as_series(u10_prism, "prism_lfc").median()) if n_u10_meas > 0 else float("nan")
        )
        strict_u10_killer = (
            drug_to_concordance.get(d_str, "neither") != "discordant"
            and n_u10_meas >= 5
            and n_u10_cyto >= 3
            and np.isfinite(med_u10_lfc)
            and med_u10_lfc <= -0.5
        )

        n_u05_meas = int(len(u05_prism))
        n_u05_cyto = (
            int((_as_series(u05_prism, "prism_lfc") <= -1.0).sum()) if n_u05_meas > 0 else 0
        )
        med_u05_lfc = (
            float(_as_series(u05_prism, "prism_lfc").median()) if n_u05_meas > 0 else float("nan")
        )
        strict_u05_killer = (
            drug_to_concordance.get(d_str, "neither") != "discordant"
            and n_u05_meas >= 5
            and n_u05_cyto >= 3
            and np.isfinite(med_u05_lfc)
            and med_u05_lfc <= -0.5
        )

        agg_rows.append(
            {
                "drug": d_str,
                "dose_uM": dose_uM,
                "n_tahoe_lines": int(len(grp)),
                "mean_rms_lfc_expr": round(float(_as_series(grp, "rms_lfc_expr").mean()), 5),
                "mean_null_energy_frac": round(
                    float(_as_series(grp, "null_energy_frac").mean()), 4
                ),
                "mean_viab_energy_frac": round(
                    float(_as_series(grp, "viab_energy_frac").mean()), 4
                ),
                "mean_nuisance_energy_frac": round(
                    float(_as_series(grp, "nuisance_energy_frac").mean()), 4
                ),
                "mean_residual_energy_frac": round(
                    float(_as_series(grp, "residual_energy_frac").mean()), 4
                ),
                "mean_pred_prism_lfc": round(float(_as_series(grp, "pred_prism_lfc").mean()), 4),
                "n_prism_lines_measured": n_prism_meas,
                "n_prism_cytotoxic_lines": n_prism_cyto,
                "mean_obs_prism_lfc": (
                    round(mean_obs_prism, 4) if np.isfinite(mean_obs_prism) else np.nan
                ),
                "n_null_lines_prism_measured": n_null_p_meas,
                "n_null_lines_prism_cytotoxic": n_null_p_cyto,
                "frac_null_lines_prism_cytotoxic": (
                    round(n_null_p_cyto / n_null_p_meas, 4) if n_null_p_meas > 0 else np.nan
                ),
                "mean_null_obs_prism_lfc": (
                    round(mean_null_obs_prism, 4) if np.isfinite(mean_null_obs_prism) else np.nan
                ),
                "median_null_obs_prism_lfc": (
                    round(med_null_obs_prism, 4) if np.isfinite(med_null_obs_prism) else np.nan
                ),
                "n_union_null_1_0_prism_measured": n_u10_meas,
                "n_union_null_1_0_prism_cytotoxic": n_u10_cyto,
                "median_union_null_1_0_prism_lfc": (
                    round(med_u10_lfc, 4) if np.isfinite(med_u10_lfc) else np.nan
                ),
                "is_strict_union_null_killer_1_0": strict_u10_killer,
                "n_union_null_0_05_prism_measured": n_u05_meas,
                "n_union_null_0_05_prism_cytotoxic": n_u05_cyto,
                "median_union_null_0_05_prism_lfc": (
                    round(med_u05_lfc, 4) if np.isfinite(med_u05_lfc) else np.nan
                ),
                "is_strict_union_null_killer_0_05": strict_u05_killer,
            }
        )

    pan_df = (
        pd.DataFrame(agg_rows)
        .merge(drug_meta_cols, on="drug", how="left")
        .sort_values(by=["mean_nuisance_energy_frac", "drug"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # Stratum summary
    stratum_summary: dict[str, Any] = {}
    for st, grp in pan_df.groupby("stratum", sort=True):
        st_str = str(st)
        null_p_grp = _as_dataframe(grp[_as_series(grp, "n_null_lines_prism_measured") >= 5])
        n_any_null_kill = (
            int((_as_series(null_p_grp, "n_null_lines_prism_cytotoxic") >= 3).sum())
            if not null_p_grp.empty
            else 0
        )
        stratum_summary[st_str] = {
            "n_drugs": int(len(grp)),
            "median_null_energy_frac": round(
                float(_as_series(grp, "mean_null_energy_frac").median()), 4
            ),
            "median_viab_energy_frac": round(
                float(_as_series(grp, "mean_viab_energy_frac").median()), 4
            ),
            "median_nuisance_energy_frac": round(
                float(_as_series(grp, "mean_nuisance_energy_frac").median()), 4
            ),
            "median_residual_energy_frac": round(
                float(_as_series(grp, "mean_residual_energy_frac").median()), 4
            ),
            "n_drugs_with_ge5_null_prism_lines": int(len(null_p_grp)),
            "n_drugs_killing_ge3_null_lines_in_prism": n_any_null_kill,
        }

    # Top target-null cytotoxic drugs in single-line PRISM (Lin et al. 2019 scaled to Tahoe-100M)
    null_kill_df = _as_dataframe(
        pan_df[
            (_as_series(pan_df, "n_null_lines_prism_measured") >= 5)
            & (_as_series(pan_df, "n_null_lines_prism_cytotoxic") >= 3)
        ]
    ).sort_values(
        by=["frac_null_lines_prism_cytotoxic", "mean_null_obs_prism_lfc"],
        ascending=[False, True],
    )
    top_null_killers = _as_dataframe(
        null_kill_df[
            [
                "drug",
                "stratum",
                "target_concordance",
                "tahoe_targets",
                "prism_targets",
                "n_null_lines_prism_measured",
                "n_null_lines_prism_cytotoxic",
                "frac_null_lines_prism_cytotoxic",
                "mean_null_obs_prism_lfc",
                "median_null_obs_prism_lfc",
                "is_strict_union_null_killer_1_0",
                "is_strict_union_null_killer_0_05",
                "mean_nuisance_energy_frac",
            ]
        ].head(15)
    ).to_dict(orient="records")

    strict_u10_df = _as_dataframe(
        pan_df[_as_series(pan_df, "is_strict_union_null_killer_1_0")]
    ).sort_values(by=["median_union_null_1_0_prism_lfc", "drug"], ascending=[True, True])
    strict_u05_df = _as_dataframe(
        pan_df[_as_series(pan_df, "is_strict_union_null_killer_0_05")]
    ).sort_values(by=["median_union_null_0_05_prism_lfc", "drug"], ascending=[True, True])

    strict_u10_records = _as_dataframe(
        strict_u10_df[
            [
                "drug",
                "stratum",
                "target_concordance",
                "tahoe_targets",
                "prism_targets",
                "n_union_null_1_0_prism_measured",
                "n_union_null_1_0_prism_cytotoxic",
                "median_union_null_1_0_prism_lfc",
                "mean_nuisance_energy_frac",
            ]
        ]
    ).to_dict(orient="records")
    strict_u05_records = _as_dataframe(
        strict_u05_df[
            [
                "drug",
                "stratum",
                "target_concordance",
                "tahoe_targets",
                "prism_targets",
                "n_union_null_0_05_prism_measured",
                "n_union_null_0_05_prism_cytotoxic",
                "median_union_null_0_05_prism_lfc",
                "mean_nuisance_energy_frac",
            ]
        ]
    ).to_dict(orient="records")

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "null_k": null_k,
        "ridge_alpha": ridge_alpha,
        "n_expressed_genes": int(len(expr_idx)),
        "n_drugs_decomposed": int(len(pan_df)),
        "pan_atlas_median_energy_fractions": {
            "null_energy_frac": round(
                float(_as_series(pan_df, "mean_null_energy_frac").median()), 4
            ),
            "viab_energy_frac": round(
                float(_as_series(pan_df, "mean_viab_energy_frac").median()), 4
            ),
            "nuisance_energy_frac": round(
                float(_as_series(pan_df, "mean_nuisance_energy_frac").median()), 4
            ),
            "residual_energy_frac": round(
                float(_as_series(pan_df, "mean_residual_energy_frac").median()), 4
            ),
        },
        "oof_prism_viability_by_split": oof_viab_results,
        "stratum_decomposition_summary": stratum_summary,
        "n_drugs_killing_ge3_target_null_lines_in_prism": int(len(null_kill_df)),
        "top_15_target_null_prism_cytotoxic_drugs": top_null_killers,
        "strict_union_target_null_audit": {
            "criteria": (
                "target_concordance != discordant, tahoe u prism targets all <= thresh, "
                "n_measured >= 5, n_cytotoxic >= 3, median_null_obs_prism_lfc <= -0.5"
            ),
            "threshold_1_0": {
                "n_survivors": int(len(strict_u10_df)),
                "drugs": strict_u10_records,
            },
            "threshold_0_05": {
                "n_survivors": int(len(strict_u05_df)),
                "drugs": strict_u05_records,
            },
        },
    }

    pan_df.to_csv(out_dir / "pan_atlas_moa_decomposition.csv", index=False)
    (out_dir / "prism_deconv_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
