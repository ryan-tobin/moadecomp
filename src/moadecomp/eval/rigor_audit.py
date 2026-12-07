"""Rigor audit: subspace geometry, matched-rank baselines, rank sweep, shuffles & QC."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import Ridge

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json
from moadecomp.eval.prism_deconv import _safe_stat_float
from moadecomp.eval.shortcut_audit import (
    MATCHED_BASELINES,
    _evaluate_drug_split_shortcut,
    _proj_out,
    _svd_basis,
    _umi_slope_vec,
    _unit_vec,
    perturbation_discrimination_scores,
    profile_pearson_rows,
    smiles_to_morgan_fp,
)
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import parse_pert_key


def _cos_angles(a: np.ndarray, b: np.ndarray) -> list[float]:
    return [round(float(np.cos(th)), 4) for th in subspace_angles(a.T, b.T)]


def _load_dose_drug_matrices(
    cfg: ExperimentConfig,
    dose_uM: float,
    expr_min_ctrl_mean: float = 0.1,
) -> dict[str, Any]:
    """Build aligned per-drug Morgan FP, consensus LFC, target-null LFC, and QC at dose_uM."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"

    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
    samples_df = pd.read_parquet(proc_dir / "samples_canonical.parquet")
    splits_drugs = pd.read_parquet(proc_dir / "splits_drugs.parquet")
    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    valid_models = set(expr_df.index.tolist())
    depmap_genes = set(expr_df.columns.tolist())

    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    ctrl_means = np.load(pie_dir / "ctrl_means.npy", allow_pickle=False)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")

    pie_genes = [str(g).upper() for g in meta["genes"]]
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}

    median_ctrl = np.nanmedian(np.asarray(ctrl_means, dtype=np.float64), axis=0)
    expr_idx = np.where(np.isfinite(median_ctrl) & (median_ctrl >= expr_min_ctrl_mean))[0]
    expr_genes = [pie_genes[int(i)] for i in expr_idx.tolist()]

    parsed = [parse_pert_key(id_to_pert[int(i)]) for i in pert_ids.tolist()]
    dose_rows = np.where(
        np.array([d is not None and abs(float(d) - dose_uM) < 1e-6 for _, d in parsed])
    )[0]
    x_dose = np.nan_to_num(np.asarray(lfc_mmap[dose_rows][:, expr_idx], dtype=np.float32), nan=0.0)

    smp_dose = _as_dataframe(
        samples_df[
            (~_as_series(samples_df, "is_dmso_control"))
            & ((_as_series(samples_df, "dose_uM") - dose_uM).abs() < 1e-6)
        ]
    )
    drug_qc = smp_dose.groupby("drug", as_index=False).agg(
        mean_tscp_count=("mean_tscp_count", "mean"),
        mean_gene_count=("mean_gene_count", "mean"),
    )
    if not isinstance(drug_qc, pd.DataFrame):
        raise TypeError(f"Expected DataFrame from groupby.agg, got {type(drug_qc).__name__}")

    row_df = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(ctx_ids[int(r)])] for r in dose_rows.tolist()],
            "drug": [parsed[int(r)][0].strip() for r in dose_rows.tolist()],
        }
    ).merge(_as_dataframe(cells_df[["ctx_cvcl", "depmap_id"]]), on="ctx_cvcl", how="left")

    merged_drugs = drugs_df.merge(
        _as_dataframe(
            splits_drugs[
                [
                    "drug",
                    "fold_murcko_scaffold",
                    "fold_target_family",
                    "fold_plate_batch",
                    "fold_naive_random_audit_only",
                ]
            ]
        ),
        on="drug",
        how="inner",
    ).merge(drug_qc, on="drug", how="left")
    valid_drugs = _as_dataframe(merged_drugs[_as_series(merged_drugs, "rdkit_valid")]).reset_index(
        drop=True
    )

    drug_to_targets = {
        str(d): parse_targets(t)
        for d, t in zip(
            _as_series(valid_drugs, "drug").astype(str).tolist(),
            _as_series(valid_drugs, "tahoe_targets").fillna("").astype(str).tolist(),
            strict=True,
        )
    }
    null_max = cfg.target_null_audit.target_null_max_log2_tpm1

    drug_list = _as_series(valid_drugs, "drug").astype(str).tolist()
    smiles_list = _as_series(valid_drugs, "parent_smiles").astype(str).tolist()
    x_fp = smiles_to_morgan_fp(smiles_list, radius=2, n_bits=1024)

    n_genes = int(len(expr_idx))
    y_consensus = np.zeros((len(drug_list), n_genes), dtype=np.float64)
    y_expressing = np.zeros((len(drug_list), n_genes), dtype=np.float64)
    used_expressing = np.zeros(len(drug_list), dtype=bool)
    y_null_only = np.zeros((len(drug_list), n_genes), dtype=np.float64)
    has_null = np.zeros(len(drug_list), dtype=bool)
    present_mask = np.zeros(len(drug_list), dtype=bool)

    grouped_rows = {str(k): grp for k, grp in row_df.groupby("drug", sort=False)}
    for i, d_str in enumerate(drug_list):
        grp = grouped_rows.get(d_str)
        if grp is None or grp.empty:
            continue
        all_idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
        y_consensus[i] = x_dose[all_idxs].mean(axis=0)
        y_expressing[i] = y_consensus[i]
        present_mask[i] = True

        tlist = drug_to_targets.get(d_str, [])
        if tlist and all(t in depmap_genes for t in tlist):
            null_idxs: list[int] = []
            expr_idxs: list[int] = []
            for l_idx, mid in zip(
                all_idxs.tolist(),
                _as_series(grp, "depmap_id").fillna("").astype(str).tolist(),
                strict=True,
            ):
                if mid in valid_models:
                    vals = [float(expr_df.at[mid, t]) for t in tlist]
                    if max(vals) <= null_max:
                        null_idxs.append(l_idx)
                    if len(tlist) == 1 and vals[0] > null_max:
                        expr_idxs.append(l_idx)
            if len(null_idxs) >= 5:
                y_null_only[i] = x_dose[null_idxs].mean(axis=0)
                has_null[i] = True
            if len(expr_idxs) >= 5:
                y_expressing[i] = x_dose[expr_idxs].mean(axis=0)
                used_expressing[i] = True

    vd = _as_dataframe(valid_drugs[present_mask]).reset_index(drop=True)
    med_umi = float(_as_series(vd, "mean_tscp_count").median())
    log_umi = np.log1p(
        _as_series(vd, "mean_tscp_count").fillna(med_umi).to_numpy(dtype=np.float64)
    )
    is_expr_de = (
        _as_series(vd, "stratum")
        .isin(["D_ubiquitous_or_mid_single", "E_multi_target_expressed"])
        .to_numpy(dtype=bool)
    )
    return {
        "drugs_df": vd,
        "x_fp": x_fp[present_mask],
        "y_consensus": y_consensus[present_mask],
        "y_expressing": y_expressing[present_mask],
        "used_expressing": used_expressing[present_mask],
        "y_null_only": y_null_only[present_mask],
        "has_null": has_null[present_mask],
        "is_expr_de": is_expr_de,
        "log_umi": log_umi,
        "parent_stereo_ids": _as_series(vd, "parent_stereo_id").astype(str).tolist(),
        "expr_genes": expr_genes,
    }


def _audit_subspace_geometry(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute principal cosines between U_null5, U_all5, U_exprDE5, global_mean, and UMI slope."""
    y_full: np.ndarray = bundle["y_consensus"]
    y_null: np.ndarray = bundle["y_null_only"]
    has_null: np.ndarray = bundle["has_null"]
    is_de: np.ndarray = bundle["is_expr_de"]
    log_umi: np.ndarray = bundle["log_umi"]

    u_null5 = _svd_basis(y_null[has_null], 5)
    u_all5 = _svd_basis(y_full, 5)
    u_de5 = _svd_basis(y_full[is_de], 5)
    g_mean = _unit_vec(y_full.mean(axis=0))
    umi_v = _umi_slope_vec(y_full, log_umi)
    mu = y_full.mean(axis=0, keepdims=True)

    return {
        "cos_u_null1_vs_global_mean": round(abs(float((u_null5[0] @ g_mean.T).item())), 4),
        "cos_u_null1_vs_umi_slope": round(abs(float((u_null5[0] @ umi_v.T).item())), 4),
        "cos_global_mean_vs_umi_slope": round(abs(float((g_mean @ umi_v.T).item())), 4),
        "principal_cos_U_null5_vs_U_all5": _cos_angles(u_null5, u_all5),
        "principal_cos_U_null5_vs_U_exprDE5": _cos_angles(u_null5, u_de5),
        "principal_cos_U_null5_vs_umi_slope": _cos_angles(u_null5, umi_v),
        "centered_principal_cos_NullC4_vs_AllC4": _cos_angles(
            _svd_basis(y_null[has_null] - mu, 4),
            _svd_basis(y_full - mu, 4),
        ),
        "centered_principal_cos_NullC4_vs_ExprDEC4": _cos_angles(
            _svd_basis(y_null[has_null] - mu, 4),
            _svd_basis(y_full[is_de] - mu, 4),
        ),
    }


def _audit_rank_sweep_both(
    bundle: dict[str, Any],
    ks: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 20),
    ridge_alpha: float = 100.0,
    n_random_reps: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Within-fold PDS & centered r rank sweep for 4 basis sources (k = 0..20)."""
    vd: pd.DataFrame = bundle["drugs_df"]
    x_fp: np.ndarray = bundle["x_fp"]
    y_full: np.ndarray = bundle["y_consensus"]
    y_null: np.ndarray = bundle["y_null_only"]
    has_null: np.ndarray = bundle["has_null"]
    is_de: np.ndarray = bundle["is_expr_de"]
    folds = _as_series(vd, "fold_murcko_scaffold").astype(int).to_numpy()
    n_drugs = int(y_full.shape[0])

    # Precompute Ridge predictions per fold once
    preds_by_fold: dict[int, np.ndarray] = {}
    for f in sorted(set(folds.tolist())):
        te = folds == int(f)
        tr = ~te
        reg = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(x_fp[tr], y_full[tr])
        preds_by_fold[int(f)] = np.asarray(reg.predict(x_fp[te]), dtype=np.float64)

    modes = ("TargetNull", "AllDrugs_SVD", "TargetExprDE_SVD", "RandomSubset85_SVD")
    out: dict[str, Any] = {m: {} for m in modes}
    for mode in modes:
        for k in ks:
            if mode == "RandomSubset85_SVD" and k > 0:
                pds_reps: list[float] = []
                r_reps: list[float] = []
                te_reps: list[float] = []
                pe_reps: list[float] = []
                for rep_i in range(n_random_reps):
                    pds_all = np.zeros(n_drugs, dtype=np.float64)
                    r_all = np.zeros(n_drugs, dtype=np.float64)
                    true_e = np.zeros(n_drugs, dtype=np.float64)
                    pred_e = np.zeros(n_drugs, dtype=np.float64)
                    for f in sorted(set(folds.tolist())):
                        te = folds == int(f)
                        tr = ~te
                        p_te = preds_by_fold[int(f)]
                        y_te = y_full[te]
                        tr_idxs = np.where(tr)[0]
                        n_sub = min(int((tr & has_null).sum()), int(len(tr_idxs)))
                        rng = np.random.default_rng(seed + 1000 * rep_i + int(f))
                        pick = rng.choice(tr_idxs, size=n_sub, replace=False)
                        basis = _svd_basis(y_full[pick], k)
                        tr_res_mean = _proj_out(y_full[tr], basis).mean(axis=0, keepdims=True)
                        yt_c = _proj_out(y_te, basis) - tr_res_mean
                        yp_c = _proj_out(p_te, basis) - tr_res_mean
                        pds_all[te] = perturbation_discrimination_scores(yt_c, yp_c)
                        r_all[te] = profile_pearson_rows(yt_c, yp_c)
                        y_nuis = (y_te @ basis.T) @ basis
                        p_nuis = (p_te @ basis.T) @ basis
                        te_tot = np.sum(y_te**2, axis=1)
                        pe_tot = np.sum(p_te**2, axis=1)
                        true_e[te] = np.where(
                            te_tot > 1e-12,
                            np.sum(y_nuis**2, axis=1) / np.maximum(te_tot, 1e-12),
                            0.0,
                        )
                        pred_e[te] = np.where(
                            pe_tot > 1e-12,
                            np.sum(p_nuis**2, axis=1) / np.maximum(pe_tot, 1e-12),
                            0.0,
                        )
                    pds_reps.append(float(np.mean(pds_all)))
                    r_reps.append(float(np.mean(r_all)))
                    te_reps.append(float(np.median(true_e)))
                    pe_reps.append(float(np.median(pred_e)))
                out[mode][f"k{k}"] = {
                    "within_fold_pds": round(float(np.mean(pds_reps)), 4),
                    "centered_r": round(float(np.mean(r_reps)), 4),
                    "true_nuis_E": round(float(np.mean(te_reps)), 4),
                    "pred_nuis_E": round(float(np.mean(pe_reps)), 4),
                }
                continue

            pds_all = np.zeros(n_drugs, dtype=np.float64)
            r_all = np.zeros(n_drugs, dtype=np.float64)
            true_e = np.zeros(n_drugs, dtype=np.float64)
            pred_e = np.zeros(n_drugs, dtype=np.float64)
            for f in sorted(set(folds.tolist())):
                te = folds == int(f)
                tr = ~te
                p_te = preds_by_fold[int(f)]
                y_te = y_full[te]
                if k == 0:
                    pds_all[te] = perturbation_discrimination_scores(y_te, p_te)
                    r_all[te] = profile_pearson_rows(y_te, p_te)
                    continue
                if mode == "TargetNull":
                    src = y_null[tr & has_null]
                elif mode == "TargetExprDE_SVD":
                    src = y_full[tr & is_de]
                else:
                    src = y_full[tr]
                basis = _svd_basis(src, k)
                tr_res_mean = _proj_out(y_full[tr], basis).mean(axis=0, keepdims=True)
                yt_c = _proj_out(y_te, basis) - tr_res_mean
                yp_c = _proj_out(p_te, basis) - tr_res_mean
                pds_all[te] = perturbation_discrimination_scores(yt_c, yp_c)
                r_all[te] = profile_pearson_rows(yt_c, yp_c)

                y_nuis = (y_te @ basis.T) @ basis
                p_nuis = (p_te @ basis.T) @ basis
                te_tot = np.sum(y_te**2, axis=1)
                pe_tot = np.sum(p_te**2, axis=1)
                true_e[te] = np.where(
                    te_tot > 1e-12, np.sum(y_nuis**2, axis=1) / np.maximum(te_tot, 1e-12), 0.0
                )
                pred_e[te] = np.where(
                    pe_tot > 1e-12, np.sum(p_nuis**2, axis=1) / np.maximum(pe_tot, 1e-12), 0.0
                )
            out[mode][f"k{k}"] = {
                "within_fold_pds": round(float(np.mean(pds_all)), 4),
                "centered_r": round(float(np.mean(r_all)), 4),
                "true_nuis_E": round(float(np.median(true_e)), 4),
                "pred_nuis_E": round(float(np.median(pred_e)), 4),
            }
    return out


def _audit_negative_control_shuffles(
    bundle: dict[str, Any],
    seeds: list[int],
    null_k: int = 5,
    ridge_alpha: float = 100.0,
) -> dict[str, Any]:
    """Run 5-seed label-shuffle controls across murcko, target_family, and plate_batch."""
    vd: pd.DataFrame = bundle["drugs_df"]
    x_fp: np.ndarray = bundle["x_fp"]
    y_cons: np.ndarray = bundle["y_consensus"]
    y_null: np.ndarray = bundle["y_null_only"]
    has_null: np.ndarray = bundle["has_null"]
    is_de: np.ndarray = bundle["is_expr_de"]
    log_umi: np.ndarray = bundle["log_umi"]
    parent_stereo_ids: list[str] = bundle["parent_stereo_ids"]

    split_specs = {
        "murcko_scaffold": "fold_murcko_scaffold",
        "target_family": "fold_target_family",
        "plate_batch": "fold_plate_batch",
    }
    by_split: dict[str, Any] = {}
    for split_name, col in split_specs.items():
        folds = _as_series(vd, col).astype(int).to_numpy()
        pds_seeds: dict[str, list[float]] = {m: [] for m in MATCHED_BASELINES}
        r_seeds: dict[str, list[float]] = {m: [] for m in MATCHED_BASELINES}
        for s in seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(len(x_fp))
            res = _evaluate_drug_split_shortcut(
                x_fp=x_fp[perm],
                y_consensus=y_cons,
                y_null_only=y_null,
                has_null_mask=has_null,
                folds=folds,
                null_k=null_k,
                ridge_alpha=ridge_alpha,
                n_boot=20,
                seed=s,
                parent_ids=parent_stereo_ids,
                is_expr_de_mask=is_de,
                log_umi=log_umi,
            )
            mb = res["matched_rank_baselines"]
            for m in MATCHED_BASELINES:
                pds_seeds[m].append(float(mb[m]["within_fold_pds"]))
                r_seeds[m].append(float(mb[m]["centered_r"]))
        by_split[split_name] = {
            m: {
                "mean_within_fold_pds": round(float(np.mean(pds_seeds[m])), 4),
                "std_within_fold_pds": round(float(np.std(pds_seeds[m], ddof=1)), 4)
                if len(seeds) > 1
                else 0.0,
                "mean_centered_r": round(float(np.mean(r_seeds[m])), 4),
            }
            for m in MATCHED_BASELINES
        }

    murcko = by_split["murcko_scaffold"]
    return {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "by_split": by_split,
        "mean_r_full_shuffled": murcko["raw"]["mean_centered_r"],
        "mean_r_residual_shuffled": murcko["TargetNull_k5"]["mean_centered_r"],
        "mean_pds_full_shuffled": murcko["raw"]["mean_within_fold_pds"],
        "mean_pds_residual_shuffled": murcko["TargetNull_k5"]["mean_within_fold_pds"],
        "mean_pds_all_drugs_svd_k5_shuffled": murcko["AllDrugs_SVD_k5"]["mean_within_fold_pds"],
    }


def _audit_qc_and_well_confounders(cfg: ExperimentConfig) -> dict[str, Any]:
    """Check well/QC correlations and QC/RMS covariate-adjusted nuisance regressions."""
    pan_df = pd.read_csv(cfg.paths.results_dir / "benchmarks/pan_atlas_moa_decomposition.csv")
    samples_df = pd.read_parquet(cfg.paths.processed_dir / "samples_canonical.parquet")
    smp_5 = _as_dataframe(
        samples_df[
            (~_as_series(samples_df, "is_dmso_control"))
            & ((_as_series(samples_df, "dose_uM") - 5.0).abs() < 1e-6)
        ]
    )
    qc_by_drug = smp_5.groupby("drug", as_index=False).agg(
        mean_well_order=("well_order_in_plate", "mean"),
        mean_pcnt_mito=("mean_pcnt_mito", "mean"),
        mean_gene_count=("mean_gene_count", "mean"),
        mean_tscp_count=("mean_tscp_count", "mean"),
    )
    if not isinstance(qc_by_drug, pd.DataFrame):
        raise TypeError(f"Expected DataFrame from groupby.agg, got {type(qc_by_drug).__name__}")
    merged = pan_df.merge(qc_by_drug, on="drug", how="inner")
    y_null_e = _as_series(merged, "mean_null_energy_frac").to_numpy(dtype=np.float64)

    corrs: dict[str, Any] = {}
    for col in ("mean_well_order", "mean_pcnt_mito", "mean_gene_count", "mean_tscp_count"):
        x_val = _as_series(merged, col).to_numpy(dtype=np.float64)
        res = spearmanr(y_null_e, x_val)
        corrs[col] = {
            "spearman_rho": round(_safe_stat_float(res), 4),
            "p_value": round(_safe_stat_float(getattr(res, "pvalue", float("nan"))), 5),
        }

    # Covariate-adjusted OLS regression: regress UMI, gene_count, RMS out of nuisance energy frac
    cov_cols = ["mean_tscp_count", "mean_gene_count", "mean_rms_lfc_expr"]
    sub_cov = _as_dataframe(
        merged.dropna(subset=["mean_nuisance_energy_frac", *cov_cols])
    ).copy()
    x_cov = np.column_stack(
        [
            np.ones(len(sub_cov), dtype=np.float64),
            np.log1p(_as_series(sub_cov, "mean_tscp_count").to_numpy(dtype=np.float64)),
            np.log1p(_as_series(sub_cov, "mean_gene_count").to_numpy(dtype=np.float64)),
            _as_series(sub_cov, "mean_rms_lfc_expr").to_numpy(dtype=np.float64),
        ]
    )
    y_nuis = _as_series(sub_cov, "mean_nuisance_energy_frac").to_numpy(dtype=np.float64)
    beta, *_ = np.linalg.lstsq(x_cov, y_nuis, rcond=None)
    y_resid = y_nuis - x_cov @ beta
    r2_cov = 1.0 - float(np.var(y_resid) / max(float(np.var(y_nuis)), 1e-12))

    abc_mask = (
        _as_series(sub_cov, "stratum")
        .isin(["A_contrastive_single", "B_globally_null_single", "C_multi_target_all_null"])
        .to_numpy(dtype=bool)
    )
    de_mask = (
        _as_series(sub_cov, "stratum")
        .isin(["D_ubiquitous_or_mid_single", "E_multi_target_expressed"])
        .to_numpy(dtype=bool)
    )
    mwu_raw_abc = mannwhitneyu(y_nuis[abc_mask], y_nuis[de_mask], alternative="two-sided")
    mwu_res_abc = mannwhitneyu(y_resid[abc_mask], y_resid[de_mask], alternative="two-sided")

    appr_yes = (
        _as_series(sub_cov, "human_approved").fillna("").astype(str).str.lower() == "yes"
    ).to_numpy(dtype=bool)
    mwu_raw_appr = mannwhitneyu(y_nuis[appr_yes], y_nuis[~appr_yes], alternative="two-sided")
    mwu_res_appr = mannwhitneyu(y_resid[appr_yes], y_resid[~appr_yes], alternative="two-sided")

    cov_reg = {
        "n_drugs": int(len(sub_cov)),
        "r2_explained_by_UMI_genes_RMS": round(r2_cov, 4),
        "ABC_vs_DE_raw_p": round(_safe_stat_float(mwu_raw_abc.pvalue), 6),
        "ABC_vs_DE_after_QC_RMS_p": round(_safe_stat_float(mwu_res_abc.pvalue), 6),
        "ABC_vs_DE_resid_median_diff": round(
            float(np.median(y_resid[abc_mask]) - np.median(y_resid[de_mask])), 4
        ),
        "Approved_vs_Non_raw_p": round(_safe_stat_float(mwu_raw_appr.pvalue), 6),
        "Approved_vs_Non_after_QC_RMS_p": round(_safe_stat_float(mwu_res_appr.pvalue), 6),
        "Approved_vs_Non_resid_median_diff": round(
            float(np.median(y_resid[appr_yes]) - np.median(y_resid[~appr_yes])), 4
        ),
    }

    return {
        "n_drugs_matched_qc": int(len(merged)),
        "correlations": corrs,
        "covariate_adjusted_regression": cov_reg,
    }


def run_rigor_audit(cfg: ExperimentConfig) -> dict[str, Any]:
    """Execute complete rigor audit and save rigor_audit_summary.json."""
    out_dir = cfg.paths.results_dir / "rigor"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_5 = _load_dose_drug_matrices(cfg, dose_uM=5.0)
    vd5: pd.DataFrame = bundle_5["drugs_df"]

    # 1. Subspace principal cosines (U_null5 vs U_all5, U_exprDE5, global_mean, UMI slope)
    subspace_geom = _audit_subspace_geometry(bundle_5)

    # 2. Strict within-fold matched-rank baselines across murcko, target_family, plate_batch
    matched_by_split: dict[str, Any] = {}
    for split_name, col in (
        ("murcko_scaffold", "fold_murcko_scaffold"),
        ("target_family", "fold_target_family"),
        ("plate_batch", "fold_plate_batch"),
    ):
        matched_by_split[split_name] = _evaluate_drug_split_shortcut(
            x_fp=bundle_5["x_fp"],
            y_consensus=bundle_5["y_consensus"],
            y_null_only=bundle_5["y_null_only"],
            has_null_mask=bundle_5["has_null"],
            folds=_as_series(vd5, col).astype(int).to_numpy(),
            null_k=5,
            ridge_alpha=100.0,
            n_boot=cfg.target_null_audit.bootstrap_resamples,
            seed=cfg.seed,
            parent_ids=bundle_5["parent_stereo_ids"],
            is_expr_de_mask=bundle_5["is_expr_de"],
            log_umi=bundle_5["log_umi"],
        )

    # 3. Dose-scaling audit across 0.05, 0.5, 5.0 uM (murcko_scaffold & plate_batch)
    dose_scaling: dict[str, Any] = {}
    for dose in (0.05, 0.5, 5.0):
        b = bundle_5 if abs(dose - 5.0) < 1e-6 else _load_dose_drug_matrices(cfg, dose_uM=dose)
        vd = b["drugs_df"]
        dose_scaling[f"{dose}uM"] = {
            "murcko_scaffold": _evaluate_drug_split_shortcut(
                x_fp=b["x_fp"],
                y_consensus=b["y_consensus"],
                y_null_only=b["y_null_only"],
                has_null_mask=b["has_null"],
                folds=_as_series(vd, "fold_murcko_scaffold").astype(int).to_numpy(),
                null_k=5,
                ridge_alpha=100.0,
                n_boot=500,
                seed=cfg.seed,
                parent_ids=b["parent_stereo_ids"],
                is_expr_de_mask=b["is_expr_de"],
                log_umi=b["log_umi"],
            ),
            "plate_batch": _evaluate_drug_split_shortcut(
                x_fp=b["x_fp"],
                y_consensus=b["y_consensus"],
                y_null_only=b["y_null_only"],
                has_null_mask=b["has_null"],
                folds=_as_series(vd, "fold_plate_batch").astype(int).to_numpy(),
                null_k=5,
                ridge_alpha=100.0,
                n_boot=500,
                seed=cfg.seed,
                parent_ids=b["parent_stereo_ids"],
                is_expr_de_mask=b["is_expr_de"],
                log_umi=b["log_umi"],
            ),
        }

    # 4. Fixed within-fold rank sensitivity sweep (k = 0..20) for all 4 basis sources
    rank_sweep = _audit_rank_sweep_both(
        bundle_5, ks=(0, 1, 2, 3, 5, 10, 20), ridge_alpha=100.0, seed=cfg.seed
    )

    # 5. 5-seed label-shuffle negative controls across all 3 strict splits & all 9 baselines
    shuffles = _audit_negative_control_shuffles(bundle_5, seeds=cfg.multi_seeds)

    # 6. Well-order, single-cell QC confounders & covariate-adjusted regression
    qc_confounders = _audit_qc_and_well_confounders(cfg)

    summary: dict[str, Any] = {
        "subspace_geometry": subspace_geom,
        "within_fold_matched_rank_by_split": matched_by_split,
        "dose_scaling_audit": dose_scaling,
        "rank_sensitivity_murcko_scaffold": rank_sweep,
        "negative_control_label_shuffles": shuffles,
        "qc_and_well_layout_confounders": qc_confounders,
    }
    (out_dir / "rigor_audit_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
