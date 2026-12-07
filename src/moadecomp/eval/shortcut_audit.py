"""Perturbation-prediction shortcut audit (strict within-fold PDS & matched-rank baselines)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import parse_pert_key

rdBase.DisableLog("rdApp.*")

MATCHED_BASELINES: tuple[str, ...] = (
    "raw",
    "GlobalMeanSub",
    "GlobalMeanProj_k1",
    "UMI_Slope_Proj_k1",
    "TargetNull_k1",
    "TargetNull_k5",
    "AllDrugs_SVD_k1",
    "AllDrugs_SVD_k5",
    "TargetExprDE_SVD_k5",
)


def smiles_to_morgan_fp(smiles_list: list[str], radius: int = 2, n_bits: int = 1024) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        if not smi or smi.lower() == "nan":
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = gen.GetFingerprint(mol)
        arr = np.zeros((n_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[i] = arr.astype(np.float32)
    return out


def profile_pearson_rows(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt_c = yt - yt.mean(axis=1, keepdims=True)
    yp_c = yp - yp.mean(axis=1, keepdims=True)
    num = np.sum(yt_c * yp_c, axis=1)
    den = np.linalg.norm(yt_c, axis=1) * np.linalg.norm(yp_c, axis=1)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)


def perturbation_discrimination_scores(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute within-fold Perturbation Discrimination Score (PDS) for a single test fold."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt_n = yt / np.maximum(np.linalg.norm(yt, axis=1, keepdims=True), 1e-12)
    yp_n = yp / np.maximum(np.linalg.norm(yp, axis=1, keepdims=True), 1e-12)
    sim_mat = yp_n @ yt_n.T
    n = int(sim_mat.shape[0])
    if n < 2:
        return np.full(n, 0.5, dtype=np.float64)
    diag = np.diag(sim_mat)[:, None]
    ranks_worse = (sim_mat < diag).sum(axis=1).astype(np.float64)
    return ranks_worse / float(n - 1)


def _svd_basis(x: np.ndarray, k: int) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
    if k <= 0 or arr.shape[0] == 0:
        return np.empty((0, arr.shape[1]), dtype=np.float64)
    _, _, vt = np.linalg.svd(arr, full_matrices=False)
    return np.asarray(vt[: min(k, int(vt.shape[0]))], dtype=np.float64)


def _proj_out(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if basis.shape[0] == 0:
        return arr.copy()
    return arr - (arr @ basis.T) @ basis


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(1, -1)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-12)


def _umi_slope_vec(y_mat: np.ndarray, log_umi: np.ndarray) -> np.ndarray:
    u = np.asarray(log_umi, dtype=np.float64)
    u = u - float(np.mean(u))
    denom = float(np.dot(u, u))
    if denom <= 1e-12:
        return np.zeros((1, int(y_mat.shape[1])), dtype=np.float64)
    slope = (u @ np.asarray(y_mat, dtype=np.float64)) / denom
    return _unit_vec(slope)


def parent_cluster_boot_ci(
    vals: np.ndarray,
    parent_ids: list[str],
    n_boot: int,
    seed: int,
) -> list[float]:
    """Parent-cluster bootstrap 95% CI for mean metric (clusters salt duplicates by parent_id)."""
    arr = np.asarray(vals, dtype=np.float64)
    p_to_idx: dict[str, list[int]] = {}
    for i, pid in enumerate(parent_ids):
        p_to_idx.setdefault(pid, []).append(i)
    uniq_p = sorted(p_to_idx)
    n_p = len(uniq_p)
    if n_p < 2:
        m = round(float(np.mean(arr)), 4)
        return [m, m]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, n_p, size=n_p)
        idxs = [ix for p in pick.tolist() for ix in p_to_idx[uniq_p[p]]]
        boots[bi] = float(np.mean(arr[idxs]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def parent_cluster_boot_diff(
    a: np.ndarray,
    b: np.ndarray,
    parent_ids: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Parent-cluster bootstrap paired difference (a - b) with 95% CI and two-sided p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    p_to_idx: dict[str, list[int]] = {}
    for i, pid in enumerate(parent_ids):
        p_to_idx.setdefault(pid, []).append(i)
    uniq_p = sorted(p_to_idx)
    n_p = len(uniq_p)
    obs = float(np.mean(diff))
    if n_p < 2:
        return {
            "n_clusters": n_p,
            "mean_diff": round(obs, 4),
            "ci95_lo": round(obs, 4),
            "ci95_hi": round(obs, 4),
            "p_two_sided": 1.0,
        }
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, n_p, size=n_p)
        idxs = [ix for p in pick.tolist() for ix in p_to_idx[uniq_p[p]]]
        boots[bi] = float(np.mean(diff[idxs]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p_two = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {
        "n_clusters": n_p,
        "mean_diff": round(obs, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "p_two_sided": round(min(p_two, 1.0), 4),
    }


def _evaluate_drug_split_shortcut(
    x_fp: np.ndarray,
    y_consensus: np.ndarray,
    y_null_only: np.ndarray,
    has_null_mask: np.ndarray,
    folds: np.ndarray,
    null_k: int,
    ridge_alpha: float,
    n_boot: int,
    seed: int,
    parent_ids: list[str] | None = None,
    is_expr_de_mask: np.ndarray | None = None,
    log_umi: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit Morgan->LFC Ridge strictly inside each fold with within-fold PDS & centered r."""
    n_drugs, n_genes = y_consensus.shape
    p_ids = parent_ids if parent_ids is not None else [str(i) for i in range(n_drugs)]
    de_mask = (
        is_expr_de_mask if is_expr_de_mask is not None else np.ones(n_drugs, dtype=bool)
    )
    umi_vec = (
        np.asarray(log_umi, dtype=np.float64)
        if log_umi is not None
        else np.zeros(n_drugs, dtype=np.float64)
    )

    pds_by_m: dict[str, np.ndarray] = {
        m: np.zeros(n_drugs, dtype=np.float64) for m in MATCHED_BASELINES
    }
    r_by_m: dict[str, np.ndarray] = {
        m: np.zeros(n_drugs, dtype=np.float64) for m in MATCHED_BASELINES
    }
    r_nuis_arr = np.zeros(n_drugs, dtype=np.float64)
    r_res_direct_arr = np.zeros(n_drugs, dtype=np.float64)
    pds_res_direct_arr = np.zeros(n_drugs, dtype=np.float64)

    true_nuis_e = np.zeros(n_drugs, dtype=np.float64)
    pred_nuis_e = np.zeros(n_drugs, dtype=np.float64)
    true_all5_e = np.zeros(n_drugs, dtype=np.float64)
    pred_all5_e = np.zeros(n_drugs, dtype=np.float64)
    align_shares: list[float] = []

    for fold_id in sorted(set(folds.tolist())):
        te = folds == int(fold_id)
        tr = ~te

        # Fit Ridge model strictly on training fold
        model_full = Ridge(alpha=ridge_alpha, fit_intercept=True)
        model_full.fit(x_fp[tr], y_consensus[tr])
        p_full = np.asarray(model_full.predict(x_fp[te]), dtype=np.float64)
        y_te = y_consensus[te]

        # Fit all matched-rank nuisance bases strictly inside training fold
        mu_tr = y_consensus[tr].mean(axis=0, keepdims=True)
        b_gm1 = _unit_vec(mu_tr)
        b_umi1 = _umi_slope_vec(y_consensus[tr], umi_vec[tr])
        b_null1 = _svd_basis(y_null_only[tr & has_null_mask], 1)
        b_nullk = _svd_basis(y_null_only[tr & has_null_mask], null_k)
        b_all1 = _svd_basis(y_consensus[tr], 1)
        b_all5 = _svd_basis(y_consensus[tr], 5)
        b_de5 = _svd_basis(y_consensus[tr & de_mask], 5)

        proj_bases: dict[str, np.ndarray] = {
            "GlobalMeanProj_k1": b_gm1,
            "UMI_Slope_Proj_k1": b_umi1,
            "TargetNull_k1": b_null1,
            "TargetNull_k5": b_nullk,
            "AllDrugs_SVD_k1": b_all1,
            "AllDrugs_SVD_k5": b_all5,
            "TargetExprDE_SVD_k5": b_de5,
        }

        # Raw & GlobalMeanSub (strictly within-fold PDS & centered r)
        pds_by_m["raw"][te] = perturbation_discrimination_scores(y_te, p_full)
        r_by_m["raw"][te] = profile_pearson_rows(y_te, p_full)

        yt_gm = y_te - mu_tr
        yp_gm = p_full - mu_tr
        pds_by_m["GlobalMeanSub"][te] = perturbation_discrimination_scores(yt_gm, yp_gm)
        r_by_m["GlobalMeanSub"][te] = profile_pearson_rows(yt_gm, yp_gm)

        # Orthogonal projection variants: center test residual by training residual mean
        for mname, basis in proj_bases.items():
            tr_res_mean = _proj_out(y_consensus[tr], basis).mean(axis=0, keepdims=True)
            yt_c = _proj_out(y_te, basis) - tr_res_mean
            yp_c = _proj_out(p_full, basis) - tr_res_mean
            pds_by_m[mname][te] = perturbation_discrimination_scores(yt_c, yp_c)
            r_by_m[mname][te] = profile_pearson_rows(yt_c, yp_c)

        # Direct residual Ridge trained on TargetNull_k residual
        y_tr_res = _proj_out(y_consensus[tr], b_nullk)
        tr_res_mean_nk = y_tr_res.mean(axis=0, keepdims=True)
        model_res = Ridge(alpha=ridge_alpha, fit_intercept=True)
        model_res.fit(x_fp[tr], y_tr_res)
        p_res_dir = np.asarray(model_res.predict(x_fp[te]), dtype=np.float64)
        yt_nk = _proj_out(y_te, b_nullk) - tr_res_mean_nk
        yp_dir_nk = p_res_dir - tr_res_mean_nk
        r_res_direct_arr[te] = profile_pearson_rows(yt_nk, yp_dir_nk)
        pds_res_direct_arr[te] = perturbation_discrimination_scores(yt_nk, yp_dir_nk)

        # Nuisance energy concentration & alignment share (TargetNull_k and AllDrugs_SVD_k5)
        y_te_nuis = (y_te @ b_nullk.T) @ b_nullk if b_nullk.shape[0] > 0 else np.zeros_like(y_te)
        p_te_nuis = (
            (p_full @ b_nullk.T) @ b_nullk if b_nullk.shape[0] > 0 else np.zeros_like(p_full)
        )
        y_te_res_raw = y_te - y_te_nuis
        p_te_res_raw = p_full - p_te_nuis
        r_nuis_arr[te] = profile_pearson_rows(y_te_nuis, p_te_nuis)

        te_tot = np.sum(y_te**2, axis=1)
        pe_tot = np.sum(p_full**2, axis=1)
        true_nuis_e[te] = np.where(
            te_tot > 1e-12, np.sum(y_te_nuis**2, axis=1) / np.maximum(te_tot, 1e-12), 0.0
        )
        pred_nuis_e[te] = np.where(
            pe_tot > 1e-12, np.sum(p_te_nuis**2, axis=1) / np.maximum(pe_tot, 1e-12), 0.0
        )

        y_te_a5 = (y_te @ b_all5.T) @ b_all5 if b_all5.shape[0] > 0 else np.zeros_like(y_te)
        p_te_a5 = (p_full @ b_all5.T) @ b_all5 if b_all5.shape[0] > 0 else np.zeros_like(p_full)
        true_all5_e[te] = np.where(
            te_tot > 1e-12, np.sum(y_te_a5**2, axis=1) / np.maximum(te_tot, 1e-12), 0.0
        )
        pred_all5_e[te] = np.where(
            pe_tot > 1e-12, np.sum(p_te_a5**2, axis=1) / np.maximum(pe_tot, 1e-12), 0.0
        )

        dot_n = np.sum(y_te_nuis * p_te_nuis, axis=1)
        dot_r = np.sum(y_te_res_raw * p_te_res_raw, axis=1)
        dot_tot = dot_n + dot_r
        pos = dot_tot > 1e-6
        if np.any(pos):
            align_shares.extend((dot_n[pos] / dot_tot[pos]).tolist())

    matched_summary: dict[str, Any] = {}
    for m in MATCHED_BASELINES:
        matched_summary[m] = {
            "within_fold_pds": round(float(np.mean(pds_by_m[m])), 4),
            "within_fold_pds_ci95": parent_cluster_boot_ci(pds_by_m[m], p_ids, n_boot, seed),
            "centered_r": round(float(np.mean(r_by_m[m])), 4),
            "centered_r_ci95": parent_cluster_boot_ci(r_by_m[m], p_ids, n_boot, seed),
        }

    med_true_nuis = float(np.median(true_nuis_e))
    med_pred_nuis = float(np.median(pred_nuis_e))
    med_true_all5 = float(np.median(true_all5_e))
    med_pred_all5 = float(np.median(pred_all5_e))

    return {
        "n_drugs": int(n_drugs),
        "n_unique_parents": len(set(p_ids)),
        "pearson_r_Y_full": matched_summary["raw"]["centered_r"],
        "pearson_r_Y_full_ci95": matched_summary["raw"]["centered_r_ci95"],
        "pearson_r_Y_nuisance_5D": round(float(np.mean(r_nuis_arr)), 4),
        "pearson_r_Y_residual_from_full": matched_summary["TargetNull_k5"]["centered_r"],
        "pearson_r_Y_residual_from_full_ci95": matched_summary["TargetNull_k5"]["centered_r_ci95"],
        "pearson_r_Y_residual_direct": round(float(np.mean(r_res_direct_arr)), 4),
        "pearson_r_drop_full_to_residual": parent_cluster_boot_diff(
            r_by_m["TargetNull_k5"], r_by_m["raw"], p_ids, n_boot=n_boot, seed=seed
        ),
        "pds_Y_full": matched_summary["raw"]["within_fold_pds"],
        "pds_Y_full_ci95": matched_summary["raw"]["within_fold_pds_ci95"],
        "pds_Y_residual_from_full": matched_summary["TargetNull_k5"]["within_fold_pds"],
        "pds_Y_residual_from_full_ci95": matched_summary["TargetNull_k5"]["within_fold_pds_ci95"],
        "pds_Y_residual_direct": round(float(np.mean(pds_res_direct_arr)), 4),
        "pds_AllDrugs_SVD_k5": matched_summary["AllDrugs_SVD_k5"]["within_fold_pds"],
        "pds_AllDrugs_SVD_k5_ci95": matched_summary["AllDrugs_SVD_k5"]["within_fold_pds_ci95"],
        "pds_GlobalMeanSub": matched_summary["GlobalMeanSub"]["within_fold_pds"],
        "pds_GlobalMeanProj_k1": matched_summary["GlobalMeanProj_k1"]["within_fold_pds"],
        "pds_drop_full_to_residual": parent_cluster_boot_diff(
            pds_by_m["TargetNull_k5"], pds_by_m["raw"], p_ids, n_boot=n_boot, seed=seed
        ),
        "pds_paired_contrasts": {
            "TargetNull_k5_minus_raw": parent_cluster_boot_diff(
                pds_by_m["TargetNull_k5"], pds_by_m["raw"], p_ids, n_boot=n_boot, seed=seed
            ),
            "AllDrugs_SVD_k5_minus_raw": parent_cluster_boot_diff(
                pds_by_m["AllDrugs_SVD_k5"], pds_by_m["raw"], p_ids, n_boot=n_boot, seed=seed
            ),
            "TargetNull_k5_minus_GlobalMeanSub": parent_cluster_boot_diff(
                pds_by_m["TargetNull_k5"],
                pds_by_m["GlobalMeanSub"],
                p_ids,
                n_boot=n_boot,
                seed=seed,
            ),
            "AllDrugs_SVD_k5_minus_GlobalMeanSub": parent_cluster_boot_diff(
                pds_by_m["AllDrugs_SVD_k5"],
                pds_by_m["GlobalMeanSub"],
                p_ids,
                n_boot=n_boot,
                seed=seed,
            ),
            "AllDrugs_SVD_k5_minus_TargetNull_k5": parent_cluster_boot_diff(
                pds_by_m["AllDrugs_SVD_k5"],
                pds_by_m["TargetNull_k5"],
                p_ids,
                n_boot=n_boot,
                seed=seed,
            ),
        },
        "matched_rank_baselines": matched_summary,
        "median_true_nuisance_energy_frac": round(med_true_nuis, 4),
        "median_pred_nuisance_energy_frac": round(med_pred_nuis, 4),
        "shortcut_overconcentration_ratio": round(
            med_pred_nuis / max(med_true_nuis, 1e-6), 3
        ),
        "all_drugs_svd_k5_energy": {
            "median_true_energy_frac": round(med_true_all5, 4),
            "median_pred_energy_frac": round(med_pred_all5, 4),
            "overconcentration_ratio": round(med_pred_all5 / max(med_true_all5, 1e-6), 3),
        },
        "median_nuisance_alignment_share": (
            round(float(np.median(align_shares)), 4) if align_shares else None
        ),
    }


def run_shortcut_audit(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_k: int = 5,
    ridge_alpha: float = 100.0,
) -> dict[str, Any]:
    """Run perturbation-model shortcut and leakage-inflation audit."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}
    median_ctrl = np.nanmedian(np.asarray(ctrl_means, dtype=np.float64), axis=0)
    expr_idx = np.where(np.isfinite(median_ctrl) & (median_ctrl >= expr_min_ctrl_mean))[0]

    parsed = [parse_pert_key(id_to_pert[int(i)]) for i in pert_ids.tolist()]
    dose_rows = np.where(
        np.array([d is not None and abs(float(d) - dose_uM) < 1e-6 for _, d in parsed])
    )[0]
    x_dose = np.nan_to_num(np.asarray(lfc_mmap[dose_rows][:, expr_idx], dtype=np.float32), nan=0.0)

    # Join per-drug UMI count at dose_uM for UMI_Slope_Proj_k1 baseline
    smp_dose = _as_dataframe(
        samples_df[
            (~_as_series(samples_df, "is_dmso_control"))
            & ((_as_series(samples_df, "dose_uM") - dose_uM).abs() < 1e-6)
        ]
    )
    drug_qc = smp_dose.groupby("drug", as_index=False).agg(
        mean_tscp_count=("mean_tscp_count", "mean"),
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
        present_mask[i] = True

        tlist = drug_to_targets.get(d_str, [])
        if tlist and all(t in depmap_genes for t in tlist):
            null_idxs: list[int] = []
            for l_idx, mid in zip(
                all_idxs.tolist(),
                _as_series(grp, "depmap_id").fillna("").astype(str).tolist(),
                strict=True,
            ):
                if mid in valid_models:
                    vals = [float(expr_df.at[mid, t]) for t in tlist]
                    if max(vals) <= null_max:
                        null_idxs.append(l_idx)
            if len(null_idxs) >= 5:
                y_null_only[i] = x_dose[null_idxs].mean(axis=0)
                has_null[i] = True

    keep = present_mask
    vd = _as_dataframe(valid_drugs[keep]).reset_index(drop=True)
    x_fp = x_fp[keep]
    y_consensus = y_consensus[keep]
    y_null_only = y_null_only[keep]
    has_null = has_null[keep]

    parent_stereo_ids = _as_series(vd, "parent_stereo_id").astype(str).tolist()
    is_expr_de = (
        _as_series(vd, "stratum")
        .isin(["D_ubiquitous_or_mid_single", "E_multi_target_expressed"])
        .to_numpy(dtype=bool)
    )
    med_umi = float(_as_series(vd, "mean_tscp_count").median())
    log_umi = np.log1p(
        _as_series(vd, "mean_tscp_count").fillna(med_umi).to_numpy(dtype=np.float64)
    )

    split_axes = {
        "murcko_scaffold": "fold_murcko_scaffold",
        "target_family": "fold_target_family",
        "plate_batch": "fold_plate_batch",
        "naive_random_audit_only": "fold_naive_random_audit_only",
    }

    n_boot = cfg.target_null_audit.bootstrap_resamples
    split_results: dict[str, Any] = {}
    for axis_name, col in split_axes.items():
        folds = _as_series(vd, col).astype(int).to_numpy()
        split_results[axis_name] = _evaluate_drug_split_shortcut(
            x_fp=x_fp,
            y_consensus=y_consensus,
            y_null_only=y_null_only,
            has_null_mask=has_null,
            folds=folds,
            null_k=null_k,
            ridge_alpha=ridge_alpha,
            n_boot=n_boot,
            seed=cfg.seed,
            parent_ids=parent_stereo_ids,
            is_expr_de_mask=is_expr_de,
            log_umi=log_umi,
        )

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "null_k": null_k,
        "ridge_alpha": ridge_alpha,
        "n_expressed_genes": n_genes,
        "n_rdkit_valid_drugs_evaluated": int(len(vd)),
        "n_unique_parents_evaluated": len(set(parent_stereo_ids)),
        "n_target_null_basis_drugs": int(has_null.sum()),
        "drug_shortcut_audit_by_split": split_results,
    }

    (out_dir / "shortcut_audit_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
