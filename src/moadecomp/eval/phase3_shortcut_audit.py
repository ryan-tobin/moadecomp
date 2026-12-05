"""Perturbation-prediction shortcut audit (Y_full vs Y_nuisance vs Y_residual)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets
from moadecomp.eval.phase0_gate2 import parse_pert_key
from moadecomp.eval.phase0_gate3 import paired_bootstrap_diff
from moadecomp.features.subspaces import TargetNullSubspaceDecomposer

rdBase.DisableLog("rdApp.*")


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


def _boot_ci_mean(vals: np.ndarray, n_boot: int, seed: int) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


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
) -> dict[str, Any]:
    """Fit Morgan->LFC Ridge strictly inside each fold and decompose OOF accuracy."""
    n_drugs, n_genes = y_consensus.shape
    pred_full_oof = np.zeros((n_drugs, n_genes), dtype=np.float64)
    pred_res_direct_oof = np.zeros((n_drugs, n_genes), dtype=np.float64)
    y_nuis_oof = np.zeros((n_drugs, n_genes), dtype=np.float64)
    y_res_oof = np.zeros((n_drugs, n_genes), dtype=np.float64)
    pred_full_in_nuis = np.zeros((n_drugs, n_genes), dtype=np.float64)
    pred_full_in_res = np.zeros((n_drugs, n_genes), dtype=np.float64)

    for fold_id in sorted(set(folds.tolist())):
        test_mask = folds == int(fold_id)
        train_mask = ~test_mask

        # Fit target-null subspace strictly inside training fold
        tr_null_mask = train_mask & has_null_mask
        decomposer = TargetNullSubspaceDecomposer(n_components=null_k, center_svd=False).fit(
            y_null_only[tr_null_mask]
        )

        # Decompose training and held-out true targets with the training-fold basis
        _, y_tr_res, _ = decomposer.decompose(y_consensus[train_mask])
        y_te_nuis, y_te_res, _ = decomposer.decompose(y_consensus[test_mask])
        y_nuis_oof[test_mask] = y_te_nuis
        y_res_oof[test_mask] = y_te_res

        # Model A: Standard perturbation predictor trained on Y_full
        model_full = Ridge(alpha=ridge_alpha, fit_intercept=True)
        model_full.fit(x_fp[train_mask], y_consensus[train_mask])
        p_full = np.asarray(model_full.predict(x_fp[test_mask]), dtype=np.float64)
        pred_full_oof[test_mask] = p_full

        # Decompose Model A's predictions onto the exact same orthogonal subspaces
        p_nuis, p_res, _ = decomposer.decompose(p_full)
        pred_full_in_nuis[test_mask] = p_nuis
        pred_full_in_res[test_mask] = p_res

        # Model B: Deconfounded predictor trained directly on Y_residual
        model_res = Ridge(alpha=ridge_alpha, fit_intercept=True)
        model_res.fit(x_fp[train_mask], y_tr_res)
        pred_res_direct_oof[test_mask] = np.asarray(
            model_res.predict(x_fp[test_mask]), dtype=np.float64
        )

    # Profile Pearson r across drugs
    r_full = profile_pearson_rows(y_consensus, pred_full_oof)
    r_nuis = profile_pearson_rows(y_nuis_oof, pred_full_in_nuis)
    r_res_from_full = profile_pearson_rows(y_res_oof, pred_full_in_res)
    r_res_direct = profile_pearson_rows(y_res_oof, pred_res_direct_oof)

    # Perturbation Discrimination Score (PDS)
    pds_full = perturbation_discrimination_scores(y_consensus, pred_full_oof)
    pds_res_from_full = perturbation_discrimination_scores(y_res_oof, pred_full_in_res)
    pds_res_direct = perturbation_discrimination_scores(y_res_oof, pred_res_direct_oof)

    # Exact orthogonal dot-product attribution of predictive alignment on Y_full:
    # <y_full, pred_full> == <y_nuis, p_nuis> + <y_res, p_res>
    dot_nuis = np.sum(y_nuis_oof * pred_full_in_nuis, axis=1)
    dot_res = np.sum(y_res_oof * pred_full_in_res, axis=1)
    dot_total = dot_nuis + dot_res
    pos_mask = dot_total > 1e-6
    nuis_align_share = (
        float(np.median(dot_nuis[pos_mask] / dot_total[pos_mask]))
        if np.any(pos_mask)
        else float("nan")
    )

    # Energy fraction of the model's OWN predictions concentrated in the 5-D target-null subspace!
    pred_e_tot = np.sum(pred_full_oof**2, axis=1)
    pred_e_nuis = np.sum(pred_full_in_nuis**2, axis=1)
    pred_nuis_energy_frac = np.where(
        pred_e_tot > 1e-12, pred_e_nuis / np.maximum(pred_e_tot, 1e-12), 0.0
    )

    true_e_tot = np.sum(y_consensus**2, axis=1)
    true_e_nuis = np.sum(y_nuis_oof**2, axis=1)
    true_nuis_energy_frac = np.where(
        true_e_tot > 1e-12, true_e_nuis / np.maximum(true_e_tot, 1e-12), 0.0
    )

    return {
        "n_drugs": int(n_drugs),
        "pearson_r_Y_full": round(float(np.mean(r_full)), 4),
        "pearson_r_Y_full_ci95": _boot_ci_mean(r_full, n_boot, seed),
        "pearson_r_Y_nuisance_5D": round(float(np.mean(r_nuis)), 4),
        "pearson_r_Y_residual_from_full": round(float(np.mean(r_res_from_full)), 4),
        "pearson_r_Y_residual_from_full_ci95": _boot_ci_mean(r_res_from_full, n_boot, seed),
        "pearson_r_Y_residual_direct": round(float(np.mean(r_res_direct)), 4),
        "pearson_r_drop_full_to_residual": paired_bootstrap_diff(
            r_res_from_full, r_full, n_resamples=n_boot, seed=seed
        ),
        "pds_Y_full": round(float(np.mean(pds_full)), 4),
        "pds_Y_full_ci95": _boot_ci_mean(pds_full, n_boot, seed),
        "pds_Y_residual_from_full": round(float(np.mean(pds_res_from_full)), 4),
        "pds_Y_residual_from_full_ci95": _boot_ci_mean(pds_res_from_full, n_boot, seed),
        "pds_Y_residual_direct": round(float(np.mean(pds_res_direct)), 4),
        "pds_drop_full_to_residual": paired_bootstrap_diff(
            pds_res_from_full, pds_full, n_resamples=n_boot, seed=seed
        ),
        "median_true_nuisance_energy_frac": round(float(np.median(true_nuis_energy_frac)), 4),
        "median_pred_nuisance_energy_frac": round(float(np.median(pred_nuis_energy_frac)), 4),
        "shortcut_overconcentration_ratio": round(
            float(
                np.median(pred_nuis_energy_frac)
                / max(float(np.median(true_nuis_energy_frac)), 1e-6)
            ),
            3,
        ),
        "median_nuisance_alignment_share": round(nuis_align_share, 4),
    }


def run_phase3c_shortcut_audit(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_k: int = 5,
    ridge_alpha: float = 100.0,
) -> dict[str, Any]:
    """Run Phase 3C perturbation-model shortcut and leakage-inflation audit."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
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

    row_df = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(ctx_ids[int(r)])] for r in dose_rows.tolist()],
            "drug": [parsed[int(r)][0].strip() for r in dose_rows.tolist()],
        }
    ).merge(_as_dataframe(cells_df[["ctx_cvcl", "depmap_id"]]), on="ctx_cvcl", how="left")

    # Build aligned per-drug matrices matching splits_drugs order (RDKit-valid drugs only)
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
    )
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
    null_max = cfg.phase0_kill_test.target_null_max_log2_tpm1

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

    split_axes = {
        "murcko_scaffold": "fold_murcko_scaffold",
        "target_family": "fold_target_family",
        "plate_batch": "fold_plate_batch",
        "naive_random_audit_only": "fold_naive_random_audit_only",
    }

    n_boot = cfg.phase0_kill_test.bootstrap_resamples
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
        )

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "null_k": null_k,
        "ridge_alpha": ridge_alpha,
        "n_expressed_genes": n_genes,
        "n_rdkit_valid_drugs_evaluated": int(len(vd)),
        "n_target_null_basis_drugs": int(has_null.sum()),
        "drug_shortcut_audit_by_split": split_results,
    }

    (out_dir / "phase3c_shortcut_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
