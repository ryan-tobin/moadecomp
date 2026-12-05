"""Rigor audit — mean-baseline disentanglement, dose scaling, shuffles, and confounders."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets
from moadecomp.eval.phase0_gate2 import parse_pert_key
from moadecomp.eval.phase0_gate3 import paired_bootstrap_diff
from moadecomp.eval.phase3_prism_decomp import _safe_stat_float
from moadecomp.eval.phase3_replogle_ablation import (
    _load_replogle_collapsed,
    _rank_single_target,
    _row_l2_normalize,
)
from moadecomp.eval.phase3_shortcut_audit import (
    _evaluate_drug_split_shortcut,
    perturbation_discrimination_scores,
    profile_pearson_rows,
    smiles_to_morgan_fp,
)
from moadecomp.features.subspaces import TargetNullSubspaceDecomposer


def _cosine_1d(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _load_dose_drug_matrices(
    cfg: ExperimentConfig,
    dose_uM: float,
    expr_min_ctrl_mean: float = 0.1,
) -> dict[str, Any]:
    """Build aligned per-drug Morgan FP, consensus LFC, and target-null LFC matrices at dose_uM."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"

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
    return {
        "drugs_df": vd,
        "x_fp": x_fp[present_mask],
        "y_consensus": y_consensus[present_mask],
        "y_expressing": y_expressing[present_mask],
        "used_expressing": used_expressing[present_mask],
        "y_null_only": y_null_only[present_mask],
        "has_null": has_null[present_mask],
        "expr_genes": expr_genes,
    }


def _audit_mean_vs_target_null(
    bundle: dict[str, Any],
    cfg: ExperimentConfig,
    ridge_alpha: float = 100.0,
) -> dict[str, Any]:
    """Disentangle global training mean (Ahlmann-Eltze 2025) from centered target-null PCs."""
    vd: pd.DataFrame = bundle["drugs_df"]
    x_fp: np.ndarray = bundle["x_fp"]
    y_cons: np.ndarray = bundle["y_consensus"]
    y_expr_line: np.ndarray = bundle["y_expressing"]
    used_expr: np.ndarray = bundle["used_expressing"]
    y_null: np.ndarray = bundle["y_null_only"]
    has_null: np.ndarray = bundle["has_null"]
    expr_genes: list[str] = bundle["expr_genes"]

    folds_scaff = _as_series(vd, "fold_murcko_scaffold").astype(int).to_numpy()
    folds_tfam = _as_series(vd, "fold_target_family").astype(int).to_numpy()
    n_drugs, n_genes = y_cons.shape

    # 1. Measure angle between training global mean and u_1 of uncentered target-null SVD
    cos_mean_u1: list[float] = []
    # Also evaluate shortcut & PDS on Murcko scaffold across:
    # (a) Raw Y_full, (b) GlobalMeanSub (delta over train mean), (c) GlobalMeanSub
    # + CenteredNull_k4,
    # (d) Uncentered NullProj_k1, (e) Uncentered NullProj_k5
    variants = ["raw", "global_mean_sub", "mean_plus_null_c4", "null_proj_k1", "null_proj_k5"]
    y_eval_by_v = {v: np.zeros((n_drugs, n_genes), dtype=np.float64) for v in variants}
    p_eval_by_v = {v: np.zeros((n_drugs, n_genes), dtype=np.float64) for v in variants}
    centered_nuis_pred_fracs: list[float] = []
    centered_nuis_true_fracs: list[float] = []

    for f in sorted(set(folds_scaff.tolist())):
        te = folds_scaff == int(f)
        tr = ~te
        tr_mean = y_cons[tr].mean(axis=0, keepdims=True)

        dec_k1 = TargetNullSubspaceDecomposer(n_components=1, center_svd=False).fit(
            y_null[tr & has_null]
        )
        dec_k5 = TargetNullSubspaceDecomposer(n_components=5, center_svd=False).fit(
            y_null[tr & has_null]
        )
        cos_mean_u1.append(abs(_cosine_1d(tr_mean.ravel(), dec_k1.basis_[0])))

        # Centered target-null subspace AFTER subtracting global training mean!
        y_null_centered_tr = y_null[tr & has_null] - tr_mean
        dec_c4 = TargetNullSubspaceDecomposer(n_components=4, center_svd=True).fit(
            y_null_centered_tr
        )

        model = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(x_fp[tr], y_cons[tr])
        p_full = np.asarray(model.predict(x_fp[te]), dtype=np.float64)
        y_te = y_cons[te]

        # Variant (a) raw
        y_eval_by_v["raw"][te] = y_te
        p_eval_by_v["raw"][te] = p_full

        # Variant (b) delta over global training mean (Ahlmann-Eltze 2025 baseline)
        y_dm = y_te - tr_mean
        p_dm = p_full - tr_mean
        y_eval_by_v["global_mean_sub"][te] = y_dm
        p_eval_by_v["global_mean_sub"][te] = p_dm

        # Variant (c) delta over mean PLUS projecting out top-4 centered target-null stress PCs
        y_c4_nuis, y_c4_res, _ = dec_c4.decompose(y_dm)
        p_c4_nuis, p_c4_res, _ = dec_c4.decompose(p_dm)
        y_eval_by_v["mean_plus_null_c4"][te] = y_c4_res
        p_eval_by_v["mean_plus_null_c4"][te] = p_c4_res

        t_e = np.sum(y_dm**2, axis=1)
        p_e = np.sum(p_dm**2, axis=1)
        centered_nuis_true_fracs.extend(
            (np.sum(y_c4_nuis**2, axis=1) / np.maximum(t_e, 1e-12)).tolist()
        )
        centered_nuis_pred_fracs.extend(
            (np.sum(p_c4_nuis**2, axis=1) / np.maximum(p_e, 1e-12)).tolist()
        )

        # Variant (d) & (e) uncentered target-null k=1 and k=5
        y_eval_by_v["null_proj_k1"][te] = dec_k1.transform(y_te)
        p_eval_by_v["null_proj_k1"][te] = dec_k1.transform(p_full)
        y_eval_by_v["null_proj_k5"][te] = dec_k5.transform(y_te)
        p_eval_by_v["null_proj_k5"][te] = dec_k5.transform(p_full)

    n_boot = cfg.phase0_kill_test.bootstrap_resamples
    scaff_table: dict[str, Any] = {}
    r_by_v: dict[str, np.ndarray] = {}
    pds_by_v: dict[str, np.ndarray] = {}
    for v in variants:
        rv = profile_pearson_rows(y_eval_by_v[v], p_eval_by_v[v])
        pv = perturbation_discrimination_scores(y_eval_by_v[v], p_eval_by_v[v])
        r_by_v[v] = rv
        pds_by_v[v] = pv
        scaff_table[v] = {
            "mean_pearson_r": round(float(np.mean(rv)), 4),
            "mean_pds": round(float(np.mean(pv)), 4),
        }

    # 2. Same disentanglement on Replogle K562 retrieval (strict 5-fold target_family split)
    rep_mat, rep_targets, rep_genes = _load_replogle_collapsed(
        cfg.paths.raw_dir / "replogle2022/K562_gwps_normalized_bulk_01.h5ad"
    )
    rep_target_to_idx = {t: i for i, t in enumerate(rep_targets)}
    rep_gene_to_idx = {g: i for i, g in enumerate(rep_genes)}
    shared = [(i, rep_gene_to_idx[g]) for i, g in enumerate(expr_genes) if g in rep_gene_to_idx]
    e_idx = np.array([p[0] for p in shared], dtype=np.int32)
    r_idx = np.array([p[1] for p in shared], dtype=np.int32)
    rep_norm = _row_l2_normalize(rep_mat[:, r_idx])

    rep_meta = pd.read_parquet(cfg.paths.processed_dir / "replogle_targets_canonical.parquet")
    k562_meta = _as_dataframe(rep_meta[_as_series(rep_meta, "screen") == "K562_gwps"])
    active_targets = set(
        _as_series(_as_dataframe(k562_meta[_as_series(k562_meta, "is_crispri_active")]), "target")
        .astype(str)
        .tolist()
    )

    k562_rows: list[dict[str, Any]] = []
    targets_col = _as_series(vd, "tahoe_targets").fillna("").astype(str).tolist()
    concord_col = _as_series(vd, "target_concordance").astype(str).tolist()
    drugs_col = _as_series(vd, "drug").astype(str).tolist()

    for f in sorted(set(folds_tfam.tolist())):
        te = folds_tfam == int(f)
        tr = ~te
        tr_mean = y_cons[tr][:, e_idx].mean(axis=0)
        y_null_tr_s = y_null[tr & has_null][:, e_idx]
        dec_k1 = TargetNullSubspaceDecomposer(n_components=1, center_svd=False).fit(y_null_tr_s)
        dec_k5 = TargetNullSubspaceDecomposer(n_components=5, center_svd=False).fit(y_null_tr_s)
        dec_c4 = TargetNullSubspaceDecomposer(n_components=4, center_svd=True).fit(
            y_null_tr_s - tr_mean[None, :]
        )

        for idx_i in np.where(te)[0].tolist():
            tlist = parse_targets(targets_col[idx_i])
            if len(tlist) != 1 or tlist[0] not in rep_target_to_idx:
                continue
            target = tlist[0]
            t_idx = rep_target_to_idx[target]
            v_expr = y_expr_line[idx_i, e_idx]
            v_dm = v_expr - tr_mean
            v_mean_c4 = dec_c4.transform(v_dm[None, :])[0]
            v_k1 = dec_k1.transform(v_expr[None, :])[0]
            v_k5 = dec_k5.transform(v_expr[None, :])[0]

            rec: dict[str, Any] = {
                "drug": drugs_col[idx_i],
                "target": target,
                "used_expressing": bool(used_expr[idx_i]),
                "is_crispri_active": target in active_targets,
                "is_discordant": concord_col[idx_i] == "discordant",
            }
            for cname, vec in (
                ("M1_expressed", v_expr),
                ("GlobalMeanSub", v_dm),
                ("GlobalMean_plus_CenteredNull_k4", v_mean_c4),
                ("NullProj_k1", v_k1),
                ("NullProj_k5", v_k5),
            ):
                pct, r1, _ = _rank_single_target(vec, rep_norm, t_idx)
                rec[f"{cname}_pct"] = pct
                rec[f"{cname}_rank"] = r1
            k562_rows.append(rec)

    kdf = pd.DataFrame(k562_rows)
    expr_df_k = _as_dataframe(kdf[_as_series(kdf, "used_expressing")])
    concord_df_k = _as_dataframe(expr_df_k[~_as_series(expr_df_k, "is_discordant")])
    active_df_k = _as_dataframe(expr_df_k[_as_series(expr_df_k, "is_crispri_active")])

    def _summarize_k562_sub(df_s: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_drugs": int(len(df_s)),
            "methods": {},
            "paired_vs_global_mean": {},
        }
        gm = _as_series(df_s, "GlobalMeanSub_pct").to_numpy(dtype=np.float64)
        gm_t5 = (gm >= 0.95).astype(np.float64)
        for cname in (
            "M1_expressed",
            "GlobalMeanSub",
            "GlobalMean_plus_CenteredNull_k4",
            "NullProj_k1",
            "NullProj_k5",
        ):
            p = _as_series(df_s, f"{cname}_pct").to_numpy(dtype=np.float64)
            r = _as_series(df_s, f"{cname}_rank").to_numpy(dtype=np.float64)
            out["methods"][cname] = {
                "mean_pct": round(float(np.mean(p)), 4),
                "top1pct": round(float(np.mean(p >= 0.99)), 4),
                "top5pct": round(float(np.mean(p >= 0.95)), 4),
                "mrr": round(float(np.mean(1.0 / np.maximum(r, 1.0))), 5),
            }
            if cname != "GlobalMeanSub":
                out["paired_vs_global_mean"][f"{cname}_minus_GlobalMean_pct"] = (
                    paired_bootstrap_diff(p, gm, n_resamples=n_boot, seed=cfg.seed)
                )
                out["paired_vs_global_mean"][f"{cname}_minus_GlobalMean_top5"] = (
                    paired_bootstrap_diff(
                        (p >= 0.95).astype(np.float64), gm_t5, n_resamples=n_boot, seed=cfg.seed
                    )
                )
        return out

    return {
        "cosine_global_mean_vs_target_null_u1_across_folds": [round(c, 4) for c in cos_mean_u1],
        "mean_cosine_global_mean_vs_u1": round(float(np.mean(cos_mean_u1)), 4),
        "centered_non_mean_null_c4_energy": {
            "median_true_centered_nuis_frac": round(float(np.median(centered_nuis_true_fracs)), 4),
            "median_pred_centered_nuis_frac": round(float(np.median(centered_nuis_pred_fracs)), 4),
            "centered_overconcentration_ratio": round(
                float(np.median(centered_nuis_pred_fracs))
                / max(float(np.median(centered_nuis_true_fracs)), 1e-6),
                3,
            ),
        },
        "murcko_scaffold_shortcut_disentanglement": {
            "metrics": scaff_table,
            "paired_pds_mean_plus_c4_minus_global_mean": paired_bootstrap_diff(
                pds_by_v["mean_plus_null_c4"],
                pds_by_v["global_mean_sub"],
                n_resamples=n_boot,
                seed=cfg.seed,
            ),
            "paired_pds_null_k5_minus_global_mean": paired_bootstrap_diff(
                pds_by_v["null_proj_k5"],
                pds_by_v["global_mean_sub"],
                n_resamples=n_boot,
                seed=cfg.seed,
            ),
            "paired_r_drop_after_mean_sub_to_c4": paired_bootstrap_diff(
                r_by_v["mean_plus_null_c4"],
                r_by_v["global_mean_sub"],
                n_resamples=n_boot,
                seed=cfg.seed,
            ),
        },
        "replogle_k562_disentanglement_and_discordance_sensitivity": {
            "target_expressing_all": _summarize_k562_sub(expr_df_k),
            "target_expressing_excluding_16_discordant": _summarize_k562_sub(concord_df_k),
            "crispri_active": _summarize_k562_sub(active_df_k),
        },
    }


def _audit_negative_control_shuffles(
    bundle: dict[str, Any],
    seeds: list[int],
    null_k: int = 5,
    ridge_alpha: float = 100.0,
) -> dict[str, Any]:
    """Run multi-seed label-shuffle negative controls on murcko_scaffold split."""
    vd: pd.DataFrame = bundle["drugs_df"]
    x_fp: np.ndarray = bundle["x_fp"]
    y_cons: np.ndarray = bundle["y_consensus"]
    y_null: np.ndarray = bundle["y_null_only"]
    has_null: np.ndarray = bundle["has_null"]
    folds = _as_series(vd, "fold_murcko_scaffold").astype(int).to_numpy()

    per_seed: list[dict[str, float]] = []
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
            n_boot=200,
            seed=s,
        )
        per_seed.append(
            {
                "seed": float(s),
                "r_full": float(res["pearson_r_Y_full"]),
                "r_residual": float(res["pearson_r_Y_residual_from_full"]),
                "pds_full": float(res["pds_Y_full"]),
                "pds_residual": float(res["pds_Y_residual_from_full"]),
            }
        )

    return {
        "n_seeds": len(seeds),
        "per_seed": per_seed,
        "mean_r_full_shuffled": round(float(np.mean([d["r_full"] for d in per_seed])), 4),
        "mean_r_residual_shuffled": round(float(np.mean([d["r_residual"] for d in per_seed])), 4),
        "mean_pds_full_shuffled": round(float(np.mean([d["pds_full"] for d in per_seed])), 4),
        "mean_pds_residual_shuffled": round(
            float(np.mean([d["pds_residual"] for d in per_seed])), 4
        ),
    }


def _audit_qc_and_well_confounders(cfg: ExperimentConfig) -> dict[str, Any]:
    """Check correlation of Phase 3A null_energy_frac with well order, mito %, and gene count."""
    pan_df = pd.read_csv(cfg.paths.results_dir / "phase3/pan_atlas_moa_decomposition.csv")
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

    out: dict[str, Any] = {"n_drugs_matched_qc": int(len(merged)), "correlations": {}}
    for col in ("mean_well_order", "mean_pcnt_mito", "mean_gene_count", "mean_tscp_count"):
        x_val = _as_series(merged, col).to_numpy(dtype=np.float64)
        res = spearmanr(y_null_e, x_val)
        out["correlations"][col] = {
            "spearman_rho": round(_safe_stat_float(res), 4),
            "p_value": round(_safe_stat_float(getattr(res, "pvalue", float("nan"))), 5),
        }
    return out


def run_phase4a_rigor_audit(cfg: ExperimentConfig) -> dict[str, Any]:
    """Execute complete Phase 4A rigor audit and save phase4a_rigor_summary.json."""
    out_dir = cfg.paths.results_dir / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_5 = _load_dose_drug_matrices(cfg, dose_uM=5.0)

    # 1. Mean-baseline vs. centered target-null PCs + discordance exclusion sensitivity
    mean_vs_null = _audit_mean_vs_target_null(bundle_5, cfg)

    # 2. Dose-scaling audit across 0.05, 0.5, 5.0 uM (murcko_scaffold & plate_batch)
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
                n_boot=1000,
                seed=cfg.seed,
            ),
            "plate_batch": _evaluate_drug_split_shortcut(
                x_fp=b["x_fp"],
                y_consensus=b["y_consensus"],
                y_null_only=b["y_null_only"],
                has_null_mask=b["has_null"],
                folds=_as_series(vd, "fold_plate_batch").astype(int).to_numpy(),
                null_k=5,
                ridge_alpha=100.0,
                n_boot=1000,
                seed=cfg.seed,
            ),
        }

    # 3. Rank sensitivity sweep (null_k in 0, 1, 2, 3, 5, 10, 20) on murcko_scaffold
    folds_scaff = _as_series(bundle_5["drugs_df"], "fold_murcko_scaffold").astype(int).to_numpy()
    rank_sweep: dict[str, Any] = {}
    for k in (0, 1, 2, 3, 5, 10, 20):
        rk = _evaluate_drug_split_shortcut(
            x_fp=bundle_5["x_fp"],
            y_consensus=bundle_5["y_consensus"],
            y_null_only=bundle_5["y_null_only"],
            has_null_mask=bundle_5["has_null"],
            folds=folds_scaff,
            null_k=k,
            ridge_alpha=100.0,
            n_boot=500,
            seed=cfg.seed,
        )
        rank_sweep[f"k{k}"] = {
            "r_residual": rk["pearson_r_Y_residual_from_full"],
            "pds_residual": rk["pds_Y_residual_from_full"],
            "true_nuis_E": rk["median_true_nuisance_energy_frac"],
            "pred_nuis_E": rk["median_pred_nuisance_energy_frac"],
        }

    # 4. 5-seed label-shuffle negative controls
    shuffles = _audit_negative_control_shuffles(bundle_5, seeds=cfg.multi_seeds)

    # 5. Huang well-order & single-cell QC confounder correlations
    qc_confounders = _audit_qc_and_well_confounders(cfg)

    summary: dict[str, Any] = {
        "mean_vs_target_null_disentanglement": mean_vs_null,
        "dose_scaling_audit": dose_scaling,
        "rank_sensitivity_murcko_scaffold": rank_sweep,
        "negative_control_label_shuffles": shuffles,
        "qc_and_well_layout_confounders": qc_confounders,
    }
    (out_dir / "phase4a_rigor_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
