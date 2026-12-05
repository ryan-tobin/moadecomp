"""Frozen external cross-lineage validation on Replogle RPE1 Perturb-seq."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.replogle_k562_ablation import (
    _load_replogle_collapsed,
    _rank_single_target,
    _row_l2_normalize,
    _summarize_condition,
)
from moadecomp.eval.replogle_pilot import paired_bootstrap_diff
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import parse_pert_key
from moadecomp.features.subspaces import (
    JointMoADecomposer,
    PrismViabilityDecomposer,
    TargetNullSubspaceDecomposer,
)


def _fit_centered_null_basis(x_null: np.ndarray, global_mean: np.ndarray, k: int = 4) -> np.ndarray:
    """Fit top-k right singular vectors of mean-centered target-null drug profiles."""
    centered = np.nan_to_num(x_null.astype(np.float64) - global_mean[None, :], nan=0.0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rank = min(k, int(vt.shape[0]))
    return np.asarray(vt[:rank], dtype=np.float64)


def _summarize_strata(
    eval_df: pd.DataFrame,
    condition_names: list[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute bootstrap summaries and paired comparisons across pre-specified RPE1 strata."""
    subsets: dict[str, pd.DataFrame] = {
        "all_matched_single_target": eval_df,
        "target_expressing_only": _as_dataframe(
            eval_df[_as_series(eval_df, "used_target_expressing_lines")]
        ),
        "crispri_active_targets": _as_dataframe(
            eval_df[
                _as_series(eval_df, "used_target_expressing_lines")
                & _as_series(eval_df, "is_crispri_active_rpe1")
            ]
        ),
        "clean_excluding_discordant": _as_dataframe(
            eval_df[
                _as_series(eval_df, "used_target_expressing_lines")
                & (_as_series(eval_df, "target_concordance") != "discordant")
            ]
        ),
    }

    strata_results: dict[str, Any] = {}
    compare_conds = (
        "GlobalMeanSub",
        "GlobalMean_plus_NullC4",
        "M4_null_proj_k1",
        "M4_null_proj_k5",
        "M5_prism_viab_proj",
        "M6_joint_k1",
        "M6_joint_k5",
    )

    for sname, df_sub in subsets.items():
        if df_sub.empty:
            continue
        cond_table: dict[str, Any] = {}
        for cname in condition_names:
            cond_table[cname] = _summarize_condition(
                df_sub, f"{cname}_pct", f"{cname}_rank", n_boot=n_boot, seed=seed
            )

        m0_pct = _as_series(df_sub, "M0_raw_pct").to_numpy(dtype=np.float64)
        m1_pct = _as_series(df_sub, "M1_expressed_pct").to_numpy(dtype=np.float64)
        gm_pct = _as_series(df_sub, "GlobalMeanSub_pct").to_numpy(dtype=np.float64)
        m0_t5 = (m0_pct >= 0.95).astype(np.float64)
        gm_t5 = (gm_pct >= 0.95).astype(np.float64)

        boots: dict[str, Any] = {}
        for cname in compare_conds:
            if f"{cname}_pct" not in df_sub.columns:
                continue
            cp = _as_series(df_sub, f"{cname}_pct").to_numpy(dtype=np.float64)
            ct5 = (cp >= 0.95).astype(np.float64)
            boots[f"{cname}_minus_M0_pct"] = paired_bootstrap_diff(
                cp, m0_pct, n_resamples=n_boot, seed=seed
            )
            boots[f"{cname}_minus_M1_pct"] = paired_bootstrap_diff(
                cp, m1_pct, n_resamples=n_boot, seed=seed
            )
            boots[f"{cname}_minus_GlobalMean_pct"] = paired_bootstrap_diff(
                cp, gm_pct, n_resamples=n_boot, seed=seed
            )
            boots[f"{cname}_minus_M0_top5"] = paired_bootstrap_diff(
                ct5, m0_t5, n_resamples=n_boot, seed=seed
            )
            boots[f"{cname}_minus_GlobalMean_top5"] = paired_bootstrap_diff(
                ct5, gm_t5, n_resamples=n_boot, seed=seed
            )

        strata_results[sname] = {"conditions": cond_table, "paired_bootstrap": boots}

    return strata_results


def run_replogle_rpe1_external(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Evaluate frozen Tahoe-trained moadecomp on untouched Replogle RPE1 Perturb-seq."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load untouched Replogle RPE1 pseudobulk + canonical CRISPRi activity metadata
    rep_mat, rep_targets, rep_genes = _load_replogle_collapsed(
        raw_dir / "replogle2022/rpe1_normalized_bulk_01.h5ad"
    )
    rep_target_to_idx = {t: i for i, t in enumerate(rep_targets)}
    rep_gene_to_idx = {g: i for i, g in enumerate(rep_genes)}

    rep_meta = pd.read_parquet(proc_dir / "replogle_targets_canonical.parquet")
    rpe1_meta = _as_dataframe(rep_meta[_as_series(rep_meta, "screen") == "RPE1"])
    active_rpe1_targets = set(
        _as_series(_as_dataframe(rpe1_meta[_as_series(rpe1_meta, "is_crispri_active")]), "target")
        .astype(str)
        .tolist()
    )

    # 2. Load PIE_tahoe100m shared-gene matrices at locked 5.0 uM dose & 0.1 ctrl_mean cutoff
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

    # 3. Join canonical Tahoe tables (cells, drugs, splits, PRISM)
    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
    prism_df = pd.read_parquet(proc_dir / "prism_tahoe_viability.parquet")
    splits_drugs = pd.read_parquet(proc_dir / "splits_drugs.parquet")

    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    valid_models = set(expr_df.index.tolist())
    depmap_genes = set(expr_df.columns.tolist())

    row_df = pd.DataFrame(
        {
            "local_idx": np.arange(len(dose_rows), dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(ctx_ids[int(r)])] for r in dose_rows.tolist()],
            "drug": [parsed[int(r)][0].strip() for r in dose_rows.tolist()],
        }
    )
    row_df = (
        row_df.merge(_as_dataframe(cells_df[["ctx_cvcl", "depmap_id"]]), on="ctx_cvcl", how="left")
        .merge(
            _as_dataframe(splits_drugs[["drug", "parent_id", "fold_target_family"]]),
            on="drug",
            how="inner",
        )
        .merge(
            _as_dataframe(prism_df[["drug", "ctx_cvcl", "prism_lfc"]]),
            on=["drug", "ctx_cvcl"],
            how="left",
        )
    )

    drug_to_targets = {
        str(d): parse_targets(t)
        for d, t in zip(
            _as_series(drugs_df, "drug").astype(str).tolist(),
            _as_series(drugs_df, "tahoe_targets").fillna("").astype(str).tolist(),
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
        null_vecs = [
            x_expr[_as_series(grp, "local_idx").astype(int).to_numpy()].mean(axis=0)
            for _d, grp in tr_null.groupby("drug", sort=False)
            if len(grp) >= 5
        ]
        x_null_tr = np.vstack(null_vecs)

        all_drug_vecs = [
            x_expr[_as_series(grp, "local_idx").astype(int).to_numpy()].mean(axis=0)
            for _d, grp in train_df.groupby("drug", sort=False)
        ]
        global_mean = np.vstack(all_drug_vecs).mean(axis=0).astype(np.float64)
        c4_basis = _fit_centered_null_basis(x_null_tr, global_mean, k=4)

        tr_prism = _as_dataframe(train_df[_as_series(train_df, "prism_lfc").notna()])
        x_p_tr = x_expr[_as_series(tr_prism, "local_idx").astype(int).to_numpy()]
        y_p_tr = _as_series(tr_prism, "prism_lfc").to_numpy(dtype=np.float64)

        return {
            "n_null_drugs": int(x_null_tr.shape[0]),
            "global_mean": global_mean,
            "c4_basis": c4_basis,
            "m4_models": {
                k: TargetNullSubspaceDecomposer(n_components=k, center_svd=False).fit(x_null_tr)
                for k in null_ks
            },
            "m5_prism": PrismViabilityDecomposer(ridge_alpha=None).fit(x_p_tr, y_p_tr),
            "m6_models": {
                k: JointMoADecomposer(null_k=k, ridge_alpha=None, center_svd=False).fit(
                    x_null_tr, x_p_tr, y_p_tr
                )
                for k in (1, 5)
            },
        }

    def _evaluate_drugs(
        test_df: pd.DataFrame, bundle: dict[str, Any], fold_id: int
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        g_mean: np.ndarray = bundle["global_mean"]
        c4_basis: np.ndarray = bundle["c4_basis"]
        m4_models: dict[int, TargetNullSubspaceDecomposer] = bundle["m4_models"]
        m5_prism: PrismViabilityDecomposer = bundle["m5_prism"]
        m6_models: dict[int, JointMoADecomposer] = bundle["m6_models"]

        for d_key, grp in test_df.groupby("drug", sort=True):
            d_str = str(d_key)
            tlist = drug_to_targets.get(d_str, [])
            if len(tlist) != 1:
                continue
            target = tlist[0]
            if target not in rep_target_to_idx:
                continue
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

            v_m0 = x_all[use_idxs].mean(axis=0)
            v_m1 = x_expr[use_idxs].mean(axis=0)
            v_gm = v_m1.astype(np.float64) - g_mean
            v_gm_c4 = v_gm - (v_gm @ c4_basis.T) @ c4_basis
            _, v_m5_orth, _, _ = m5_prism.decompose(v_m1[None, :])
            v_m5 = v_m5_orth[0]

            rec: dict[str, Any] = {
                "drug": d_str,
                "target": target,
                "fold_target_family": int(fold_id),
                "target_concordance": drug_to_concordance.get(d_str, "neither"),
                "used_target_expressing_lines": used_expressing,
                "is_crispri_active_rpe1": target in active_rpe1_targets,
                "n_lines_used": len(use_idxs),
            }

            cond_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {
                "M0_raw": (v_m0, rep_all_norm),
                "M1_expressed": (v_m1, rep_expr_norm),
                "GlobalMeanSub": (v_gm, rep_expr_norm),
                "GlobalMean_plus_NullC4": (v_gm_c4, rep_expr_norm),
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
        "GlobalMeanSub",
        "GlobalMean_plus_NullC4",
        *[f"M4_null_proj_k{k}" for k in null_ks],
        "M5_prism_viab_proj",
        "M6_joint_k1",
        "M6_joint_k5",
    ]

    # 4A. Strict 5-fold target_family OOF evaluation on untouched Replogle RPE1
    oof_rows: list[dict[str, Any]] = []
    folds = sorted(_as_series(row_df, "fold_target_family").astype(int).unique().tolist())
    for fold_id in folds:
        train_df = _as_dataframe(row_df[_as_series(row_df, "fold_target_family") != fold_id])
        test_df = _as_dataframe(row_df[_as_series(row_df, "fold_target_family") == fold_id])
        bundle = _fit_bundle(train_df)
        oof_rows.extend(_evaluate_drugs(test_df, bundle, fold_id=fold_id))

    oof_df = pd.DataFrame(oof_rows).sort_values(by=["drug"]).reset_index(drop=True)

    # 4B. Frozen full-Tahoe deployment evaluation (zero RPE1 data used in fit)
    frozen_bundle = _fit_bundle(row_df)
    frozen_rows = _evaluate_drugs(row_df, frozen_bundle, fold_id=-1)
    frozen_df = pd.DataFrame(frozen_rows).sort_values(by=["drug"]).reset_index(drop=True)

    n_boot = cfg.target_null_audit.bootstrap_resamples
    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "external_cohort": "Replogle et al. 2022 RPE1 (non-malignant diploid epithelial, \
        untouched)",
        "n_replogle_rpe1_targets": len(rep_targets),
        "n_crispri_active_rpe1_targets": len(active_rpe1_targets),
        "n_shared_genes_all": int(len(pie_idx_all)),
        "n_shared_genes_expressed": int(len(pie_idx_expr)),
        "n_tahoe_target_null_basis_drugs_full": int(frozen_bundle["n_null_drugs"]),
        "oof_target_family_5fold": _summarize_strata(
            oof_df, condition_names, n_boot=n_boot, seed=cfg.seed
        ),
        "frozen_full_tahoe_deployment": _summarize_strata(
            frozen_df, condition_names, n_boot=n_boot, seed=cfg.seed
        ),
    }

    oof_df.to_csv(out_dir / "replogle_rpe1_per_drug.csv", index=False)
    (out_dir / "replogle_rpe1_external_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
