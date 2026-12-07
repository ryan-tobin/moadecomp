"""Frozen external cross-lineage validation on Replogle RPE1 Perturb-seq."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json
from moadecomp.eval.replogle_k562_ablation import (
    _load_replogle_collapsed,
    _rank_single_target,
    _row_l2_normalize,
    summarize_replogle_strata,
)
from moadecomp.eval.shortcut_audit import _proj_out, _svd_basis, _umi_slope_vec, _unit_vec
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import parse_pert_key
from moadecomp.features.subspaces import (
    JointMoADecomposer,
    PrismViabilityDecomposer,
    TargetNullSubspaceDecomposer,
)


def run_replogle_rpe1_external(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_ks: tuple[int, ...] = (1, 3, 5, 10, 20),
) -> dict[str, Any]:
    """Evaluate frozen Tahoe-trained moadecomp & matched baselines on untouched Replogle RPE1."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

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
    drug_to_umi: dict[str, float] = {
        str(d_k): float(_as_series(grp, "mean_tscp_count").mean())
        for d_k, grp in smp_dose.groupby("drug", sort=False)
    }
    med_umi = float(np.median(list(drug_to_umi.values()))) if drug_to_umi else 1.0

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
        null_vecs = [
            x_expr[_as_series(grp, "local_idx").astype(int).to_numpy()].mean(axis=0)
            for _d, grp in tr_null.groupby("drug", sort=False)
            if len(grp) >= 5
        ]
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
            "n_null_drugs": int(x_null_tr.shape[0]),
            "mu_tr": mu_tr,
            "b_gm1": _unit_vec(mu_tr),
            "b_umi1": _umi_slope_vec(x_all_tr, np.asarray(all_drug_umis, dtype=np.float64)),
            "b_all_by_k": {k: _svd_basis(x_all_tr, k) for k in null_ks},
            "b_de_by_k": {k: _svd_basis(x_de_tr, k) for k in null_ks},
            "b_null_c4": _svd_basis(x_null_tr.astype(np.float64) - mu_tr[None, :], 4),
            "b_all_c4": _svd_basis(x_all_tr - mu_tr[None, :], 4),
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
        b_all_by_k: dict[int, np.ndarray] = bundle["b_all_by_k"]
        b_de_by_k: dict[int, np.ndarray] = bundle["b_de_by_k"]
        b_null_c4: np.ndarray = bundle["b_null_c4"]
        b_all_c4: np.ndarray = bundle["b_all_c4"]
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

            v_m0 = x_all[use_idxs].mean(axis=0)
            v_m1 = x_expr[use_idxs].mean(axis=0).astype(np.float64)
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
                "is_crispri_active_rpe1": target in active_rpe1_targets,
                "n_lines_used": len(use_idxs),
            }

            cond_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {
                "M0_raw": (v_m0, rep_all_norm),
                "M1_expressed": (v_m1, rep_expr_norm),
                "GlobalMeanSub": (v_gm_sub, rep_expr_norm),
                "GlobalMeanProj_k1": (_proj_out(v_m1[None, :], b_gm1)[0], rep_expr_norm),
                "UMI_Slope_Proj_k1": (_proj_out(v_m1[None, :], b_umi1)[0], rep_expr_norm),
                "GMSub_plus_NullC4": (_proj_out(v_gm_sub[None, :], b_null_c4)[0], rep_expr_norm),
                "GMSub_plus_AllC4": (_proj_out(v_gm_sub[None, :], b_all_c4)[0], rep_expr_norm),
                "M5_prism_viab_proj": (v_m5, rep_expr_norm),
            }
            for k in null_ks:
                cond_vecs[f"AllDrugs_SVD_k{k}"] = (
                    _proj_out(v_m1[None, :], b_all_by_k[k])[0],
                    rep_expr_norm,
                )
                cond_vecs[f"TargetExprDE_k{k}"] = (
                    _proj_out(v_m1[None, :], b_de_by_k[k])[0],
                    rep_expr_norm,
                )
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
        "GlobalMeanProj_k1",
        "UMI_Slope_Proj_k1",
        *[f"M4_null_proj_k{k}" for k in null_ks],
        *[f"AllDrugs_SVD_k{k}" for k in null_ks],
        *[f"TargetExprDE_k{k}" for k in null_ks],
        "GMSub_plus_NullC4",
        "GMSub_plus_AllC4",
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
    oof_strata, oof_dedup = summarize_replogle_strata(
        oof_df,
        condition_names,
        active_col="is_crispri_active_rpe1",
        n_boot=n_boot,
        seed=cfg.seed,
    )
    frozen_strata, _ = summarize_replogle_strata(
        frozen_df,
        condition_names,
        active_col="is_crispri_active_rpe1",
        n_boot=n_boot,
        seed=cfg.seed,
    )

    def _extract_rank_block(strata: dict[str, Any], stratum_key: str) -> dict[str, Any]:
        conds = strata.get(stratum_key, {}).get("conditions", {})
        block: dict[str, Any] = {}
        for family, prefix in (
            ("TargetNull", "M4_null_proj_k"),
            ("AllDrugs_SVD", "AllDrugs_SVD_k"),
            ("TargetExprDE", "TargetExprDE_k"),
        ):
            block[family] = {
                f"k{k}": {
                    "mean_pct_rank": conds[f"{prefix}{k}"]["mean_pct_rank"],
                    "mean_pct_ci95": conds[f"{prefix}{k}"]["mean_pct_ci95"],
                    "top5pct_recall": conds[f"{prefix}{k}"]["top5pct_recall"],
                    "mrr": conds[f"{prefix}{k}"]["mrr"],
                }
                for k in null_ks
                if f"{prefix}{k}" in conds
            }
        return block

    rank_sensitivity_rpe1: dict[str, Any] = {
        "ks": list(null_ks),
        "oof_active_dedup_parents": _extract_rank_block(oof_strata, "active_dedup_parents"),
        "oof_all_dedup_parents": _extract_rank_block(oof_strata, "all_dedup_parents"),
        "frozen_active_dedup_parents": _extract_rank_block(frozen_strata, "active_dedup_parents"),
    }

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "external_cohort": (
            "Replogle et al. 2022 RPE1 (non-malignant diploid epithelial, untouched)"
        ),
        "deduplication": "unique (parent_stereo_id, target) with target-cluster bootstrap + BH-FDR",
        "n_replogle_rpe1_targets": len(rep_targets),
        "n_crispri_active_rpe1_targets": len(active_rpe1_targets),
        "n_shared_genes_all": int(len(pie_idx_all)),
        "n_shared_genes_expressed": int(len(pie_idx_expr)),
        "n_tahoe_target_null_basis_drugs_full": int(frozen_bundle["n_null_drugs"]),
        "rank_sensitivity_rpe1": rank_sensitivity_rpe1,
        "oof_target_family_5fold": oof_strata,
        "frozen_full_tahoe_deployment": frozen_strata,
    }

    oof_df.to_csv(out_dir / "replogle_rpe1_per_drug.csv", index=False)
    oof_dedup.to_csv(out_dir / "replogle_rpe1_dedup_parents.csv", index=False)
    (out_dir / "replogle_rpe1_external_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
