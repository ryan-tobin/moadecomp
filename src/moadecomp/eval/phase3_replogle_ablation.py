"""Phase 3B: Strict 5-fold target-family cross-modality ablation on Replogle K562."""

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
from moadecomp.eval.phase0_gate2 import parse_pert_key
from moadecomp.eval.phase0_gate3 import paired_bootstrap_diff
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


def _summarize_condition(
    df_sub: pd.DataFrame,
    pct_col: str,
    rank_col: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    pcts = _as_series(df_sub, pct_col).to_numpy(dtype=np.float64)
    ranks = _as_series(df_sub, rank_col).to_numpy(dtype=np.float64)
    n = int(len(pcts))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_mean = pcts[idx].mean(axis=1)
    b_top5 = (pcts[idx] >= 0.95).mean(axis=1)
    m_lo, m_hi = np.quantile(b_mean, [0.025, 0.975])
    t5_lo, t5_hi = np.quantile(b_top5, [0.025, 0.975])
    return {
        "n_drugs": n,
        "mean_pct_rank": round(float(np.mean(pcts)), 4),
        "mean_pct_ci95": [round(float(m_lo), 4), round(float(m_hi), 4)],
        "median_pct_rank": round(float(np.median(pcts)), 4),
        "top1pct_recall": round(float(np.mean(pcts >= 0.99)), 4),
        "top5pct_recall": round(float(np.mean(pcts >= 0.95)), 4),
        "top5pct_ci95": [round(float(t5_lo), 4), round(float(t5_hi), 4)],
        "top10pct_recall": round(float(np.mean(pcts >= 0.90)), 4),
        "mrr": round(float(np.mean(1.0 / np.maximum(ranks, 1.0))), 5),
    }


def run_phase3b_replogle_ablation(
    cfg: ExperimentConfig,
    dose_uM: float = 5.0,
    expr_min_ctrl_mean: float = 0.1,
    null_ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Run strict 5-fold target_family component ablation on Replogle K562."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Replogle K562 bulk & canonical target activity metadata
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

    # 2. Load PIE shared-gene matrices at dose_uM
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

    # 3. Join canonical tables (cells, drugs, splits, samples/plates, PRISM)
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

    # Map (drug, dose_uM) -> primary plate string
    smp_dose = _as_dataframe(
        samples_df[
            (~_as_series(samples_df, "is_dmso_control"))
            & ((_as_series(samples_df, "dose_uM") - dose_uM).abs() < 1e-6)
        ]
    )
    drug_to_plate: dict[str, str] = {}
    for d_key, grp in smp_dose.groupby("drug", sort=False):
        plates = sorted(_as_series(grp, "plate").astype(str).unique().tolist())
        drug_to_plate[str(d_key)] = plates[0] if len(plates) == 1 else "MULTI:" + "+".join(plates)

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

    # Compute all-drug within-(ctx, plate) centered matrix for M2 failure-mode reference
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

    null_max = cfg.phase0_kill_test.target_null_max_log2_tpm1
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

    # 4. Strict 5-fold target_family out-of-fold ablation
    eval_rows: list[dict[str, Any]] = []
    folds = sorted(_as_series(row_df, "fold_target_family").astype(int).unique().tolist())

    for fold_id in folds:
        train_df = _as_dataframe(row_df[_as_series(row_df, "fold_target_family") != fold_id])
        test_df = _as_dataframe(row_df[_as_series(row_df, "fold_target_family") == fold_id])

        # Build training target-null drug consensus profiles strictly inside training fold
        tr_null = _as_dataframe(train_df[_as_series(train_df, "is_target_null_line")])
        null_vecs: list[np.ndarray] = []
        null_plates: list[str] = []
        for _d, grp in tr_null.groupby("drug", sort=False):
            if len(grp) >= 5:
                idxs = _as_series(grp, "local_idx").astype(int).to_numpy()
                null_vecs.append(x_expr[idxs].mean(axis=0))
                null_plates.append(str(_as_series(grp, "plate").iloc[0]))
        x_null_tr = np.vstack(null_vecs)

        # Training PRISM pairs strictly inside training fold
        tr_prism = _as_dataframe(train_df[_as_series(train_df, "prism_lfc").notna()])
        x_p_tr = x_expr[_as_series(tr_prism, "local_idx").astype(int).to_numpy()]
        y_p_tr = _as_series(tr_prism, "prism_lfc").to_numpy(dtype=np.float64)

        # Fit all fold-isolated decomposers on training fold ONLY
        m3_null_pc = TargetNullSubspaceDecomposer(
            n_components=0, use_null_plate_offsets=True, min_null_per_plate=3
        ).fit(x_null_tr, plates_train=null_plates)

        m4_models = {
            k: TargetNullSubspaceDecomposer(n_components=k, center_svd=False).fit(x_null_tr)
            for k in null_ks
        }
        m5_prism = PrismViabilityDecomposer(ridge_alpha=None).fit(x_p_tr, y_p_tr)
        m6_models = {
            k: JointMoADecomposer(null_k=k, ridge_alpha=None, center_svd=False).fit(
                x_null_tr, x_p_tr, y_p_tr
            )
            for k in (1, 5)
        }

        # Evaluate every held-out single-target drug in this fold whose target is in Replogle K562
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
            plate_str = str(_as_series(grp, "plate").iloc[0])

            v_m0 = x_all[use_idxs].mean(axis=0)
            v_m1 = x_expr[use_idxs].mean(axis=0)
            v_m2 = x_all_pc[use_idxs].mean(axis=0)
            v_m3 = m3_null_pc.transform(v_m1[None, :], plates=[plate_str])[0]
            _, v_m5_orth, _, _ = m5_prism.decompose(v_m1[None, :])
            v_m5 = v_m5_orth[0]

            rec: dict[str, Any] = {
                "drug": d_str,
                "target": target,
                "fold_target_family": int(fold_id),
                "used_target_expressing_lines": used_expressing,
                "is_crispri_active_k562": target in active_k562_targets,
                "n_lines_used": len(use_idxs),
            }

            cond_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {
                "M0_raw": (v_m0, rep_all_norm),
                "M1_expressed": (v_m1, rep_expr_norm),
                "M2_all_plate_centered": (v_m2, rep_expr_norm),
                "M3_null_plate_centered": (v_m3, rep_expr_norm),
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

            eval_rows.append(rec)

    eval_df = pd.DataFrame(eval_rows).sort_values(by=["drug"]).reset_index(drop=True)
    condition_names = [
        "M0_raw",
        "M1_expressed",
        "M2_all_plate_centered",
        "M3_null_plate_centered",
        *[f"M4_null_proj_k{k}" for k in null_ks],
        "M5_prism_viab_proj",
        "M6_joint_k1",
        "M6_joint_k5",
    ]

    subsets = {
        "all_matched_single_target": eval_df,
        "target_expressing_only": _as_dataframe(
            eval_df[_as_series(eval_df, "used_target_expressing_lines")]
        ),
        "crispri_active_targets": _as_dataframe(
            eval_df[
                _as_series(eval_df, "used_target_expressing_lines")
                & _as_series(eval_df, "is_crispri_active_k562")
            ]
        ),
    }

    n_boot = cfg.phase0_kill_test.bootstrap_resamples
    strata_results: dict[str, Any] = {}
    for sname, df_sub in subsets.items():
        if df_sub.empty:
            continue
        cond_table: dict[str, Any] = {}
        for cname in condition_names:
            cond_table[cname] = _summarize_condition(
                df_sub, f"{cname}_pct", f"{cname}_rank", n_boot=n_boot, seed=cfg.seed
            )

        m0_pct = _as_series(df_sub, "M0_raw_pct").to_numpy(dtype=np.float64)
        m1_pct = _as_series(df_sub, "M1_expressed_pct").to_numpy(dtype=np.float64)
        m0_t5 = (m0_pct >= 0.95).astype(np.float64)

        boots: dict[str, Any] = {}
        for cname in (
            "M3_null_plate_centered",
            "M4_null_proj_k1",
            "M4_null_proj_k5",
            "M5_prism_viab_proj",
            "M6_joint_k1",
            "M6_joint_k5",
        ):
            cp = _as_series(df_sub, f"{cname}_pct").to_numpy(dtype=np.float64)
            ct5 = (cp >= 0.95).astype(np.float64)
            boots[f"{cname}_minus_M0_pct"] = paired_bootstrap_diff(
                cp, m0_pct, n_resamples=n_boot, seed=cfg.seed
            )
            boots[f"{cname}_minus_M1_pct"] = paired_bootstrap_diff(
                cp, m1_pct, n_resamples=n_boot, seed=cfg.seed
            )
            boots[f"{cname}_minus_M0_top5"] = paired_bootstrap_diff(
                ct5, m0_t5, n_resamples=n_boot, seed=cfg.seed
            )
        strata_results[sname] = {"conditions": cond_table, "paired_bootstrap": boots}

    summary: dict[str, Any] = {
        "dose_uM": dose_uM,
        "split_axis": "fold_target_family (5-fold, zero shared target or salt)",
        "n_replogle_k562_targets": len(rep_targets),
        "n_crispri_active_k562_targets": len(active_k562_targets),
        "n_shared_genes_all": int(len(pie_idx_all)),
        "n_shared_genes_expressed": int(len(pie_idx_expr)),
        "strata": strata_results,
    }

    eval_df.to_csv(out_dir / "phase3b_replogle_k562_per_drug.csv", index=False)
    (out_dir / "phase3b_replogle_k562_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
