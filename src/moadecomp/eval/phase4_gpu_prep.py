"""Phase 4B prep: Package compact, zero-leakage numpy bundle for Modal H100 GPU sweeps."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets
from moadecomp.eval.phase0_gate2 import parse_pert_key
from moadecomp.eval.phase3_shortcut_audit import smiles_to_morgan_fp
from moadecomp.eval.phase4_rigor_audit import _load_dose_drug_matrices


def build_phase4_gpu_bundle(
    cfg: ExperimentConfig,
    expr_min_ctrl_mean: float = 0.1,
) -> dict[str, Any]:
    """Export compact float32 bundle for the 6-H100 Modal sweep."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    interim_dir = cfg.paths.interim_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    interim_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load consensus & target-null matrices for all 3 doses
    b005 = _load_dose_drug_matrices(cfg, dose_uM=0.05, expr_min_ctrl_mean=expr_min_ctrl_mean)
    b050 = _load_dose_drug_matrices(cfg, dose_uM=0.5, expr_min_ctrl_mean=expr_min_ctrl_mean)
    b500 = _load_dose_drug_matrices(cfg, dose_uM=5.0, expr_min_ctrl_mean=expr_min_ctrl_mean)

    vd: pd.DataFrame = b500["drugs_df"]
    drugs_5 = _as_series(vd, "drug").astype(str).tolist()
    smiles_5 = _as_series(vd, "parent_smiles").astype(str).tolist()
    drug_to_idx = {d: i for i, d in enumerate(drugs_5)}

    # Align 0.05 and 0.5 uM drug rows to exact 5.0 uM drug order
    def _align_dose(b: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d_list = _as_series(b["drugs_df"], "drug").astype(str).tolist()
        pos_map = {d: i for i, d in enumerate(d_list)}
        n_d = len(drugs_5)
        n_g = int(b500["y_consensus"].shape[1])
        yc = np.zeros((n_d, n_g), dtype=np.float32)
        yn = np.zeros((n_d, n_g), dtype=np.float32)
        hn = np.zeros(n_d, dtype=bool)
        for i, d in enumerate(drugs_5):
            if d in pos_map:
                j = pos_map[d]
                yc[i] = b["y_consensus"][j].astype(np.float32)
                yn[i] = b["y_null_only"][j].astype(np.float32)
                hn[i] = bool(b["has_null"][j])
        return yc, yn, hn

    yc_005, yn_005, hn_005 = _align_dose(b005)
    yc_050, yn_050, hn_050 = _align_dose(b050)
    yc_500 = b500["y_consensus"].astype(np.float32)
    yn_500 = b500["y_null_only"].astype(np.float32)
    hn_500 = b500["has_null"].astype(bool)

    # 2. Build cell-line-level 5.0 uM dataset (matched to 47 DepMap expression lines)
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
    splits_cells = pd.read_parquet(proc_dir / "splits_cells.parquet")
    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    valid_models = set(expr_df.index.tolist())

    cell_full = cells_df.merge(
        _as_dataframe(splits_cells[["ctx_cvcl", "fold_cell_line", "fold_organ"]]),
        on="ctx_cvcl",
        how="inner",
    )
    cell_valid = _as_dataframe(cell_full[_as_series(cell_full, "in_depmap_expr")]).reset_index(
        drop=True
    )
    cvcl_list = _as_series(cell_valid, "ctx_cvcl").astype(str).tolist()
    depmap_list = _as_series(cell_valid, "depmap_id").astype(str).tolist()
    cvcl_to_cidx = {c: i for i, c in enumerate(cvcl_list)}

    # Top 2,000 most variable CCLE genes across the 47 lines (PCA fitted strictly inside
    # train fold!)
    ccle_mat = _as_dataframe(expr_df.loc[depmap_list]).to_numpy(dtype=np.float32)
    ccle_var = np.nanvar(ccle_mat, axis=0)
    top_var_idx = np.argsort(ccle_var)[-2000:]
    ccle_hvg = np.nan_to_num(ccle_mat[:, top_var_idx], nan=0.0).astype(np.float32)

    # Load all 5.0 uM (drug, cell_line) rows for valid drugs & valid 47 DepMap lines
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
    keep_rows: list[int] = []
    pair_drug_idx: list[int] = []
    pair_cell_idx: list[int] = []
    pair_is_null: list[bool] = []

    drug_to_targets = {
        str(d): parse_targets(t)
        for d, t in zip(
            drugs_5,
            _as_series(vd, "tahoe_targets").fillna("").astype(str).tolist(),
            strict=True,
        )
    }
    depmap_genes = set(expr_df.columns.tolist())
    null_max = cfg.phase0_kill_test.target_null_max_log2_tpm1

    for r_i, (d_raw, dose_val) in enumerate(parsed):
        if dose_val is None or abs(float(dose_val) - 5.0) > 1e-6:
            continue
        d_clean = d_raw.strip()
        cvcl = id_to_ctx[int(ctx_ids[r_i])]
        if d_clean not in drug_to_idx or cvcl not in cvcl_to_cidx:
            continue
        keep_rows.append(r_i)
        d_idx = drug_to_idx[d_clean]
        c_idx = cvcl_to_cidx[cvcl]
        pair_drug_idx.append(d_idx)
        pair_cell_idx.append(c_idx)

        mid = depmap_list[c_idx]
        tlist = drug_to_targets.get(d_clean, [])
        if tlist and mid in valid_models and all(t in depmap_genes for t in tlist):
            vals = [float(expr_df.at[mid, t]) for t in tlist]
            pair_is_null.append(max(vals) <= null_max)
        else:
            pair_is_null.append(False)

    # Save float16 for the 17k x 5793 cell-level matrix (~200 MB vs 400 MB) — exact enough for LFCs
    y_pair_500 = np.nan_to_num(
        np.asarray(lfc_mmap[keep_rows][:, expr_idx], dtype=np.float32), nan=0.0
    ).astype(np.float16)

    x_fp = smiles_to_morgan_fp(smiles_5, radius=2, n_bits=1024).astype(np.float32)

    bundle_path = interim_dir / "phase4b_gpu_bundle.npz"
    np.savez_compressed(
        bundle_path,
        x_fp=x_fp,
        yc_005=yc_005,
        yn_005=yn_005,
        hn_005=hn_005,
        yc_050=yc_050,
        yn_050=yn_050,
        hn_050=hn_050,
        yc_500=yc_500,
        yn_500=yn_500,
        hn_500=hn_500,
        fold_murcko=_as_series(vd, "fold_murcko_scaffold").astype(np.int32).to_numpy(),
        fold_tfam=_as_series(vd, "fold_target_family").astype(np.int32).to_numpy(),
        fold_plate=_as_series(vd, "fold_plate_batch").astype(np.int32).to_numpy(),
        fold_random=_as_series(vd, "fold_naive_random_audit_only").astype(np.int32).to_numpy(),
        ccle_hvg=ccle_hvg,
        fold_cell=_as_series(cell_valid, "fold_cell_line").astype(np.int32).to_numpy(),
        fold_organ=_as_series(cell_valid, "fold_organ").astype(np.int32).to_numpy(),
        pair_drug_idx=np.array(pair_drug_idx, dtype=np.int32),
        pair_cell_idx=np.array(pair_cell_idx, dtype=np.int32),
        pair_is_null=np.array(pair_is_null, dtype=bool),
        y_pair_500=y_pair_500,
    )

    meta_out = {
        "n_drugs": len(drugs_5),
        "n_cells": len(cvcl_list),
        "n_genes": int(len(expr_idx)),
        "n_cell_drug_pairs_5uM": len(keep_rows),
        "multi_seeds": cfg.multi_seeds,
        "drugs": drugs_5,
        "smiles": smiles_5,
        "bundle_bytes": bundle_path.stat().st_size,
    }
    meta_path = interim_dir / "phase4b_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out
