"""Phase 0B-PlateCheck: Within-plate centering and strict cross-plate verification."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from moadecomp.config import ExperimentConfig
from moadecomp.data.phase0_pie import _as_dataframe, _as_series
from moadecomp.eval.phase0_gate1 import load_depmap_expression, parse_targets
from moadecomp.eval.phase0_gate2 import (
    _build_well_plate_map,
    cosine_similarity_vec,
    parse_pert_key,
    summarize_subspace_svd,
)

SALT_STRIP_RE = re.compile(
    r"\s*(\([^)]*\)|\b(hydrochloride|mesylate|sulfate|maleate|acetate|sodium|"
    r"calcium|hydrate|hemihydrate|monohydrate|tosylate|isethionate|succinate|"
    r"dipropionate|propionate|phosphate|hemifumarate|olamine)\b).*$",
    flags=re.IGNORECASE,
)


def canonical_base_drug(name: str) -> str:
    """Strip common salt/hydrate suffixes to group duplicate salt forms of the same drug."""
    base = SALT_STRIP_RE.sub("", name).strip().lower()
    return base if base else name.strip().lower()


def run_plate_centered_check(
    cfg: ExperimentConfig,
    expr_min_ctrl_mean: float = 0.1,
    active_deg_thresh: int = 25,
) -> dict[str, Any]:
    """Center expressed-gene LFCs per (context, plate) and test strict cross-plate replication."""
    raw_dir = cfg.paths.raw_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pert_ids = np.load(pie_dir / "pert_ids.npy", allow_pickle=False)
    ctx_ids = np.load(pie_dir / "ctx_ids.npy", allow_pickle=False)
    ctrl_means = np.load(pie_dir / "ctrl_means.npy", allow_pickle=False)
    lfc_mmap = np.load(pie_dir / "lfc_true.npy", mmap_mode="r")
    fdr_mmap = np.load(pie_dir / "fdr.npy", mmap_mode="r")

    genes = [str(g) for g in meta["genes"]]
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    id_to_ctx = {int(v): str(k) for k, v in meta["context_to_id"].items()}

    median_ctrl = np.nanmedian(np.asarray(ctrl_means, dtype=np.float64), axis=0)
    expr_idx = np.where(np.isfinite(median_ctrl) & (median_ctrl >= expr_min_ctrl_mean))[0]
    expr_genes = [genes[int(i)] for i in expr_idx.tolist()]

    # Load plate mapping from Tahoe sample_metadata
    sample_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/sample_metadata.parquet")
    well_plate_map = _build_well_plate_map(sample_df)

    # Stream expressed submatrix + expressed DEG counts
    n_rows = int(lfc_mmap.shape[0])
    n_expr = int(len(expr_idx))
    lfc_expr = np.empty((n_rows, n_expr), dtype=np.float32)
    deg_expr = np.zeros(n_rows, dtype=np.int32)
    for start in range(0, n_rows, 2048):
        end = min(start + 2048, n_rows)
        lfc_sub = np.asarray(lfc_mmap[start:end], dtype=np.float32)[:, expr_idx]
        fdr_sub = np.asarray(fdr_mmap[start:end], dtype=np.float32)[:, expr_idx]
        lfc_expr[start:end] = lfc_sub
        sig = (
            np.isfinite(lfc_sub)
            & np.isfinite(fdr_sub)
            & (fdr_sub < 0.05)
            & (np.abs(lfc_sub) >= 0.5)
        )
        deg_expr[start:end] = sig.sum(axis=1)

    # Build row table with primary plate ID
    pert_keys = [id_to_pert[int(i)] for i in pert_ids]
    parsed = [parse_pert_key(pk) for pk in pert_keys]
    drugs = [p[0] for p in parsed]
    doses = [p[1] for p in parsed]

    primary_plates: list[str] = []
    n_plates_list: list[int] = []
    for d, dose in zip(drugs, doses, strict=True):
        if dose is None:
            primary_plates.append("UNKNOWN")
            n_plates_list.append(0)
            continue
        wp = well_plate_map.get((d, float(dose)))
        if not wp or not wp["plates"]:
            primary_plates.append("UNKNOWN")
            n_plates_list.append(0)
        elif len(wp["plates"]) == 1:
            primary_plates.append(str(wp["plates"][0]))
            n_plates_list.append(1)
        else:
            primary_plates.append("MULTI:" + "+".join(wp["plates"]))
            n_plates_list.append(len(wp["plates"]))

    # Center strictly within each (ctx_id, primary_plate) group!
    lfc_plate_centered = np.empty_like(lfc_expr)
    group_df = pd.DataFrame(
        {
            "row_idx": np.arange(n_rows, dtype=np.int32),
            "ctx_id": ctx_ids.astype(np.int32),
            "plate": primary_plates,
        }
    )
    for _, grp in group_df.groupby(["ctx_id", "plate"], sort=False):
        idxs = _as_series(grp, "row_idx").astype(int).to_numpy()
        sub = lfc_expr[idxs]
        if len(idxs) >= 5:
            mean_vec = np.nanmean(sub, axis=0, keepdims=True)
            lfc_plate_centered[idxs] = sub - mean_vec
        else:
            # Fallback to global context mean only for tiny MULTI-plate buckets
            ctx_mask = ctx_ids == int(_as_series(grp, "ctx_id").iloc[0])
            lfc_plate_centered[idxs] = sub - np.nanmean(lfc_expr[ctx_mask], axis=0, keepdims=True)

    # Map CVCL -> DepMap & target status
    cell_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/cell_line_metadata.parquet")
    cell_dedup = _as_dataframe(cell_df.drop_duplicates(subset=["Cell_ID_Cellosaur"]))
    cvcl_to_depmap = dict(
        zip(
            _as_series(cell_dedup, "Cell_ID_Cellosaur").astype(str).str.strip().tolist(),
            _as_series(cell_dedup, "Cell_ID_DepMap").astype(str).str.strip().tolist(),
            strict=True,
        )
    )
    expr_df, _ = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    valid_models = set(expr_df.index.tolist())
    depmap_genes = set(expr_df.columns.tolist())

    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    drug_dedup = _as_dataframe(drug_df.drop_duplicates(subset=["drug"]))
    drug_to_targets = {
        str(row["drug"]): parse_targets(row["targets"]) for _, row in drug_dedup.iterrows()
    }
    strata_df = pd.read_csv(out_dir / "phase0_sequenced_drug_strata.csv")
    drug_to_stratum = dict(
        zip(
            _as_series(strata_df, "drug").astype(str).tolist(),
            _as_series(strata_df, "stratum").astype(str).tolist(),
            strict=True,
        )
    )

    row_df = pd.DataFrame(
        {
            "row_idx": np.arange(n_rows, dtype=np.int32),
            "ctx_cvcl": [id_to_ctx[int(i)] for i in ctx_ids],
            "drug": drugs,
            "dose_uM": doses,
            "plate": primary_plates,
            "n_plates": n_plates_list,
            "n_degs_expr01": deg_expr,
            "stratum": [drug_to_stratum.get(d, "unannotated") for d in drugs],
        }
    )
    row_df["depmap_id"] = [
        cvcl_to_depmap.get(c, "") for c in _as_series(row_df, "ctx_cvcl").tolist()
    ]

    kcfg = cfg.phase0_kill_test
    statuses: list[str] = []
    for d, mid in zip(drugs, _as_series(row_df, "depmap_id").tolist(), strict=True):
        if mid not in valid_models:
            statuses.append("unmapped")
            continue
        tlist = drug_to_targets.get(d, [])
        if not tlist or not all(t in depmap_genes for t in tlist):
            statuses.append("unannotated")
            continue
        vals = [float(expr_df.at[mid, t]) for t in tlist]
        if max(vals) <= kcfg.target_null_max_log2_tpm1:
            statuses.append("null")
        elif min(vals) >= kcfg.target_high_min_log2_tpm1:
            statuses.append("high")
        else:
            statuses.append("mid")
    row_df["target_status"] = statuses

    # Evaluate plate-centered cross-dose replication across Strata A+B+C
    target_null_strata = [
        "A_contrastive_single",
        "B_globally_null_single",
        "C_multi_target_all_null",
    ]
    auditable = sorted(
        _as_series(
            _as_dataframe(row_df[_as_series(row_df, "stratum").isin(target_null_strata)]), "drug"
        )
        .unique()
        .tolist()
    )

    records: list[dict[str, Any]] = []
    drug_5um_vecs: dict[str, np.ndarray] = {}
    cross_plate_active_vecs: list[np.ndarray] = []

    for d in auditable:
        sub = _as_dataframe(
            row_df[
                (_as_series(row_df, "drug") == d) & (_as_series(row_df, "target_status") == "null")
            ]
        )
        doses_avail = sorted(
            [float(x) for x in _as_series(sub, "dose_uM").dropna().unique().tolist()]
        )
        if len(doses_avail) < 2:
            continue
        d_low, d_high = doses_avail[-2], doses_avail[-1]
        s_low = _as_dataframe(sub[_as_series(sub, "dose_uM") == d_low])
        s_high = _as_dataframe(sub[_as_series(sub, "dose_uM") == d_high])
        m_low = dict(
            zip(
                _as_series(s_low, "depmap_id").tolist(),
                _as_series(s_low, "row_idx").astype(int).tolist(),
                strict=True,
            )
        )
        m_high = dict(
            zip(
                _as_series(s_high, "depmap_id").tolist(),
                _as_series(s_high, "row_idx").astype(int).tolist(),
                strict=True,
            )
        )
        shared = sorted(set(m_low) & set(m_high))
        if len(shared) < 3:
            continue

        idx_l = [m_low[c] for c in shared]
        idx_h = [m_high[c] for c in shared]
        mean_l = np.nanmean(lfc_plate_centered[idx_l], axis=0)
        mean_h = np.nanmean(lfc_plate_centered[idx_h], axis=0)
        plate_centered_cos = cosine_similarity_vec(mean_l, mean_h)

        p_low = set(well_plate_map.get((d, d_low), {}).get("plates", []))
        p_high = set(well_plate_map.get((d, d_high), {}).get("plates", []))
        cross_plate = bool(p_low and p_high and p_low.isdisjoint(p_high))
        med_degs = float(_as_series(s_high, "n_degs_expr01").median())
        rms_pc = float(np.sqrt(np.nanmean(mean_h * mean_h)))

        drug_5um_vecs[d] = mean_h
        is_pers = (
            med_degs >= active_deg_thresh
            and np.isfinite(plate_centered_cos)
            and plate_centered_cos >= kcfg.min_cross_well_replicate_cosine
        )
        if is_pers and cross_plate:
            cross_plate_active_vecs.append(mean_h)

        records.append(
            {
                "drug": d,
                "base_drug": canonical_base_drug(d),
                "stratum": str(_as_series(sub, "stratum").iloc[0]),
                "targets": ";".join(drug_to_targets.get(d, [])),
                "plate_low": ";".join(sorted(p_low)),
                "plate_high": ";".join(sorted(p_high)),
                "cross_plate_doses": cross_plate,
                "n_shared_null_lines": len(shared),
                "median_degs_expr01": round(med_degs, 1),
                "rms_plate_centered": round(rms_pc, 5),
                "plate_centered_cross_dose_cos": (
                    round(plate_centered_cos, 4) if np.isfinite(plate_centered_cos) else np.nan
                ),
                "persistent_plate_centered": is_pers,
            }
        )

    rec_df = (
        pd.DataFrame(records)
        .sort_values(
            by=["cross_plate_doses", "plate_centered_cross_dose_cos", "rms_plate_centered"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    # Compare same-plate vs cross-plate cross-dose cosines
    same_p = _as_dataframe(rec_df[~_as_series(rec_df, "cross_plate_doses")])
    cross_p = _as_dataframe(rec_df[_as_series(rec_df, "cross_plate_doses")])

    # Salt-form concordance across duplicate base drugs at 5.0 uM (plate-centered!)
    salt_pairs: list[dict[str, Any]] = []
    for base, grp in rec_df.groupby("base_drug"):
        if len(grp) < 2:
            continue
        dlist = _as_series(grp, "drug").tolist()
        for i in range(len(dlist)):
            for j in range(i + 1, len(dlist)):
                d1, d2 = dlist[i], dlist[j]
                if d1 in drug_5um_vecs and d2 in drug_5um_vecs:
                    p1 = str(grp.loc[_as_series(grp, "drug") == d1, "plate_high"].iloc[0])
                    p2 = str(grp.loc[_as_series(grp, "drug") == d2, "plate_high"].iloc[0])
                    salt_pairs.append(
                        {
                            "base_drug": str(base),
                            "drug_1": d1,
                            "drug_2": d2,
                            "plate_1": p1,
                            "plate_2": p2,
                            "different_plates": p1 != p2,
                            "plate_centered_5uM_cos": round(
                                cosine_similarity_vec(drug_5um_vecs[d1], drug_5um_vecs[d2]), 4
                            ),
                        }
                    )

    # Random unrelated cross-plate drug cosine after plate centering
    rng = np.random.default_rng(cfg.seed)
    cross_drugs = _as_series(cross_p, "drug").tolist()
    rand_pc: list[float] = []
    if len(cross_drugs) >= 6:
        for _ in range(500):
            i, j = rng.choice(len(cross_drugs), size=2, replace=False)
            d1, d2 = cross_drugs[int(i)], cross_drugs[int(j)]
            if drug_to_targets.get(d1) == drug_to_targets.get(d2):
                continue
            c = cosine_similarity_vec(drug_5um_vecs[d1], drug_5um_vecs[d2])
            if np.isfinite(c):
                rand_pc.append(c)

    svd_cross_plate = (
        summarize_subspace_svd(np.vstack(cross_plate_active_vecs), expr_genes)
        if len(cross_plate_active_vecs) >= 5
        else {"n_profiles": len(cross_plate_active_vecs), "skipped": True}
    )

    summary: dict[str, Any] = {
        "n_unique_plates_in_sample_meta": int(_as_series(sample_df, "plate").nunique()),
        "same_plate_dose_pairs": {
            "n_drugs": int(len(same_p)),
            "n_persistent": int(_as_series(same_p, "persistent_plate_centered").sum()),
            "median_plate_centered_cos": (
                round(float(_as_series(same_p, "plate_centered_cross_dose_cos").median()), 4)
                if not same_p.empty
                else None
            ),
        },
        "strict_cross_plate_dose_pairs": {
            "n_drugs": int(len(cross_p)),
            "n_persistent": int(_as_series(cross_p, "persistent_plate_centered").sum()),
            "persistent_fraction": (
                round(float(_as_series(cross_p, "persistent_plate_centered").mean()), 4)
                if not cross_p.empty
                else 0.0
            ),
            "median_plate_centered_cos": (
                round(float(_as_series(cross_p, "plate_centered_cross_dose_cos").median()), 4)
                if not cross_p.empty
                else None
            ),
            "random_unrelated_plate_centered_cos_median": (
                round(float(np.median(rand_pc)), 4) if rand_pc else None
            ),
            "random_unrelated_plate_centered_cos_p90": (
                round(float(np.quantile(rand_pc, 0.90)), 4) if rand_pc else None
            ),
        },
        "salt_form_concordance": salt_pairs,
        "strict_cross_plate_svd": svd_cross_plate,
        "top_15_strict_cross_plate_drugs": cross_p.head(15).to_dict(orient="records"),
    }

    rec_df.to_csv(out_dir / "phase0_plate_centered_audit.csv", index=False)
    (out_dir / "phase0_plate_check_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
