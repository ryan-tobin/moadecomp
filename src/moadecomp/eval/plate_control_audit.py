"""Within-plate centering and strict cross-plate verification audit."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets
from moadecomp.eval.target_null_audit import (
    _build_well_plate_map,
    cosine_similarity_vec,
    parse_pert_key,
    summarize_subspace_svd,
)

PLATE_NUM_RE = re.compile(r"plate(\d+)", flags=re.IGNORECASE)
SAMPLE_NUM_RE = re.compile(r"smp_(\d+)", flags=re.IGNORECASE)
SAMPLE_CONC_RE = re.compile(r"\(['\"](.+?)['\"],\s*([0-9.]+),\s*['\"]uM['\"]\)")

SALT_STRIP_RE = re.compile(
    r"\s*(\([^)]*\)|\b(hydrochloride|mesylate|sulfate|maleate|acetate|sodium|"
    r"calcium|hydrate|hemihydrate|monohydrate|tosylate|isethionate|succinate|"
    r"dipropionate|propionate|phosphate|hemifumarate|olamine)\b).*$",
    flags=re.IGNORECASE,
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/inf floats with None and convert numpy scalars to builtins."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    return obj


def _dist_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n_pairs": 0, "median": None, "mean": None, "iqr": None}
    arr = np.asarray(vals, dtype=np.float64)
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    return {
        "n_pairs": int(len(arr)),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "iqr": round(float(q75 - q25), 4),
    }


def canonical_base_drug(name: str) -> str:
    """Strip common salt/hydrate suffixes to group duplicate salt forms of the same drug."""
    base = SALT_STRIP_RE.sub("", name).strip().lower()
    return base if base else name.strip().lower()


def run_plate_control_audit(
    cfg: ExperimentConfig,
    expr_min_ctrl_mean: float = 0.1,
    active_deg_thresh: int = 25,
) -> dict[str, Any]:
    """Center expressed-gene LFCs per (context, plate) and test strict cross-plate replication."""
    raw_dir = cfg.paths.raw_dir
    pie_dir = raw_dir / "pie_tahoe100m/preprocessed"
    out_dir = cfg.paths.results_dir / "discovery"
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
    strata_df = pd.read_csv(out_dir / "sequenced_drug_strata.csv")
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

    kcfg = cfg.target_null_audit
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

    # Cross-triplet salt-replicate summary (different_plates == True)
    diff_plate_salt_cos = [
        float(sp["plate_centered_5uM_cos"])
        for sp in salt_pairs
        if bool(sp["different_plates"]) and np.isfinite(float(sp["plate_centered_5uM_cos"]))
    ]
    salt_cross_triplet_summary = _dist_summary(diff_plate_salt_cos)

    # 1. Well-position-matched cross-triplet plate control across paired dose-triplet plates
    # (plate2<->3, 5<->6, 8<->9, 11<->12)
    smp_rows: list[dict[str, Any]] = []
    for _, srow in sample_df.iterrows():
        plate_str = str(srow["plate"]).strip()
        smp_str = str(srow["sample"]).strip()
        raw_dc = str(srow["drugname_drugconc"])
        m_c = SAMPLE_CONC_RE.search(raw_dc)
        d_parsed = m_c.group(1).strip() if m_c else str(srow["drug"]).strip()
        dose_v = float(m_c.group(2)) if m_c else float("nan")
        m_p = PLATE_NUM_RE.search(plate_str)
        m_s = SAMPLE_NUM_RE.search(smp_str)
        smp_rows.append(
            {
                "plate": plate_str,
                "plate_num": int(m_p.group(1)) if m_p else -1,
                "sample_num": int(m_s.group(1)) if m_s else -1,
                "drug": d_parsed,
                "dose_uM": dose_v,
                "is_dmso": "dmso" in d_parsed.lower(),
            }
        )
    smp_ordered = (
        pd.DataFrame(smp_rows).sort_values(by=["plate_num", "sample_num"]).reset_index(drop=True)
    )
    smp_ordered["well_order_in_plate"] = smp_ordered.groupby("plate").cumcount().astype(int)
    smp_non_dmso = _as_dataframe(smp_ordered[~_as_series(smp_ordered, "is_dmso")])

    # Map (plate, drug, round(dose, 4)) -> plate-centered consensus vector & per-cell row map
    row_df["dose_round"] = np.round(_as_series(row_df, "dose_uM").to_numpy(dtype=float), 4)
    pdd_to_vec: dict[tuple[str, str, float], np.ndarray] = {}
    pdd_to_ctx: dict[tuple[str, str, float], dict[str, int]] = {}
    for gkey, grp in row_df.groupby(["plate", "drug", "dose_round"], sort=False):
        if not isinstance(gkey, tuple) or len(gkey) != 3:
            continue
        p_k, d_k, dose_k = gkey
        idxs = _as_series(grp, "row_idx").astype(int).to_numpy()
        if len(idxs) >= 5:
            key_t = (str(p_k), str(d_k), float(dose_k))
            pdd_to_vec[key_t] = np.nanmean(lfc_plate_centered[idxs], axis=0)
            pdd_to_ctx[key_t] = dict(
                zip(
                    _as_series(grp, "ctx_cvcl").astype(str).tolist(),
                    idxs.tolist(),
                    strict=True,
                )
            )

    low_plates = [2, 5, 8, 11]
    high_plates = [3, 6, 9, 12]
    well_entry: dict[tuple[int, int], tuple[str, str, np.ndarray, dict[str, int]]] = {}
    for _, wrow in smp_non_dmso.iterrows():
        pnum = int(wrow["plate_num"])
        if pnum not in low_plates and pnum not in high_plates:
            continue
        wpos = int(wrow["well_order_in_plate"])
        dname = str(wrow["drug"])
        d_rnd = round(float(wrow["dose_uM"]), 4)
        key_t = (f"plate{pnum}", dname, d_rnd)
        vec = pdd_to_vec.get(key_t)
        ctx_m = pdd_to_ctx.get(key_t)
        if vec is not None and ctx_m is not None:
            well_entry[(pnum, wpos)] = (dname, canonical_base_drug(dname), vec, ctx_m)

    def _matched_n10_cos(m1: dict[str, int], m2: dict[str, int], n_match: int = 10) -> float:
        shared_c = sorted(set(m1) & set(m2))
        if len(shared_c) < n_match:
            return float("nan")
        pick_c = rng.choice(len(shared_c), size=n_match, replace=False)
        i1 = [m1[shared_c[int(ci)]] for ci in pick_c.tolist()]
        i2 = [m2[shared_c[int(ci)]] for ci in pick_c.tolist()]
        return cosine_similarity_vec(
            np.nanmean(lfc_plate_centered[i1], axis=0),
            np.nanmean(lfc_plate_centered[i2], axis=0),
        )

    within_same_drug_same_well: list[float] = []
    within_same_drug_same_well_n10: list[float] = []
    cross_diff_drug_same_well: list[float] = []
    cross_diff_drug_same_well_n10: list[float] = []
    cross_diff_drug_mismatched_pool: list[tuple[tuple[int, int], tuple[int, int]]] = []

    low_keys_by_plate: dict[int, list[int]] = {p: [] for p in low_plates}
    high_keys_by_plate: dict[int, list[int]] = {p: [] for p in high_plates}
    for pnum, wpos in sorted(well_entry):
        if pnum in low_keys_by_plate:
            low_keys_by_plate[pnum].append(wpos)
        elif pnum in high_keys_by_plate:
            high_keys_by_plate[pnum].append(wpos)

    for p_lo in low_plates:
        for p_hi in high_plates:
            same_triplet = p_hi == p_lo + 1
            shared_w = sorted(set(low_keys_by_plate[p_lo]) & set(high_keys_by_plate[p_hi]))
            for w in shared_w:
                d1, b1, v1, m1 = well_entry[(p_lo, w)]
                d2, b2, v2, m2 = well_entry[(p_hi, w)]
                c = cosine_similarity_vec(v1, v2)
                c10 = _matched_n10_cos(m1, m2, n_match=10)
                if same_triplet and d1 == d2:
                    if np.isfinite(c):
                        within_same_drug_same_well.append(c)
                    if np.isfinite(c10):
                        within_same_drug_same_well_n10.append(c10)
                elif (not same_triplet) and d1 != d2 and b1 != b2:
                    if np.isfinite(c):
                        cross_diff_drug_same_well.append(c)
                    if np.isfinite(c10):
                        cross_diff_drug_same_well_n10.append(c10)
            if not same_triplet:
                for w1 in low_keys_by_plate[p_lo]:
                    for w2 in high_keys_by_plate[p_hi]:
                        if w1 != w2:
                            cross_diff_drug_mismatched_pool.append(((p_lo, w1), (p_hi, w2)))

    cross_diff_drug_mismatch_well: list[float] = []
    cross_diff_drug_mismatch_well_n10: list[float] = []
    if cross_diff_drug_mismatched_pool:
        n_pick = min(2000, len(cross_diff_drug_mismatched_pool))
        pick_idx = rng.choice(len(cross_diff_drug_mismatched_pool), size=n_pick, replace=False)
        for pi in pick_idx.tolist():
            k1, k2 = cross_diff_drug_mismatched_pool[int(pi)]
            d1, b1, v1, m1 = well_entry[k1]
            d2, b2, v2, m2 = well_entry[k2]
            if d1 != d2 and b1 != b2:
                c = cosine_similarity_vec(v1, v2)
                if np.isfinite(c):
                    cross_diff_drug_mismatch_well.append(c)
                c10 = _matched_n10_cos(m1, m2, n_match=10)
                if np.isfinite(c10):
                    cross_diff_drug_mismatch_well_n10.append(c10)

    def _mwu_two_sided(a: list[float], b: list[float]) -> float | None:
        if len(a) < 5 or len(b) < 5:
            return None
        res = mannwhitneyu(a, b, alternative="two-sided")
        return round(float(np.asarray(res.pvalue, dtype=np.float64).reshape(-1)[0]), 6)

    well_ctrl_full: dict[str, Any] = {
        "within_triplet_same_drug_same_well": _dist_summary(within_same_drug_same_well),
        "cross_triplet_diff_drug_same_well": _dist_summary(cross_diff_drug_same_well),
        "cross_triplet_diff_drug_mismatched_well": _dist_summary(cross_diff_drug_mismatch_well),
        "same_well_vs_mismatched_well_mwu_p": _mwu_two_sided(
            cross_diff_drug_same_well, cross_diff_drug_mismatch_well
        ),
    }
    well_ctrl_n10: dict[str, Any] = {
        "n_lines_matched": 10,
        "within_triplet_same_drug_same_well": _dist_summary(within_same_drug_same_well_n10),
        "cross_triplet_diff_drug_same_well": _dist_summary(cross_diff_drug_same_well_n10),
        "cross_triplet_diff_drug_mismatched_well": _dist_summary(
            cross_diff_drug_mismatch_well_n10
        ),
        "same_well_vs_mismatched_well_mwu_p": _mwu_two_sided(
            cross_diff_drug_same_well_n10, cross_diff_drug_mismatch_well_n10
        ),
    }
    rt_well_barcode_control: dict[str, Any] = {
        "full_50_lines": well_ctrl_full,
        "matched_n10_lines": well_ctrl_n10,
    }

    # 2. Strict-zero (log2(TPM+1) <= 0.05) + union (tahoe u prism) non-discordant survivor count
    drugs_canon_path = cfg.paths.processed_dir / "drugs_canonical.parquet"
    strict_zero_survivors: list[dict[str, Any]] = []
    cp_pers = _as_dataframe(cross_p[_as_series(cross_p, "persistent_plate_centered")])
    if drugs_canon_path.exists():
        drugs_canon = pd.read_parquet(drugs_canon_path)
        disc_set = set(
            _as_series(
                _as_dataframe(
                    drugs_canon[_as_series(drugs_canon, "target_concordance") == "discordant"]
                ),
                "drug",
            )
            .astype(str)
            .tolist()
        )
        prism_t_map = {
            str(d): parse_targets(t)
            for d, t in zip(
                _as_series(drugs_canon, "drug").astype(str).tolist(),
                _as_series(drugs_canon, "prism_targets").fillna("").astype(str).tolist(),
                strict=True,
            )
        }
        tahoe_t_map = {
            str(d): parse_targets(t)
            for d, t in zip(
                _as_series(drugs_canon, "drug").astype(str).tolist(),
                _as_series(drugs_canon, "tahoe_targets").fillna("").astype(str).tolist(),
                strict=True,
            )
        }
        rows_5 = _as_dataframe(
            row_df[(_as_series(row_df, "dose_uM") - 5.0).abs() < 1e-6]
        )
        grp_5 = {str(k): g for k, g in rows_5.groupby("drug", sort=False)}
        for d_str in _as_series(cp_pers, "drug").astype(str).tolist():
            if d_str in disc_set:
                continue
            union_t = sorted(set(tahoe_t_map.get(d_str, [])) | set(prism_t_map.get(d_str, [])))
            if not union_t or not all(t in depmap_genes for t in union_t):
                continue
            g5 = grp_5.get(d_str)
            if g5 is None:
                continue
            n_strict_zero = sum(
                1
                for mid in _as_series(g5, "depmap_id").fillna("").astype(str).tolist()
                if mid in valid_models and max(float(expr_df.at[mid, t]) for t in union_t) <= 0.05
            )
            if n_strict_zero >= 5:
                strict_zero_survivors.append(
                    {
                        "drug": d_str,
                        "union_targets": ";".join(union_t),
                        "n_strict_zero_lines": n_strict_zero,
                    }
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
        "well_position_cross_triplet_control": well_ctrl_full,
        "unpaired_cross_triplet_rt_well_barcode_control": rt_well_barcode_control,
        "cross_triplet_salt_replicate_summary": salt_cross_triplet_summary,
        "strict_zero_union_target_survivors": {
            "n_orig_cross_plate_persistent": int(len(cp_pers)),
            "n_surviving_strict_zero_union_nondiscordant": len(strict_zero_survivors),
            "survivors": strict_zero_survivors,
        },
        "salt_form_concordance": salt_pairs,
        "strict_cross_plate_svd": svd_cross_plate,
        "top_15_strict_cross_plate_drugs": cross_p.head(15).to_dict(orient="records"),
    }

    rec_df.to_csv(out_dir / "plate_control_audit.csv", index=False)
    (out_dir / "plate_control_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
