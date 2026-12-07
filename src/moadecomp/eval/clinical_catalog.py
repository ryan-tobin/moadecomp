"""Open Targets / ChEMBL clinical safety audit & pan-atlas catalog."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json, canonical_base_drug

rdBase.DisableLog("rdApp.*")

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
OT_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"
USER_AGENT = "moadecomp-research/0.1 (academic computational biology)"


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.strip().lower())


def _safe_float(val: object) -> float:
    return float(np.asarray(val, dtype=np.float64).reshape(-1)[0])


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    retries: int = 4,
    timeout: float = 30.0,
) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    data_bytes: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data_bytes = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data_bytes, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                obj = json.loads(raw)
                return obj if isinstance(obj, dict) else {"data": obj}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
            last_err = exc
            time.sleep(min(2.0**attempt, 8.0))
    raise RuntimeError(f"HTTP request failed after {retries} attempts for {url}: {last_err}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_best_chembl_mol(mols: list[dict[str, Any]]) -> dict[str, Any]:
    """Select parent ChEMBL molecule prioritizing highest clinical phase and non-salt parent."""

    def _score(m: dict[str, Any]) -> tuple[int, float, int, str]:
        hier = m.get("molecule_hierarchy") or {}
        cid = str(m.get("molecule_chembl_id") or "")
        is_parent = 1 if str(hier.get("parent_chembl_id") or cid) == cid else 0
        raw_phase = m.get("max_phase")
        phase = float(raw_phase) if raw_phase is not None else -1.0
        has_name = 1 if m.get("pref_name") else 0
        return (is_parent, phase, has_name, cid)

    return max(mols, key=_score)


def _stage_to_numeric(stage: object) -> float:
    if stage is None:
        return np.nan
    s = str(stage).strip().upper()
    mapping = {
        "APPROVAL": 4.0,
        "APPROVED": 4.0,
        "PHASE_4": 4.0,
        "4": 4.0,
        "4.0": 4.0,
        "PHASE_3": 3.0,
        "3": 3.0,
        "3.0": 3.0,
        "PHASE_2_3": 2.5,
        "PHASE_2": 2.0,
        "2": 2.0,
        "2.0": 2.0,
        "PHASE_1_2": 1.5,
        "PHASE_1": 1.0,
        "1": 1.0,
        "1.0": 1.0,
        "EARLY_PHASE_1": 0.5,
        "PHASE_0": 0.5,
        "PRECLINICAL": 0.0,
        "0": 0.0,
        "0.0": 0.0,
    }
    if s in mapping:
        return mapping[s]
    try:
        return float(s)
    except ValueError:
        return np.nan


def _fetch_and_cache_clinical_metadata(
    drugs_df: pd.DataFrame,
    cache_path: Path,
    receipt_path: Path,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Map unique Tahoe parent compounds to ChEMBL + Open Targets and cache locally."""
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Build unique parent list with RDKit full 27-char InChIKey + representative base name
    parents: list[dict[str, str]] = []
    for pid_key, grp in drugs_df.groupby("parent_id", sort=True):
        pid = str(pid_key)
        smi = str(_as_series(grp, "parent_smiles").iloc[0] or "")
        drug_names = _as_series(grp, "drug").astype(str).tolist()
        base_name = canonical_base_drug(drug_names[0])
        ik_full = ""
        if smi:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                ik_full = str(Chem.MolToInchiKey(mol) or "")
        parents.append(
            {
                "parent_id": pid,
                "inchikey_full": ik_full,
                "base_name": base_name,
                "raw_name": drug_names[0],
            }
        )

    # 2. Tier 1: Batch ChEMBL lookup by exact 27-char standard_inchi_key
    ik_to_mols: dict[str, list[dict[str, Any]]] = {}
    valid_iks = sorted({p["inchikey_full"] for p in parents if p["inchikey_full"]})
    for start in range(0, len(valid_iks), 35):
        batch = valid_iks[start : start + 35]
        qs = urllib.parse.urlencode(
            {"molecule_structures__standard_inchi_key__in": ",".join(batch), "limit": 200}
        )
        res = _http_json(f"{CHEMBL_BASE}/molecule.json?{qs}")
        for m in res.get("molecules", []):
            ik = str((m.get("molecule_structures") or {}).get("standard_inchi_key") or "")
            if ik:
                ik_to_mols.setdefault(ik, []).append(m)
        time.sleep(0.15)

    parent_to_chembl: dict[str, dict[str, Any]] = {}
    unmapped: list[dict[str, str]] = []
    for p in parents:
        mols = ik_to_mols.get(p["inchikey_full"], [])
        if mols:
            best = _pick_best_chembl_mol(mols)
            parent_to_chembl[p["parent_id"]] = {"match_tier": "chembl_inchikey_exact", "mol": best}
        else:
            unmapped.append(p)

    # 3. Tier 2: Connectivity-block (14-char) fallback in ChEMBL
    still_unmapped: list[dict[str, str]] = []
    for p in unmapped:
        pid = p["parent_id"]
        if len(pid) == 14 and pid.isupper() and pid.isalpha():
            qs = urllib.parse.urlencode(
                {"molecule_structures__standard_inchi_key__istartswith": pid, "limit": 20}
            )
            try:
                res = _http_json(f"{CHEMBL_BASE}/molecule.json?{qs}")
                mols = res.get("molecules", [])
            except RuntimeError:
                mols = []
            if mols:
                best = _pick_best_chembl_mol(mols)
                parent_to_chembl[pid] = {"match_tier": "chembl_inchikey_conn14", "mol": best}
                time.sleep(0.1)
                continue
            time.sleep(0.1)
        still_unmapped.append(p)

    # 4. Tier 3: Open Targets exact-name drug search fallback for biologics/salts/inorganics
    ot_search_q = """
    query searchDrug($q: String!) {
      search(queryString: $q, entityNames: ["drug"], page: {index: 0, size: 5}) {
        hits { id name entity }
      }
    }
    """
    for p in still_unmapped:
        pid = p["parent_id"]
        query_name = p["base_name"] or p["raw_name"]
        try:
            res = _http_json(
                OT_GRAPHQL, payload={"query": ot_search_q, "variables": {"q": query_name}}
            )
            hits = ((res.get("data") or {}).get("search") or {}).get("hits") or []
        except RuntimeError:
            hits = []
        norm_q = _norm_key(query_name)
        matched_id = ""
        matched_name = ""
        for h in hits:
            if _norm_key(str(h.get("name") or "")) == norm_q:
                matched_id = str(h.get("id") or "")
                matched_name = str(h.get("name") or "")
                break
        if matched_id:
            parent_to_chembl[pid] = {
                "match_tier": "opentargets_name_exact",
                "mol": {"molecule_chembl_id": matched_id, "pref_name": matched_name},
            }
        time.sleep(0.08)

    # Collect unique parent ChEMBL IDs (preferring hierarchy parent_chembl_id when available)
    parent_id_to_cid: dict[str, str] = {}
    for pid, entry in parent_to_chembl.items():
        mol = entry["mol"]
        hier = mol.get("molecule_hierarchy") or {}
        cid = str(hier.get("parent_chembl_id") or mol.get("molecule_chembl_id") or "")
        if cid:
            parent_id_to_cid[pid] = cid
            entry["resolved_chembl_id"] = cid

    all_cids = sorted(set(parent_id_to_cid.values()))

    # 5. Batch fetch ChEMBL drug warnings (Withdrawn & Black Box Warning records)
    chembl_warnings: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(all_cids), 40):
        batch = all_cids[start : start + 40]
        qs = urllib.parse.urlencode({"molecule_chembl_id__in": ",".join(batch), "limit": 500})
        res = _http_json(f"{CHEMBL_BASE}/drug_warning.json?{qs}")
        for w in res.get("drug_warnings", []):
            cid = str(w.get("molecule_chembl_id") or "")
            if cid:
                chembl_warnings.setdefault(cid, []).append(
                    {
                        "warning_type": w.get("warning_type"),
                        "warning_class": w.get("warning_class"),
                        "warning_description": w.get("warning_description"),
                        "warning_country": w.get("warning_country"),
                        "warning_year": w.get("warning_year"),
                    }
                )
        time.sleep(0.15)

    # 6. Introspect live Open Targets Drug schema & batch fetch rich clinical annotations
    intro = _http_json(
        OT_GRAPHQL,
        payload={"query": '{ __type(name: "Drug") { fields { name } } }'},
    )
    ot_fields = {
        str(f["name"])
        for f in (((intro.get("data") or {}).get("__type") or {}).get("fields") or [])
    }

    stage_field = (
        "maximumClinicalStage"
        if "maximumClinicalStage" in ot_fields
        else ("maximumClinicalTrialPhase" if "maximumClinicalTrialPhase" in ot_fields else "")
    )
    select_parts = ["id", "name"]
    for cand in (
        stage_field,
        "drugType",
        "isApproved",
        "hasBeenWithdrawn",
        "blackBoxWarning",
        "yearOfFirstApproval",
    ):
        if cand and cand in ot_fields:
            select_parts.append(cand)
    if "drugWarnings" in ot_fields:
        select_parts.append("drugWarnings { warningType toxicityClass description year country }")
    if "indications" in ot_fields:
        select_parts.append("indications { count }")
    if "adverseEvents" in ot_fields:
        select_parts.append("adverseEvents(page: {index: 0, size: 1}) { count }")

    ot_query = (
        "query batchDrugs($ids: [String!]!) { drugs(chemblIds: $ids) { "
        + " ".join(select_parts)
        + " } }"
    )

    ot_drugs: dict[str, dict[str, Any]] = {}
    for start in range(0, len(all_cids), 40):
        batch = all_cids[start : start + 40]
        res = _http_json(OT_GRAPHQL, payload={"query": ot_query, "variables": {"ids": batch}})
        for d_obj in (res.get("data") or {}).get("drugs") or []:
            if isinstance(d_obj, dict) and d_obj.get("id"):
                ot_drugs[str(d_obj["id"])] = d_obj
        time.sleep(0.15)

    payload_out: dict[str, Any] = {
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": {"chembl_rest": CHEMBL_BASE, "opentargets_graphql": OT_GRAPHQL},
        "ot_drug_fields_queried": select_parts,
        "n_unique_parents": len(parents),
        "n_mapped_chembl": len(parent_id_to_cid),
        "n_mapped_opentargets": len(ot_drugs),
        "parent_mappings": {
            pid: {
                "match_tier": entry["match_tier"],
                "resolved_chembl_id": entry.get("resolved_chembl_id", ""),
                "chembl_pref_name": entry["mol"].get("pref_name"),
                "chembl_max_phase": entry["mol"].get("max_phase"),
                "chembl_withdrawn_flag": entry["mol"].get("withdrawn_flag"),
                "chembl_black_box_warning": entry["mol"].get("black_box_warning"),
                "chembl_first_approval": entry["mol"].get("first_approval"),
                "chembl_molecule_type": entry["mol"].get("molecule_type"),
            }
            for pid, entry in sorted(parent_to_chembl.items())
        },
        "chembl_warnings": chembl_warnings,
        "opentargets_drugs": ot_drugs,
    }

    cache_path.write_text(json.dumps(payload_out, indent=2), encoding="utf-8")

    # Log SHA-256 into unified data/raw/download_receipt.json
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        files_map = receipt.setdefault("files", {})
        files_map["opentargets/tahoe_drugs_clinical_cache.json"] = {
            "bytes": int(cache_path.stat().st_size),
            "sha256": _sha256_file(cache_path),
            "source": f"{CHEMBL_BASE} + {OT_GRAPHQL}",
            "fetched_utc": payload_out["fetched_utc"],
        }
        receipt["n_files_verified"] = len(files_map)
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    return payload_out


def _mwu_summary(x_pos: np.ndarray, x_neg: np.ndarray) -> dict[str, Any]:
    xp = x_pos[np.isfinite(x_pos)]
    xn = x_neg[np.isfinite(x_neg)]
    if len(xp) < 3 or len(xn) < 3:
        return {"n_pos": int(len(xp)), "n_neg": int(len(xn)), "p_two_sided": None}
    res = mannwhitneyu(xp, xn, alternative="two-sided")
    u_stat = _safe_float(res.statistic)
    pval = _safe_float(res.pvalue)
    # Rank-biserial correlation (Cliff's delta equivalent: +1 if pos > neg)
    cliffs_delta = 2.0 * u_stat / float(len(xp) * len(xn)) - 1.0
    return {
        "n_pos": int(len(xp)),
        "n_neg": int(len(xn)),
        "median_pos": round(float(np.median(xp)), 4),
        "median_neg": round(float(np.median(xn)), 4),
        "mean_pos": round(float(np.mean(xp)), 4),
        "mean_neg": round(float(np.mean(xn)), 4),
        "cliffs_delta": round(float(cliffs_delta), 4),
        "p_two_sided": round(pval, 6),
    }


def _stat_and_pvalue(res: object) -> tuple[float, float]:
    return (
        _safe_float(getattr(res, "statistic", float("nan"))),
        _safe_float(getattr(res, "pvalue", float("nan"))),
    )


def _fisher_2x2(a_pos_flag: np.ndarray, b_group_flag: np.ndarray) -> dict[str, Any]:
    a = a_pos_flag.astype(bool)
    b = b_group_flag.astype(bool)
    t11 = int(np.sum(a & b))
    t10 = int(np.sum((~a) & b))
    t01 = int(np.sum(a & (~b)))
    t00 = int(np.sum((~a) & (~b)))
    res = fisher_exact([[t11, t10], [t01, t00]], alternative="two-sided")
    odds, pval = _stat_and_pvalue(res)
    return {
        "table_2x2": [[t11, t10], [t01, t00]],
        "rate_in_group": round(t11 / max(t11 + t10, 1), 4),
        "rate_outside_group": round(t01 / max(t01 + t00, 1), 4),
        "odds_ratio": round(odds, 4) if np.isfinite(odds) else None,
        "p_two_sided": round(pval, 6),
    }


def run_clinical_catalog(
    cfg: ExperimentConfig,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run clinical safety audit and export pan-atlas Supplementary Table S2."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    res_dir = cfg.paths.results_dir
    out_dir = res_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    pan_df = pd.read_csv(res_dir / "benchmarks/pan_atlas_moa_decomposition.csv")

    cache_path = raw_dir / "opentargets/tahoe_drugs_clinical_cache.json"
    receipt_path = raw_dir / "download_receipt.json"
    cache = _fetch_and_cache_clinical_metadata(
        drugs_df, cache_path=cache_path, receipt_path=receipt_path, force_refresh=force_refresh
    )

    parent_maps: dict[str, dict[str, Any]] = cache["parent_mappings"]
    chembl_warns: dict[str, list[dict[str, Any]]] = cache["chembl_warnings"]
    ot_drugs: dict[str, dict[str, Any]] = cache["opentargets_drugs"]

    # Build per-parent clinical annotation table
    clin_rows: list[dict[str, Any]] = []
    for pid in sorted(_as_series(drugs_df, "parent_id").astype(str).unique().tolist()):
        pm = parent_maps.get(pid, {})
        cid = str(pm.get("resolved_chembl_id") or "")
        ot = ot_drugs.get(cid, {}) if cid else {}
        cw_list = chembl_warns.get(cid, []) if cid else []
        ot_warns = ot.get("drugWarnings") or []

        raw_stage = ot.get("maximumClinicalStage", ot.get("maximumClinicalTrialPhase"))
        max_phase_num = _stage_to_numeric(raw_stage)
        if not np.isfinite(max_phase_num):
            max_phase_num = _stage_to_numeric(pm.get("chembl_max_phase"))

        is_approved = bool(ot.get("isApproved")) or (
            np.isfinite(max_phase_num) and max_phase_num >= 4.0
        )
        has_withdrawn = (
            bool(ot.get("hasBeenWithdrawn"))
            or bool(pm.get("chembl_withdrawn_flag"))
            or any("withdraw" in str(w.get("warning_type") or "").lower() for w in cw_list)
            or any("withdraw" in str(w.get("warningType") or "").lower() for w in ot_warns)
        )
        has_bbox = (
            bool(ot.get("blackBoxWarning"))
            or bool(pm.get("chembl_black_box_warning"))
            or any("black box" in str(w.get("warning_type") or "").lower() for w in cw_list)
            or any("black box" in str(w.get("warningType") or "").lower() for w in ot_warns)
        )

        tox_classes = sorted(
            {
                str(x).strip()
                for x in (
                    [w.get("warning_class") for w in cw_list]
                    + [w.get("toxicityClass") for w in ot_warns]
                )
                if x and str(x).strip().lower() != "none"
            }
        )
        ae_block = ot.get("adverseEvents") or {}
        ind_block = ot.get("indications") or {}
        faers_cnt = ae_block.get("count")
        ind_cnt = ind_block.get("count")

        clin_rows.append(
            {
                "parent_id": pid,
                "chembl_id": cid,
                "chembl_match_tier": str(pm.get("match_tier") or "unmapped"),
                "ot_drug_name": str(ot.get("name") or pm.get("chembl_pref_name") or ""),
                "ot_drug_type": str(ot.get("drugType") or pm.get("chembl_molecule_type") or ""),
                "ot_max_clinical_stage": str(raw_stage) if raw_stage is not None else "",
                "max_clinical_phase_num": max_phase_num,
                "ot_is_approved": is_approved if cid else np.nan,
                "ot_has_been_withdrawn": has_withdrawn if cid else np.nan,
                "ot_black_box_warning": has_bbox if cid else np.nan,
                "has_safety_warning_or_withdrawn": (has_withdrawn or has_bbox) if cid else np.nan,
                "warning_toxicity_classes": ";".join(tox_classes),
                "n_warning_records": int(max(len(cw_list), len(ot_warns))) if cid else 0,
                "faers_sig_ae_count": float(faers_cnt) if faers_cnt is not None else np.nan,
                "ot_indication_count": float(ind_cnt) if ind_cnt is not None else np.nan,
                "first_approval_year": ot.get(
                    "yearOfFirstApproval", pm.get("chembl_first_approval")
                ),
            }
        )
    clin_df = pd.DataFrame(clin_rows)

    # Merge Replogle K562 & RPE1 rank gains for Supplementary Table S2
    k562_path = res_dir / "benchmarks/replogle_k562_per_drug.csv"
    rpe1_path = out_dir / "replogle_rpe1_per_drug.csv"

    s2 = pan_df.merge(
        _as_dataframe(drugs_df[["drug", "parent_smiles", "murcko_scaffold"]]),
        on="drug",
        how="left",
    ).merge(clin_df, on="parent_id", how="left")

    # Compute canonical approval union: OT isApproved | ChEMBL max_phase >= 4.0 | Tahoe approved
    ot_appr_col = _as_series(s2, "ot_is_approved").fillna(False).astype(bool)
    max_phase_col = _as_series(s2, "max_clinical_phase_num").to_numpy(dtype=np.float64)
    tahoe_appr_col = (
        _as_series(s2, "human_approved").fillna("").astype(str).str.strip().str.lower() == "yes"
    )
    s2["is_approved_union"] = (
        ot_appr_col.to_numpy(dtype=bool)
        | (np.isfinite(max_phase_col) & (max_phase_col >= 4.0))
        | tahoe_appr_col.to_numpy(dtype=bool)
    )

    if k562_path.exists():
        kdf = pd.read_csv(k562_path)
        k_cols = [
            "drug",
            "M1_expressed_rank",
            "M4_null_proj_k1_rank",
            "M4_null_proj_k5_rank",
        ]
        if "AllDrugs_SVD_k5_rank" in kdf.columns:
            k_cols.append("AllDrugs_SVD_k5_rank")
        k_sub = _as_dataframe(kdf[k_cols]).rename(
            columns={
                "M1_expressed_rank": "k562_M1_rank",
                "M4_null_proj_k1_rank": "k562_M4k1_rank",
                "M4_null_proj_k5_rank": "k562_M4k5_rank",
                "AllDrugs_SVD_k5_rank": "k562_AllDrugs_k5_rank",
            }
        )
        k_sub["k562_rank_improvement_k5"] = _as_series(k_sub, "k562_M1_rank") - _as_series(
            k_sub, "k562_M4k5_rank"
        )
        s2 = s2.merge(k_sub, on="drug", how="left")

    if rpe1_path.exists():
        rdf = pd.read_csv(rpe1_path)
        r_cols = [
            "drug",
            "M1_expressed_rank",
            "M4_null_proj_k1_rank",
            "M4_null_proj_k5_rank",
        ]
        if "AllDrugs_SVD_k5_rank" in rdf.columns:
            r_cols.append("AllDrugs_SVD_k5_rank")
        r_sub = _as_dataframe(rdf[r_cols]).rename(
            columns={
                "M1_expressed_rank": "rpe1_M1_rank",
                "M4_null_proj_k1_rank": "rpe1_M4k1_rank",
                "M4_null_proj_k5_rank": "rpe1_M4k5_rank",
                "AllDrugs_SVD_k5_rank": "rpe1_AllDrugs_k5_rank",
            }
        )
        r_sub["rpe1_rank_improvement_k5"] = _as_series(r_sub, "rpe1_M1_rank") - _as_series(
            r_sub, "rpe1_M4k5_rank"
        )
        s2 = s2.merge(r_sub, on="drug", how="left")

    s2 = s2.sort_values(by=["mean_nuisance_energy_frac", "drug"], ascending=[False, True])
    s2 = s2.reset_index(drop=True)
    s2_path = out_dir / "Supplementary_Table_S2_pan_atlas_moadecomp.csv"
    s2.to_csv(s2_path, index=False)

    # Deduplicate to unique parent_stereo_id (preserving biologically distinct enantiomers!)
    p_rows: list[dict[str, Any]] = []
    for psid_key, grp in s2.groupby("parent_stereo_id", sort=True):
        cid = str(_as_series(grp, "chembl_id").iloc[0] or "")
        if not cid:
            continue
        p_rows.append(
            {
                "parent_stereo_id": str(psid_key),
                "parent_id": str(_as_series(grp, "parent_id").iloc[0]),
                "drug": str(_as_series(grp, "drug").iloc[0]),
                "chembl_id": cid,
                "stratum": str(_as_series(grp, "stratum").iloc[0]),
                "moa_fine": str(_as_series(grp, "moa_fine").iloc[0]),
                "mean_nuis_frac": float(_as_series(grp, "mean_nuisance_energy_frac").mean()),
                "mean_res_frac": float(_as_series(grp, "mean_residual_energy_frac").mean()),
                "mean_rms_lfc": float(_as_series(grp, "mean_rms_lfc_expr").mean()),
                "max_prism_cytotoxic_lines": int(
                    _as_series(grp, "n_prism_cytotoxic_lines").fillna(0).max()
                ),
                "max_null_prism_cytotoxic_lines": int(
                    _as_series(grp, "n_null_lines_prism_cytotoxic").fillna(0).max()
                ),
                "max_null_prism_measured": int(
                    _as_series(grp, "n_null_lines_prism_measured").fillna(0).max()
                ),
                "n_union_null_1_0_prism_measured": int(
                    _as_series(grp, "n_union_null_1_0_prism_measured").fillna(0).max()
                ),
                "n_union_null_1_0_prism_cytotoxic": int(
                    _as_series(grp, "n_union_null_1_0_prism_cytotoxic").fillna(0).max()
                ),
                "median_union_null_1_0_prism_lfc": float(
                    _as_series(grp, "median_union_null_1_0_prism_lfc").min()
                ),
                "is_strict_union_null_killer_1_0": bool(
                    _as_series(grp, "is_strict_union_null_killer_1_0").fillna(False).any()
                ),
                "is_strict_union_null_killer_0_05": bool(
                    _as_series(grp, "is_strict_union_null_killer_0_05").fillna(False).any()
                ),
                "mean_obs_prism_lfc": float(_as_series(grp, "mean_obs_prism_lfc").mean()),
                "max_phase": float(_as_series(grp, "max_clinical_phase_num").iloc[0]),
                "is_approved": bool(_as_series(grp, "is_approved_union").any()),
                "has_withdrawn": bool(_as_series(grp, "ot_has_been_withdrawn").iloc[0]),
                "has_bbox": bool(_as_series(grp, "ot_black_box_warning").iloc[0]),
                "has_safety_flag": bool(_as_series(grp, "has_safety_warning_or_withdrawn").iloc[0]),
                "faers_ae_count": float(_as_series(grp, "faers_sig_ae_count").iloc[0]),
                "warning_classes": str(_as_series(grp, "warning_toxicity_classes").iloc[0]),
            }
        )
    pdf = pd.DataFrame(p_rows)

    nuis = _as_series(pdf, "mean_nuis_frac").to_numpy(dtype=np.float64)
    rms = _as_series(pdf, "mean_rms_lfc").to_numpy(dtype=np.float64)
    safe_flag = _as_series(pdf, "has_safety_flag").to_numpy(dtype=bool)
    bbox_flag = _as_series(pdf, "has_bbox").to_numpy(dtype=bool)
    wd_flag = _as_series(pdf, "has_withdrawn").to_numpy(dtype=bool)
    appr_flag = _as_series(pdf, "is_approved").to_numpy(dtype=bool)
    faers = _as_series(pdf, "faers_ae_count").to_numpy(dtype=np.float64)
    null_kills = _as_series(pdf, "max_null_prism_cytotoxic_lines").to_numpy(dtype=np.int64)
    null_meas = _as_series(pdf, "max_null_prism_measured").to_numpy(dtype=np.int64)
    any_kills = _as_series(pdf, "max_prism_cytotoxic_lines").to_numpy(dtype=np.int64)

    # Pre-specified hypothesis tests
    faers_valid = np.isfinite(faers) & np.isfinite(nuis)
    rho_nuis_faers = spearmanr(nuis[faers_valid], faers[faers_valid])
    rho_rms_faers = spearmanr(rms[faers_valid], faers[faers_valid])

    # Approved-only subset (avoids confounding by investigational drugs lacking post-market FAERS)
    appr_df = _as_dataframe(pdf[_as_series(pdf, "is_approved")])
    a_nuis = _as_series(appr_df, "mean_nuis_frac").to_numpy(dtype=np.float64)
    a_safe = _as_series(appr_df, "has_safety_flag").to_numpy(dtype=bool)
    a_bbox = _as_series(appr_df, "has_bbox").to_numpy(dtype=bool)
    a_wd = _as_series(appr_df, "has_withdrawn").to_numpy(dtype=bool)
    a_faers = _as_series(appr_df, "faers_ae_count").to_numpy(dtype=np.float64)
    a_fvalid = np.isfinite(a_faers) & np.isfinite(a_nuis)
    rho_appr_faers = spearmanr(a_nuis[a_fvalid], a_faers[a_fvalid])

    # Auditable target-null subset in PRISM (at least 5 target-null lines measured)
    null_meas_mask = null_meas >= 5
    null_kill_ge3 = null_kills >= 3
    null_kill_ge1 = null_kills >= 1

    # Spotlight table of drugs killing >=3 target-null lines in PRISM (strictly >=5 measured!)
    spotlight_df = _as_dataframe(
        pdf[
            (_as_series(pdf, "max_null_prism_measured") >= 5)
            & (_as_series(pdf, "max_null_prism_cytotoxic_lines") >= 3)
        ]
    )
    spotlight_df = spotlight_df.sort_values(
        by=["max_null_prism_cytotoxic_lines", "mean_nuis_frac"], ascending=[False, False]
    )
    spotlight_records = _as_dataframe(
        spotlight_df[
            [
                "drug",
                "chembl_id",
                "stratum",
                "max_null_prism_cytotoxic_lines",
                "max_null_prism_measured",
                "n_union_null_1_0_prism_measured",
                "n_union_null_1_0_prism_cytotoxic",
                "median_union_null_1_0_prism_lfc",
                "is_strict_union_null_killer_1_0",
                "is_strict_union_null_killer_0_05",
                "mean_nuis_frac",
                "is_approved",
                "has_bbox",
                "has_withdrawn",
                "faers_ae_count",
                "warning_classes",
            ]
        ]
    ).to_dict(orient="records")

    summary: dict[str, Any] = {
        "deduplication_key": "parent_stereo_id",
        "n_unique_parents_total": int(_as_series(drugs_df, "parent_stereo_id").nunique()),
        "n_unique_parents_mapped_chembl": int(len(pdf)),
        "n_unique_parents_mapped_opentargets": int(cache["n_mapped_opentargets"]),
        "match_tier_counts": {
            str(k): int(v)
            for k, v in _as_series(clin_df, "chembl_match_tier").value_counts().items()
        },
        "clinical_counts_mapped_parents": {
            "n_approved": int(np.sum(appr_flag)),
            "n_non_approved_investigational": int(np.sum(~appr_flag)),
            "n_black_box_warning": int(np.sum(bbox_flag)),
            "n_withdrawn": int(np.sum(wd_flag)),
            "n_any_safety_warning_or_withdrawn": int(np.sum(safe_flag)),
            "n_with_faers_count": int(np.sum(faers_valid)),
        },
        "tests_all_mapped_parents": {
            "nuis_frac_safety_warning_vs_none": _mwu_summary(nuis[safe_flag], nuis[~safe_flag]),
            "nuis_frac_black_box_vs_none": _mwu_summary(nuis[bbox_flag], nuis[~bbox_flag]),
            "nuis_frac_withdrawn_vs_none": _mwu_summary(nuis[wd_flag], nuis[~wd_flag]),
            "nuis_frac_approved_vs_investigational": _mwu_summary(
                nuis[appr_flag], nuis[~appr_flag]
            ),
            "rms_lfc_safety_warning_vs_none": _mwu_summary(rms[safe_flag], rms[~safe_flag]),
            "faers_ae_vs_nuis_frac_spearman": {
                "n": int(np.sum(faers_valid)),
                "rho": round(_stat_and_pvalue(rho_nuis_faers)[0], 4),
                "p_two_sided": round(_stat_and_pvalue(rho_nuis_faers)[1], 6),
            },
            "faers_ae_vs_rms_lfc_spearman": {
                "n": int(np.sum(faers_valid)),
                "rho": round(_stat_and_pvalue(rho_rms_faers)[0], 4),
                "p_two_sided": round(_stat_and_pvalue(rho_rms_faers)[1], 6),
            },
            "cytotoxic_ge5_lines_vs_safety_warning_fisher": _fisher_2x2(safe_flag, any_kills >= 5),
        },
        "tests_approved_parents_only": {
            "nuis_frac_safety_warning_vs_none": _mwu_summary(a_nuis[a_safe], a_nuis[~a_safe]),
            "nuis_frac_black_box_vs_none": _mwu_summary(a_nuis[a_bbox], a_nuis[~a_bbox]),
            "nuis_frac_withdrawn_vs_none": _mwu_summary(a_nuis[a_wd], a_nuis[~a_wd]),
            "faers_ae_vs_nuis_frac_spearman": {
                "n": int(np.sum(a_fvalid)),
                "rho": round(_stat_and_pvalue(rho_appr_faers)[0], 4),
                "p_two_sided": round(_stat_and_pvalue(rho_appr_faers)[1], 6),
            },
        },
        "tests_target_null_prism_killers": {
            "n_parents_with_ge5_target_null_prism_lines": int(np.sum(null_meas_mask)),
            "kill_ge3_null_lines_vs_safety_warning_fisher": _fisher_2x2(
                safe_flag[null_meas_mask], null_kill_ge3[null_meas_mask]
            ),
            "kill_ge1_null_lines_vs_safety_warning_fisher": _fisher_2x2(
                safe_flag[null_meas_mask], null_kill_ge1[null_meas_mask]
            ),
            "spotlight_target_null_killers_ge3": spotlight_records,
        },
        "supplementary_table_s2_path": str(s2_path),
        "n_rows_supplementary_table_s2": int(len(s2)),
    }

    (out_dir / "clinical_translation_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary
