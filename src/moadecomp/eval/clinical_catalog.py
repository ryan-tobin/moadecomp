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
from rich.progress import track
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
    timeout: float = 60.0,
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
    """Map unique Tahoe parent_stereo_id compounds to ChEMBL + Open Targets and cache."""
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Build unique parent_stereo_id list (359 entries) with RDKit 27-char InChIKey + names
    parents: list[dict[str, str]] = []
    for psid_key, grp in drugs_df.groupby("parent_stereo_id", sort=True):
        psid = str(psid_key)
        pid = str(_as_series(grp, "parent_id").iloc[0])
        smi = str(_as_series(grp, "parent_smiles").iloc[0] or "")
        drug_names = sorted(_as_series(grp, "drug").astype(str).tolist())
        base_name = canonical_base_drug(drug_names[0])
        ik_full = ""
        if smi:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                ik_full = str(Chem.MolToInchiKey(mol) or "")
        parents.append(
            {
                "parent_stereo_id": psid,
                "parent_id": pid,
                "inchikey_full": ik_full,
                "base_name": base_name,
                "raw_name": drug_names[0],
            }
        )

    # Load existing cache for incremental stereo upgrade (avoids redundant slow EBI hits)
    existing: dict[str, Any] | None = None
    if cache_path.exists():
        existing = json.loads(cache_path.read_text(encoding="utf-8"))
    old_pmap: dict[str, dict[str, Any]] = (
        dict(existing.get("parent_mappings", {})) if existing is not None else {}
    )
    old_warns: dict[str, list[dict[str, Any]]] = (
        dict(existing.get("chembl_warnings", {})) if existing is not None else {}
    )
    old_ot: dict[str, dict[str, Any]] = (
        dict(existing.get("opentargets_drugs", {})) if existing is not None else {}
    )

    # Identify flat-SMILES InChIKey collisions & multi-stereoisomer parent_ids
    ik_counts: dict[str, int] = {}
    pid_stereo_sets: dict[str, set[str]] = {}
    for p in parents:
        pid_stereo_sets.setdefault(p["parent_id"], set()).add(p["parent_stereo_id"])
        if p["inchikey_full"]:
            ik_counts[p["inchikey_full"]] = ik_counts.get(p["inchikey_full"], 0) + 1
    multi_stereo_pids = {pid for pid, sset in pid_stereo_sets.items() if len(sset) > 1}
    colliding_flat_psids = {
        p["parent_stereo_id"]
        for p in parents
        if ":" in p["parent_stereo_id"]
        or ("-UHFFFAOYSA-" in p["inchikey_full"] and ik_counts.get(p["inchikey_full"], 0) > 1)
    }

    reused_mappings: dict[str, dict[str, Any]] = {}
    to_fetch: list[dict[str, str]] = []
    for p in parents:
        psid = p["parent_stereo_id"]
        pid = p["parent_id"]
        if psid not in colliding_flat_psids and pid not in multi_stereo_pids:
            old_ent = old_pmap.get(psid) or old_pmap.get(pid)
            if old_ent and str(old_ent.get("resolved_chembl_id") or ""):
                reused_mappings[psid] = dict(old_ent)
                continue
        to_fetch.append(p)

    # 2. Tier 1: Batch ChEMBL lookup by exact 27-char standard_inchi_key (non-colliding only!)
    chembl_available = True
    ik_to_mols: dict[str, list[dict[str, Any]]] = {}
    valid_iks = sorted(
        {
            p["inchikey_full"]
            for p in to_fetch
            if p["inchikey_full"] and p["parent_stereo_id"] not in colliding_flat_psids
        }
    )
    for start in track(
        range(0, len(valid_iks), 12), description="ChEMBL Tier 1 (exact InChIKey)"
    ):
        if not chembl_available:
            break
        batch = valid_iks[start : start + 12]
        qs = urllib.parse.urlencode(
            {"molecule_structures__standard_inchi_key__in": ",".join(batch), "limit": 200}
        )
        try:
            res = _http_json(f"{CHEMBL_BASE}/molecule.json?{qs}", retries=2, timeout=20.0)
        except RuntimeError:
            chembl_available = False
            break
        for m in res.get("molecules", []):
            ik = str((m.get("molecule_structures") or {}).get("standard_inchi_key") or "")
            if ik:
                ik_to_mols.setdefault(ik, []).append(m)
        time.sleep(0.15)

    parent_to_chembl: dict[str, dict[str, Any]] = {}
    unmapped: list[dict[str, str]] = []
    for p in to_fetch:
        psid = p["parent_stereo_id"]
        mols = (
            ik_to_mols.get(p["inchikey_full"], [])
            if psid not in colliding_flat_psids
            else []
        )
        if mols:
            best = _pick_best_chembl_mol(mols)
            parent_to_chembl[psid] = {"match_tier": "chembl_inchikey_exact", "mol": best}
        else:
            unmapped.append(p)

    # 3. Tier 2: Exact drug-name lookup via ChEMBL pref_name__iexact & Open Targets BEFORE conn14
    ot_search_q = """
    query searchDrug($q: String!) {
      search(queryString: $q, entityNames: ["drug"], page: {index: 0, size: 5}) {
        hits { id name entity }
      }
    }
    """
    salt_paren_re = re.compile(
        r"\s*\([^)]*(?:hydrochloride|chloride|sulfate|maleate|mesylate|hydrate|"
        r"hemihydrate|tartrate|citrate|fumarate|phosphate|sodium|potassium|"
        r"calcium|acetate|bromide|tosylate|besylate)[^)]*\)\s*$",
        flags=re.IGNORECASE,
    )
    still_unmapped: list[dict[str, str]] = []
    for p in track(unmapped, description="ChEMBL/OT Tier 2 (exact name)"):
        psid = p["parent_stereo_id"]
        desalted = salt_paren_re.sub("", p["raw_name"]).strip()
        candidates: list[str] = []
        for nm in (desalted, p["raw_name"], p["base_name"]):
            cleaned = nm.strip()
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        matched_mol: dict[str, Any] | None = None
        matched_tier = ""
        if chembl_available:
            for q_name in candidates:
                qs = urllib.parse.urlencode({"pref_name__iexact": q_name, "limit": 10})
                try:
                    res = _http_json(
                        f"{CHEMBL_BASE}/molecule.json?{qs}", retries=2, timeout=20.0
                    )
                    mols = res.get("molecules", [])
                except RuntimeError as exc:
                    mols = []
                    if "HTTP Error 5" in str(exc) or "timed out" in str(exc).lower():
                        chembl_available = False
                        break
                if mols:
                    matched_mol = _pick_best_chembl_mol(mols)
                    matched_tier = "chembl_name_exact"
                    break
                time.sleep(0.08)

        if matched_mol is None:
            for q_name in candidates:
                try:
                    res = _http_json(
                        OT_GRAPHQL, payload={"query": ot_search_q, "variables": {"q": q_name}}
                    )
                    hits = ((res.get("data") or {}).get("search") or {}).get("hits") or []
                except RuntimeError:
                    hits = []
                norm_q = _norm_key(q_name)
                for h in hits:
                    if _norm_key(str(h.get("name") or "")) == norm_q:
                        matched_mol = {
                            "molecule_chembl_id": str(h.get("id") or ""),
                            "pref_name": str(h.get("name") or ""),
                        }
                        matched_tier = "opentargets_name_exact"
                        break
                if matched_mol is not None:
                    break
                time.sleep(0.08)

        if matched_mol is not None:
            parent_to_chembl[psid] = {"match_tier": matched_tier, "mol": matched_mol}
        else:
            still_unmapped.append(p)

    # 4. Tier 3: Connectivity-block (14-char) fallback in ChEMBL ONLY after exact-name fails
    for p in track(still_unmapped, description="ChEMBL Tier 3 (conn14 fallback)"):
        psid = p["parent_stereo_id"]
        pid = p["parent_id"]
        if chembl_available and len(pid) == 14 and pid.isupper() and pid.isalpha():
            qs = urllib.parse.urlencode(
                {"molecule_structures__standard_inchi_key__istartswith": pid, "limit": 20}
            )
            try:
                res = _http_json(f"{CHEMBL_BASE}/molecule.json?{qs}", retries=2, timeout=20.0)
                mols = res.get("molecules", [])
            except RuntimeError as exc:
                mols = []
                if "HTTP Error 5" in str(exc) or "timed out" in str(exc).lower():
                    chembl_available = False
            if mols:
                best = _pick_best_chembl_mol(mols)
                parent_to_chembl[psid] = {"match_tier": "chembl_inchikey_conn14", "mol": best}
            time.sleep(0.1)
        elif ":" not in psid and pid in old_pmap and str(old_pmap[pid].get("resolved_chembl_id")):
            reused_mappings[psid] = dict(old_pmap[pid])

    # Merge reused mappings with newly resolved mappings (strictly keyed by parent_stereo_id)
    final_mappings: dict[str, dict[str, Any]] = dict(reused_mappings)
    new_cids_set: set[str] = set()
    for psid, entry in parent_to_chembl.items():
        mol = entry["mol"]
        hier = mol.get("molecule_hierarchy") or {}
        cid = str(hier.get("parent_chembl_id") or mol.get("molecule_chembl_id") or "")
        if cid:
            new_cids_set.add(cid)
        final_mappings[psid] = {
            "match_tier": entry["match_tier"],
            "resolved_chembl_id": cid,
            "chembl_pref_name": mol.get("pref_name"),
            "chembl_max_phase": mol.get("max_phase"),
            "chembl_withdrawn_flag": mol.get("withdrawn_flag"),
            "chembl_black_box_warning": mol.get("black_box_warning"),
            "chembl_first_approval": mol.get("first_approval"),
            "chembl_molecule_type": mol.get("molecule_type"),
        }

    all_cids = sorted(
        {
            str(ent.get("resolved_chembl_id") or "")
            for ent in final_mappings.values()
            if str(ent.get("resolved_chembl_id") or "")
        }
    )
    cids_for_warns = (
        sorted(c for c in new_cids_set if c not in old_warns)
        if existing is not None
        else all_cids
    )
    cids_for_ot = (
        sorted(c for c in new_cids_set if c not in old_ot)
        if existing is not None
        else all_cids
    )

    # 5. Batch fetch ChEMBL drug warnings (Withdrawn & Black Box Warning records)
    chembl_warnings: dict[str, list[dict[str, Any]]] = dict(old_warns)
    if chembl_available and cids_for_warns:
        for start in track(range(0, len(cids_for_warns), 25), description="ChEMBL drug warnings"):
            batch = cids_for_warns[start : start + 25]
            qs = urllib.parse.urlencode({"molecule_chembl_id__in": ",".join(batch), "limit": 500})
            try:
                res = _http_json(
                    f"{CHEMBL_BASE}/drug_warning.json?{qs}", retries=2, timeout=20.0
                )
            except RuntimeError:
                chembl_available = False
                break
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
    ot_drugs: dict[str, dict[str, Any]] = dict(old_ot)
    select_parts: list[str] = (
        list(existing.get("ot_drug_fields_queried", [])) if existing is not None else []
    )
    if cids_for_ot:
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
            else (
                "maximumClinicalTrialPhase" if "maximumClinicalTrialPhase" in ot_fields else ""
            )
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
            select_parts.append(
                "drugWarnings { warningType toxicityClass description year country }"
            )
        if "indications" in ot_fields:
            select_parts.append("indications { count }")
        if "adverseEvents" in ot_fields:
            select_parts.append("adverseEvents(page: {index: 0, size: 1}) { count }")

        ot_query = (
            "query batchDrugs($ids: [String!]!) { drugs(chemblIds: $ids) { "
            + " ".join(select_parts)
            + " } }"
        )
        for start in track(
            range(0, len(cids_for_ot), 25), description="Open Targets clinical batch"
        ):
            batch = cids_for_ot[start : start + 25]
            res = _http_json(
                OT_GRAPHQL, payload={"query": ot_query, "variables": {"ids": batch}}
            )
            for d_obj in (res.get("data") or {}).get("drugs") or []:
                if isinstance(d_obj, dict) and d_obj.get("id"):
                    ot_drugs[str(d_obj["id"])] = d_obj
            time.sleep(0.15)

    n_mapped_chembl = sum(
        1 for ent in final_mappings.values() if str(ent.get("resolved_chembl_id") or "")
    )
    payload_out: dict[str, Any] = {
        "cache_key": "parent_stereo_id",
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": {"chembl_rest": CHEMBL_BASE, "opentargets_graphql": OT_GRAPHQL},
        "ot_drug_fields_queried": select_parts,
        "n_unique_parents": len(parents),
        "n_mapped_chembl": n_mapped_chembl,
        "n_mapped_opentargets": len(ot_drugs),
        "parent_mappings": {k: final_mappings[k] for k in sorted(final_mappings)},
        "chembl_warnings": chembl_warnings,
        "opentargets_drugs": ot_drugs,
    }

    cache_path.write_text(
        json.dumps(_sanitize_json(payload_out), indent=2, allow_nan=False), encoding="utf-8"
    )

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
        receipt_path.write_text(
            json.dumps(_sanitize_json(receipt), indent=2, allow_nan=False), encoding="utf-8"
        )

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

    # Build per-parent_stereo_id clinical annotation table (359 entries)
    psid_to_pid = dict(
        zip(
            _as_series(drugs_df, "parent_stereo_id").astype(str).tolist(),
            _as_series(drugs_df, "parent_id").astype(str).tolist(),
            strict=True,
        )
    )
    clin_rows: list[dict[str, Any]] = []
    for psid in sorted(_as_series(drugs_df, "parent_stereo_id").astype(str).unique().tolist()):
        pm = parent_maps.get(psid) or parent_maps.get(psid_to_pid.get(psid, ""), {})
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
                "parent_stereo_id": psid,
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

    # Load 5.0 uM non-DMSO QC covariates for stereo-dedup QC+RMS regression
    samples_df = pd.read_parquet(proc_dir / "samples_canonical.parquet")
    smp_5 = _as_dataframe(
        samples_df[
            (~_as_series(samples_df, "is_dmso_control"))
            & ((_as_series(samples_df, "dose_uM") - 5.0).abs() < 1e-6)
        ]
    )
    qc_by_drug = smp_5.groupby("drug", as_index=False).agg(
        mean_tscp_count=("mean_tscp_count", "mean"),
        mean_gene_count=("mean_gene_count", "mean"),
    )
    if not isinstance(qc_by_drug, pd.DataFrame):
        raise TypeError(f"Expected DataFrame from groupby.agg, got {type(qc_by_drug).__name__}")

    # Merge Replogle K562 & RPE1 rank gains for Supplementary Table S2
    k562_path = res_dir / "benchmarks/replogle_k562_per_drug.csv"
    rpe1_path = out_dir / "replogle_rpe1_per_drug.csv"

    s2 = (
        pan_df.merge(
            _as_dataframe(drugs_df[["drug", "parent_smiles", "murcko_scaffold"]]),
            on="drug",
            how="left",
        )
        .merge(clin_df, on="parent_stereo_id", how="left")
        .merge(qc_by_drug, on="drug", how="left")
    )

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
                "target_concordance": str(_as_series(grp, "target_concordance").iloc[0]),
                "moa_fine": str(_as_series(grp, "moa_fine").iloc[0]),
                "mean_nuis_frac": float(_as_series(grp, "mean_nuisance_energy_frac").mean()),
                "mean_res_frac": float(_as_series(grp, "mean_residual_energy_frac").mean()),
                "mean_rms_lfc": float(_as_series(grp, "mean_rms_lfc_expr").mean()),
                "mean_tscp_count": float(_as_series(grp, "mean_tscp_count").mean()),
                "mean_gene_count": float(_as_series(grp, "mean_gene_count").mean()),
                "mean_null_obs_prism_lfc": float(_as_series(grp, "mean_null_obs_prism_lfc").mean()),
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

    # QC+RMS covariate-adjusted regression on the EXACT stereo-deduplicated parents (Fig. 6b & 6c)
    cov_pdf = _as_dataframe(
        pdf.dropna(subset=["mean_nuis_frac", "mean_tscp_count", "mean_gene_count", "mean_rms_lfc"])
    ).copy()
    x_cov_p = np.column_stack(
        [
            np.ones(len(cov_pdf), dtype=np.float64),
            np.log1p(_as_series(cov_pdf, "mean_tscp_count").to_numpy(dtype=np.float64)),
            np.log1p(_as_series(cov_pdf, "mean_gene_count").to_numpy(dtype=np.float64)),
            _as_series(cov_pdf, "mean_rms_lfc").to_numpy(dtype=np.float64),
        ]
    )
    y_cov_p = _as_series(cov_pdf, "mean_nuis_frac").to_numpy(dtype=np.float64)
    beta_p, *_ = np.linalg.lstsq(x_cov_p, y_cov_p, rcond=None)
    y_res_p = y_cov_p - x_cov_p @ beta_p
    r2_cov_p = 1.0 - float(np.var(y_res_p) / max(float(np.var(y_cov_p)), 1e-12))
    appr_cov_mask = _as_series(cov_pdf, "is_approved").to_numpy(dtype=bool)
    mwu_raw_appr_p = mannwhitneyu(
        y_cov_p[appr_cov_mask], y_cov_p[~appr_cov_mask], alternative="two-sided"
    )
    mwu_adj_appr_p = mannwhitneyu(
        y_res_p[appr_cov_mask], y_res_p[~appr_cov_mask], alternative="two-sided"
    )
    approved_qc_rms_adj = {
        "n_parents": int(len(cov_pdf)),
        "n_approved": int(np.sum(appr_cov_mask)),
        "n_investigational": int(np.sum(~appr_cov_mask)),
        "r2": round(r2_cov_p, 4),
        "raw_p": round(_safe_float(mwu_raw_appr_p.pvalue), 6),
        "adj_p": round(_safe_float(mwu_adj_appr_p.pvalue), 6),
        "resid_median_diff": round(
            float(np.median(y_res_p[appr_cov_mask]) - np.median(y_res_p[~appr_cov_mask])), 4
        ),
    }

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
                "target_concordance",
                "mean_null_obs_prism_lfc",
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
            "approved_vs_investigational_qc_rms_adjusted": approved_qc_rms_adj,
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
