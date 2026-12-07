"""Canonical 1:1 ID mapping, RDKit standardization, PRISM & Replogle curation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json, canonical_base_drug
from moadecomp.eval.target_coverage import load_depmap_expression, parse_targets

rdBase.DisableLog("rdApp.*")

SAMPLE_CONC_RE = re.compile(r"\(['\"](.+?)['\"],\s*([0-9.]+),\s*['\"]uM['\"]\)")
PLATE_NUM_RE = re.compile(r"plate(\d+)", flags=re.IGNORECASE)
SAMPLE_NUM_RE = re.compile(r"smp_(\d+)", flags=re.IGNORECASE)
STEREO_PREFIX_RE = re.compile(r"^(\((?:[RSrs]|[+-]|±)\)|(?:[DL]|cis|trans|meso))-")


def make_parent_stereo_id(
    drug: str,
    base_name: str,
    parent_id: str,
    inchikey_full: str,
) -> str:
    """Build stereochemistry-aware parent ID (27-char InChIKey + flat-SMILES prefix rescue)."""
    _ = base_name
    if not inchikey_full:
        return parent_id
    if "-UHFFFAOYSA-" not in inchikey_full:
        return inchikey_full
    match = STEREO_PREFIX_RE.match(drug.strip())
    if match:
        return f"{inchikey_full}:{match.group(1).upper()}"
    return inchikey_full


def _are_salt_related_bases(name_a: str, name_b: str) -> bool:
    """Return True if two normalized base names are salt variants of the same compound."""
    a = _norm_drug_key(name_a)
    b = _norm_drug_key(name_b)
    if not a or not b:
        return True
    if a == b or a in b or b in a:
        return True
    for root in ("salicyl", "glycyrrhiz"):
        if root in a and root in b:
            return True
    return len(a) >= 6 and len(b) >= 6 and a[:6] == b[:6]


def standardize_smiles_rdkit(smiles: str | None) -> dict[str, Any]:
    """Extract salt-stripped parent SMILES, InChIKey connectivity, and Bemis-Murcko scaffold."""
    if smiles is None or not str(smiles).strip() or str(smiles).strip().lower() == "nan":
        return {
            "rdkit_valid": False,
            "parent_smiles": "",
            "inchikey_conn": "",
            "inchikey_full": "",
            "murcko_scaffold": "",
        }

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return {
            "rdkit_valid": False,
            "parent_smiles": "",
            "inchikey_conn": "",
            "inchikey_full": "",
            "murcko_scaffold": "",
        }

    lfc = rdMolStandardize.LargestFragmentChooser()
    parent = lfc.choose(mol)
    if parent is None:
        parent = mol

    parent_smiles = str(Chem.MolToSmiles(parent, canonical=True))
    inchikey_full = str(Chem.MolToInchiKey(parent) or "")
    inchikey_conn = inchikey_full.split("-")[0] if inchikey_full else ""

    try:
        scaff_mol = MurckoScaffold.GetScaffoldForMol(parent)
    except RuntimeError:
        # Workaround for RDKit 2026.9.2/2026.9.3 macOS arm64 wheel bug in C++ MurckoDecompose
        py_scaffold = getattr(MurckoScaffold, "_pyGetScaffoldForMol", None)
        scaff_mol = py_scaffold(parent) if callable(py_scaffold) else None
    scaff_smi = str(Chem.MolToSmiles(scaff_mol, canonical=True)) if scaff_mol is not None else ""
    # Acyclic / inorganic compounds have empty Murcko rings -> fall back to canonical parent SMILES
    murcko = scaff_smi if scaff_smi else f"ACYCLIC:{parent_smiles}"

    return {
        "rdkit_valid": True,
        "parent_smiles": parent_smiles,
        "inchikey_conn": inchikey_conn,
        "inchikey_full": inchikey_full,
        "murcko_scaffold": murcko,
    }


def _norm_drug_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.strip().lower())


def _is_present(val: object) -> bool:
    """Scalar-safe wrapper around pd.notna for values extracted from DataFrame rows."""
    res = pd.notna(val)
    if isinstance(res, bool | np.bool_):
        return bool(res)
    return bool(np.all(res))


def _extract_anndata_obs_and_x(h5ad_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    adata = ad.read_h5ad(h5ad_path)
    obs_df = adata.obs if isinstance(adata.obs, pd.DataFrame) else adata.obs.to_memory()
    x_raw = adata.X
    if x_raw is None:
        raise ValueError(f"Empty .X matrix in {h5ad_path}")
    to_array = getattr(x_raw, "toarray", None)
    x_dense = np.asarray(to_array() if callable(to_array) else x_raw, dtype=np.float32)
    return obs_df, x_dense


def _curate_cell_lines(
    raw_dir: Path,
    expr_models: set[str],
    chronos_models: set[str],
    prism_models: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta = json.loads(
        (raw_dir / "pie_tahoe100m/preprocessed/meta.json").read_text(encoding="utf-8")
    )
    ctx_to_id: dict[str, int] = {str(k): int(v) for k, v in meta["context_to_id"].items()}

    cell_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/cell_line_metadata.parquet")
    model_df = pd.read_csv(raw_dir / "depmap/Model.csv", low_memory=False)

    # Build deterministic RRID (CVCL) and StrippedCellLineName rescue lookups from DepMap Model.csv
    rrid_to_model: dict[str, str] = {}
    if "RRID" in model_df.columns and "ModelID" in model_df.columns:
        for rrid, mid in zip(
            _as_series(model_df, "RRID").astype(str).str.strip().tolist(),
            _as_series(model_df, "ModelID").astype(str).str.strip().tolist(),
            strict=True,
        ):
            if rrid.startswith("CVCL_"):
                rrid_to_model[rrid] = mid

    name_to_model: dict[str, str] = {}
    if "StrippedCellLineName" in model_df.columns and "ModelID" in model_df.columns:
        for nm, mid in zip(
            _as_series(model_df, "StrippedCellLineName")
            .astype(str)
            .str.upper()
            .str.strip()
            .tolist(),
            _as_series(model_df, "ModelID").astype(str).str.strip().tolist(),
            strict=True,
        ):
            if nm and nm != "NAN":
                name_to_model[nm] = mid

    rows: list[dict[str, Any]] = []
    n_rescued = 0
    for cvcl, cid in sorted(ctx_to_id.items(), key=lambda kv: kv[1]):
        sub = _as_dataframe(
            cell_df[_as_series(cell_df, "Cell_ID_Cellosaur").astype(str).str.strip() == cvcl]
        )
        cell_name = str(_as_series(sub, "cell_name").iloc[0]).strip() if not sub.empty else cvcl
        organ = str(_as_series(sub, "Organ").iloc[0]).strip() if not sub.empty else "Unknown"
        raw_mid = str(_as_series(sub, "Cell_ID_DepMap").iloc[0]).strip() if not sub.empty else ""
        if raw_mid.lower() in {"", "nan", "none"}:
            raw_mid = ""

        n_drivers = (
            int(_as_series(sub, "Driver_Gene_Symbol").dropna().nunique()) if not sub.empty else 0
        )

        # Deterministic rescue if missing from DepMap expression under raw_mid
        final_mid = raw_mid
        rescued = False
        if final_mid not in expr_models:
            cand = rrid_to_model.get(cvcl, "")
            if not cand:
                stripped = re.sub(r"[^A-Z0-9]+", "", cell_name.upper())
                cand = name_to_model.get(stripped, "")
            if cand and cand in expr_models:
                final_mid = cand
                rescued = True
                n_rescued += 1

        rows.append(
            {
                "ctx_id": cid,
                "ctx_cvcl": cvcl,
                "cell_name": cell_name,
                "depmap_id_raw": raw_mid,
                "depmap_id": final_mid,
                "rescued_via_model_csv": rescued,
                "organ": organ,
                "n_driver_mutations": n_drivers,
                "in_depmap_expr": final_mid in expr_models,
                "in_depmap_chronos": final_mid in chronos_models,
                "in_prism_24q2": final_mid in prism_models,
            }
        )

    out_df = pd.DataFrame(rows)
    unmapped_expr = _as_dataframe(out_df[~_as_series(out_df, "in_depmap_expr")])
    log = {
        "n_sequenced_contexts": int(len(out_df)),
        "n_rescued_via_model_csv": n_rescued,
        "n_in_depmap_expr": int(_as_series(out_df, "in_depmap_expr").sum()),
        "n_in_depmap_chronos": int(_as_series(out_df, "in_depmap_chronos").sum()),
        "n_in_prism_24q2": int(_as_series(out_df, "in_prism_24q2").sum()),
        "unmapped_depmap_expr_lines": _as_dataframe(
            unmapped_expr[["ctx_cvcl", "cell_name", "depmap_id_raw"]]
        ).to_dict(orient="records"),
    }
    return out_df, log


def _curate_samples(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    sample_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/sample_metadata.parquet")
    rows: list[dict[str, Any]] = []
    n_whitespace_fixed = 0
    n_unparsed_conc = 0

    for _, row in sample_df.iterrows():
        smp_id = str(row["sample"]).strip()
        plate = str(row["plate"]).strip()
        raw_drug = str(row["drug"])
        clean_drug = raw_drug.strip()
        if clean_drug != raw_drug:
            n_whitespace_fixed += 1

        raw_dc = str(row["drugname_drugconc"])
        m_conc = SAMPLE_CONC_RE.search(raw_dc)
        if m_conc:
            parsed_drug = m_conc.group(1).strip()
            dose_um = float(m_conc.group(2))
        else:
            parsed_drug = clean_drug
            dose_um = float("nan")
            n_unparsed_conc += 1

        m_plate = PLATE_NUM_RE.search(plate)
        plate_num = int(m_plate.group(1)) if m_plate else -1
        # Tahoe plates 1-3, 4-6, 7-9, 10-12 form 3-dose library batches; 13-14 form batch 5
        plate_batch = ((plate_num - 1) // 3) + 1 if plate_num > 0 else -1

        m_smp = SAMPLE_NUM_RE.search(smp_id)
        smp_num = int(m_smp.group(1)) if m_smp else -1

        is_dmso = "dmso" in parsed_drug.lower()
        rows.append(
            {
                "sample_id": smp_id,
                "sample_num": smp_num,
                "plate": plate,
                "plate_num": plate_num,
                "plate_triplet_batch": plate_batch,
                "drug_raw": raw_drug,
                "drug": parsed_drug,
                "dose_uM": dose_um,
                "is_dmso_control": is_dmso,
                "mean_gene_count": float(row["mean_gene_count"]),
                "mean_tscp_count": float(row["mean_tscp_count"]),
                "mean_mread_count": float(row["mean_mread_count"]),
                "mean_pcnt_mito": float(row["mean_pcnt_mito"]),
            }
        )

    out_df = pd.DataFrame(rows)
    # Assign deterministic 0-based well order within each plate from sample_num
    out_df = out_df.sort_values(by=["plate_num", "sample_num"]).reset_index(drop=True)
    out_df["well_order_in_plate"] = out_df.groupby("plate").cumcount().astype(int)

    log = {
        "n_sample_rows": int(len(out_df)),
        "n_unique_plates": int(_as_series(out_df, "plate").nunique()),
        "n_dmso_control_wells": int(_as_series(out_df, "is_dmso_control").sum()),
        "n_trailing_whitespace_drug_names_fixed": n_whitespace_fixed,
        "n_unparsed_drug_conc_rows": n_unparsed_conc,
    }
    return out_df, log


def _curate_drugs_and_prism(
    raw_dir: Path,
    cfg: ExperimentConfig,
    cells_df: pd.DataFrame,
    expr_df: pd.DataFrame,
    chronos_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    drug_df = pd.read_parquet(raw_dir / "tahoe100m/metadata/drug_metadata.parquet")
    prism_comp = pd.read_csv(
        raw_dir / "prism_24q2/Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv",
        low_memory=False,
    )
    prism_mat = pd.read_csv(
        raw_dir / "prism_24q2/Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv",
        low_memory=False,
    )
    prism_id_col = str(prism_mat.columns[0])
    prism_mat = prism_mat.rename(columns={prism_id_col: "prism_id"}).set_index("prism_id")
    prism_mat.index = pd.Index(prism_mat.index.astype(str).str.strip())
    prism_mat_ids = set(prism_mat.index.tolist())

    # Build normalized name -> PRISM compound lookup (preferring IDs present in data matrix)
    prism_lookup: dict[str, dict[str, Any]] = {}
    for _, prow in prism_comp.iterrows():
        pid = str(prow["IDs"]).strip()
        in_mat = pid in prism_mat_ids
        entry = {
            "prism_broad_id": pid,
            "prism_drug_name": str(prow["Drug.Name"]).strip(),
            "prism_targets": parse_targets(prow["repurposing_target"]),
            "prism_moa": str(prow["MOA"]).strip() if _is_present(prow["MOA"]) else "",
            "in_matrix": in_mat,
        }
        names_to_index = [str(prow["Drug.Name"])]
        if _is_present(prow["Synonyms"]):
            names_to_index.extend(re.split(r"[|;,]+", str(prow["Synonyms"])))
        for nm in names_to_index:
            key = _norm_drug_key(nm)
            if not key:
                continue
            existing = prism_lookup.get(key)
            if existing is None or (in_mat and not existing["in_matrix"]):
                prism_lookup[key] = entry

    seq_expr_ids = _as_series(
        _as_dataframe(cells_df[_as_series(cells_df, "in_depmap_expr")]), "depmap_id"
    ).tolist()
    seq_chronos_ids = _as_series(
        _as_dataframe(cells_df[_as_series(cells_df, "in_depmap_chronos")]), "depmap_id"
    ).tolist()
    expr_seq = _as_dataframe(expr_df.loc[seq_expr_ids])
    chronos_seq = _as_dataframe(chronos_df.loc[seq_chronos_ids])
    expr_genes = set(expr_seq.columns.tolist())
    chronos_genes = set(chronos_seq.columns.tolist())

    kcfg = cfg.target_null_audit
    rows: list[dict[str, Any]] = []
    n_rdkit_fail = 0
    discordant_examples: list[dict[str, Any]] = []

    for _, drow in drug_df.iterrows():
        drug_raw = str(drow["drug"])
        drug = drug_raw.strip()
        base_name = canonical_base_drug(drug)
        smiles = str(drow["canonical_smiles"]) if _is_present(drow["canonical_smiles"]) else None
        chem = standardize_smiles_rdkit(smiles)
        if not chem["rdkit_valid"]:
            n_rdkit_fail += 1

        parent_id = (
            chem["inchikey_conn"] if chem["inchikey_conn"] else f"NAME:{_norm_drug_key(base_name)}"
        )
        inchikey_full = str(chem["inchikey_full"])
        parent_stereo_id = make_parent_stereo_id(
            drug=drug,
            base_name=base_name,
            parent_id=parent_id,
            inchikey_full=inchikey_full,
        )
        scaffold_id = chem["murcko_scaffold"] if chem["murcko_scaffold"] else f"NOSMI:{parent_id}"

        t_targets = parse_targets(drow["targets"])

        # Match PRISM by exact normalized name first, then base salt-stripped name
        p_match = prism_lookup.get(_norm_drug_key(drug)) or prism_lookup.get(
            _norm_drug_key(base_name)
        )
        p_id = str(p_match["prism_broad_id"]) if p_match else ""
        p_targets: list[str] = list(p_match["prism_targets"]) if p_match else []
        p_moa = str(p_match["prism_moa"]) if p_match else ""
        in_prism_mat = bool(p_match and p_match["in_matrix"])

        t_set, p_set = set(t_targets), set(p_targets)
        if t_set and p_set:
            if t_set == p_set:
                concordance = "exact_agree"
            elif t_set & p_set:
                concordance = "partial_overlap"
            else:
                concordance = "discordant"
                discordant_examples.append(
                    {
                        "drug": drug,
                        "tahoe_targets": sorted(t_set),
                        "prism_targets": sorted(p_set),
                        "prism_moa": p_moa,
                    }
                )
        elif t_set and not p_set:
            concordance = "tahoe_only"
        elif p_set and not t_set:
            concordance = "prism_only"
        else:
            concordance = "neither"

        # Expression stratum on sequenced cell lines
        present_expr = [t for t in t_targets if t in expr_genes]
        if not t_targets:
            stratum = "F_unannotated"
            n_null, n_high, null_frac = 0, 0, float("nan")
        elif len(present_expr) != len(t_targets):
            stratum = "G_target_not_in_depmap"
            n_null, n_high, null_frac = 0, 0, float("nan")
        elif len(present_expr) == 1:
            vals = _as_series(expr_seq, present_expr[0]).dropna()
            n_null = int((vals <= kcfg.target_null_max_log2_tpm1).sum())
            n_high = int((vals >= kcfg.target_high_min_log2_tpm1).sum())
            null_frac = n_null / max(int(len(vals)), 1)
            if n_null >= kcfg.min_null_lines_per_drug and n_high >= kcfg.min_high_lines_per_drug:
                stratum = "A_contrastive_single"
            elif null_frac >= 0.80:
                stratum = "B_globally_null_single"
            else:
                stratum = "D_ubiquitous_or_mid_single"
        else:
            sub = _as_dataframe(expr_seq[present_expr])
            max_e = sub.max(axis=1).dropna()
            n_null = int((max_e <= kcfg.target_null_max_log2_tpm1).sum())
            n_high = int((max_e >= kcfg.target_high_min_log2_tpm1).sum())
            null_frac = n_null / max(int(len(max_e)), 1)
            stratum = (
                "C_multi_target_all_null"
                if n_null >= kcfg.min_null_lines_per_drug
                else "E_multi_target_expressed"
            )

        # Chronos genetic dependency summary across sequenced lines
        present_chr = [t for t in t_targets if t in chronos_genes]
        if present_chr:
            chr_sub = _as_dataframe(chronos_seq[present_chr])
            min_per_line = chr_sub.min(axis=1).dropna()
            med_chronos = float(min_per_line.median()) if len(min_per_line) > 0 else float("nan")
            min_chronos = float(min_per_line.min()) if len(min_per_line) > 0 else float("nan")
            n_dep_lines = int((min_per_line <= -0.5).sum())
        else:
            med_chronos, min_chronos, n_dep_lines = float("nan"), float("nan"), 0

        rows.append(
            {
                "drug": drug,
                "drug_raw": drug_raw,
                "base_drug": base_name,
                "parent_id": parent_id,
                "inchikey_full": inchikey_full,
                "parent_stereo_id": parent_stereo_id,
                "murcko_scaffold": scaffold_id,
                "parent_smiles": chem["parent_smiles"],
                "rdkit_valid": chem["rdkit_valid"],
                "tahoe_targets": ";".join(t_targets),
                "n_tahoe_targets": len(t_targets),
                "moa_broad": str(drow["moa-broad"]) if _is_present(drow["moa-broad"]) else "",
                "moa_fine": str(drow["moa-fine"]) if _is_present(drow["moa-fine"]) else "",
                "human_approved": str(drow["human-approved"])
                if _is_present(drow["human-approved"])
                else "",
                "clinical_trials": str(drow["clinical-trials"])
                if _is_present(drow["clinical-trials"])
                else "",
                "prism_broad_id": p_id,
                "in_prism_matrix": in_prism_mat,
                "prism_targets": ";".join(p_targets),
                "prism_moa": p_moa,
                "target_concordance": concordance,
                "stratum": stratum,
                "n_null_lines": n_null,
                "n_high_lines": n_high,
                "null_fraction": round(null_frac, 4) if np.isfinite(null_frac) else np.nan,
                "median_target_chronos": round(med_chronos, 4)
                if np.isfinite(med_chronos)
                else np.nan,
                "min_target_chronos": round(min_chronos, 4) if np.isfinite(min_chronos) else np.nan,
                "n_chronos_dep_lines": n_dep_lines,
            }
        )

    drugs_out = pd.DataFrame(rows)
    # Disambiguate flat-SMILES epimers (e.g. doxorubicin vs epirubicin) sharing UHFFFAOYSA InChIKey
    stereo_ids = _as_series(drugs_out, "parent_stereo_id").astype(str).tolist()
    base_names = _as_series(drugs_out, "base_drug").astype(str).tolist()
    psid_to_idxs: dict[str, list[int]] = {}
    for idx_i, psid in enumerate(stereo_ids):
        if "-UHFFFAOYSA-" in psid and ":" not in psid:
            psid_to_idxs.setdefault(psid, []).append(idx_i)
    for psid, idxs in psid_to_idxs.items():
        if len(idxs) < 2:
            continue
        uniq_bases = sorted({base_names[i] for i in idxs})
        has_unrelated = any(
            not _are_salt_related_bases(uniq_bases[i], uniq_bases[j])
            for i in range(len(uniq_bases))
            for j in range(i + 1, len(uniq_bases))
        )
        if has_unrelated:
            for i in idxs:
                stereo_ids[i] = f"{psid}:{_norm_drug_key(base_names[i])}"
    drugs_out["parent_stereo_id"] = stereo_ids

    parent_counts = _as_series(drugs_out, "parent_id").value_counts().to_dict()
    drugs_out["n_salt_forms_in_tahoe"] = [
        int(parent_counts[pid]) for pid in _as_series(drugs_out, "parent_id").tolist()
    ]

    # Build tidy PRISM viability table across matched Tahoe drugs x sequenced Tahoe cell lines
    seq_prism_cells = _as_dataframe(cells_df[_as_series(cells_df, "in_prism_24q2")])
    mid_to_cvcl = dict(
        zip(
            _as_series(seq_prism_cells, "depmap_id").tolist(),
            _as_series(seq_prism_cells, "ctx_cvcl").tolist(),
            strict=True,
        )
    )
    prism_cols = [c for c in seq_prism_cells["depmap_id"].tolist() if c in prism_mat.columns]
    matched_drugs = _as_dataframe(drugs_out[_as_series(drugs_out, "in_prism_matrix")])

    viab_rows: list[dict[str, Any]] = []
    for _, mrow in matched_drugs.iterrows():
        pid = str(mrow["prism_broad_id"])
        drug_name = str(mrow["drug"])
        parent_id = str(mrow["parent_id"])
        vals = prism_mat.loc[pid, prism_cols]
        if isinstance(vals, pd.DataFrame):
            vals = vals.iloc[0]
        for mid in prism_cols:
            v = float(vals[mid])
            if np.isfinite(v):
                viab_rows.append(
                    {
                        "drug": drug_name,
                        "parent_id": parent_id,
                        "prism_broad_id": pid,
                        "depmap_id": mid,
                        "ctx_cvcl": mid_to_cvcl[mid],
                        "prism_lfc": round(v, 5),
                        "prism_is_cytotoxic": v <= -1.0,
                    }
                )
    prism_tidy = pd.DataFrame(viab_rows)

    log = {
        "n_tahoe_drugs_total": int(len(drugs_out)),
        "n_rdkit_valid_smiles": int(_as_series(drugs_out, "rdkit_valid").sum()),
        "n_rdkit_failed_smiles": n_rdkit_fail,
        "n_unique_parent_compounds": int(_as_series(drugs_out, "parent_id").nunique()),
        "n_unique_parent_stereo_compounds": int(
            _as_series(drugs_out, "parent_stereo_id").nunique()
        ),
        "n_salt_duplicate_entries_collapsed": int(
            len(drugs_out) - _as_series(drugs_out, "parent_id").nunique()
        ),
        "n_unique_murcko_scaffolds": int(_as_series(drugs_out, "murcko_scaffold").nunique()),
        "n_matched_prism_matrix_drugs": int(_as_series(drugs_out, "in_prism_matrix").sum()),
        "n_prism_viability_drug_cell_pairs": int(len(prism_tidy)),
        "target_concordance_counts": {
            str(k): int(v)
            for k, v in _as_series(drugs_out, "target_concordance").value_counts().items()
        },
        "n_tahoe_vs_prism_target_discordances": len(discordant_examples),
        "discordant_target_examples": discordant_examples[:20],
        "stratum_counts": {
            str(k): int(v) for k, v in _as_series(drugs_out, "stratum").value_counts().items()
        },
    }
    return drugs_out, prism_tidy, log


def _curate_replogle_targets(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    screens = [
        ("K562_gwps", raw_dir / "replogle2022/K562_gwps_normalized_bulk_01.h5ad"),
        ("RPE1", raw_dir / "replogle2022/rpe1_normalized_bulk_01.h5ad"),
    ]
    rows: list[dict[str, Any]] = []
    screen_logs: dict[str, Any] = {}

    for screen_name, path in screens:
        obs_df, x_dense = _extract_anndata_obs_and_x(path)
        if "gene" in obs_df.columns:
            syms = _as_series(obs_df, "gene").astype(str).str.upper().tolist()
        else:
            syms = []
            for idx_name in obs_df.index.astype(str).tolist():
                parts = idx_name.split("_")
                sym = parts[1] if len(parts) >= 2 and parts[0].isdigit() else parts[0]
                syms.append(sym.upper())

        norms = np.linalg.norm(np.nan_to_num(x_dense, nan=0.0), axis=1)
        ad_counts = (
            _as_series(obs_df, "anderson_darling_counts").to_numpy(dtype=np.float64)
            if "anderson_darling_counts" in obs_df.columns
            else np.full(len(obs_df), np.nan)
        )
        en_pvals = (
            _as_series(obs_df, "energy_test_p_value").to_numpy(dtype=np.float64)
            if "energy_test_p_value" in obs_df.columns
            else np.full(len(obs_df), np.nan)
        )
        ncells = (
            _as_series(obs_df, "num_cells_filtered").to_numpy(dtype=np.float64)
            if "num_cells_filtered" in obs_df.columns
            else np.full(len(obs_df), np.nan)
        )

        grouped: dict[str, list[int]] = {}
        n_ntc = 0
        for i, s in enumerate(syms):
            if s in {"NON-TARGETING", "NTC", "CONTROL", "NAN", ""}:
                n_ntc += 1
                continue
            grouped.setdefault(s, []).append(i)

        n_active = 0
        for target, idxs in sorted(grouped.items()):
            ad_max = (
                float(np.nanmax(ad_counts[idxs]))
                if np.any(np.isfinite(ad_counts[idxs]))
                else np.nan
            )
            p_min = (
                float(np.nanmin(en_pvals[idxs])) if np.any(np.isfinite(en_pvals[idxs])) else np.nan
            )
            cells_sum = (
                float(np.nansum(ncells[idxs])) if np.any(np.isfinite(ncells[idxs])) else np.nan
            )
            norm_mean = float(np.mean(norms[idxs]))
            is_active = (
                np.isfinite(ad_max) and np.isfinite(p_min) and ad_max >= 10.0 and p_min < 0.01
            )
            if is_active:
                n_active += 1
            rows.append(
                {
                    "screen": screen_name,
                    "target": target,
                    "n_perturbations": len(idxs),
                    "num_cells_filtered": round(cells_sum, 1) if np.isfinite(cells_sum) else np.nan,
                    "anderson_darling_max": round(ad_max, 1) if np.isfinite(ad_max) else np.nan,
                    "energy_test_p_min": float(p_min) if np.isfinite(p_min) else np.nan,
                    "mean_l2_norm": round(norm_mean, 4),
                    "is_crispri_active": is_active,
                }
            )

        screen_logs[screen_name] = {
            "n_obs_rows": int(len(obs_df)),
            "n_genes_readout": int(x_dense.shape[1]),
            "n_ntc_excluded": n_ntc,
            "n_unique_targets": len(grouped),
            "n_crispri_active_targets": n_active,
        }

    return pd.DataFrame(rows), screen_logs


def run_curation(cfg: ExperimentConfig) -> dict[str, Any]:
    """Build all canonical parquet tables and write curation_exclusion_log.json."""
    raw_dir = cfg.paths.raw_dir
    proc_dir = cfg.paths.processed_dir
    out_dir = cfg.paths.results_dir / "curation"
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    expr_df, expr_stats = load_depmap_expression(
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    )
    chronos_df, chronos_stats = load_depmap_expression(raw_dir / "depmap/CRISPRGeneEffect.csv")

    prism_header = pd.read_csv(
        raw_dir / "prism_24q2/Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv",
        nrows=1,
    )
    prism_models = {str(c).strip() for c in prism_header.columns[1:].tolist()}

    cells_df, cell_log = _curate_cell_lines(
        raw_dir=raw_dir,
        expr_models=set(expr_df.index.tolist()),
        chronos_models=set(chronos_df.index.tolist()),
        prism_models=prism_models,
    )
    samples_df, sample_log = _curate_samples(raw_dir)
    drugs_df, prism_tidy_df, drug_log = _curate_drugs_and_prism(
        raw_dir=raw_dir,
        cfg=cfg,
        cells_df=cells_df,
        expr_df=expr_df,
        chronos_df=chronos_df,
    )
    replogle_df, replogle_log = _curate_replogle_targets(raw_dir)

    cells_df.to_parquet(proc_dir / "cell_lines_canonical.parquet", index=False)
    samples_df.to_parquet(proc_dir / "samples_canonical.parquet", index=False)
    drugs_df.to_parquet(proc_dir / "drugs_canonical.parquet", index=False)
    prism_tidy_df.to_parquet(proc_dir / "prism_tahoe_viability.parquet", index=False)
    replogle_df.to_parquet(proc_dir / "replogle_targets_canonical.parquet", index=False)

    audit_log: dict[str, Any] = {
        "depmap_expression_stats": expr_stats,
        "depmap_chronos_stats": chronos_stats,
        "cell_lines": cell_log,
        "samples": sample_log,
        "drugs_and_prism": drug_log,
        "replogle_screens": replogle_log,
    }
    (out_dir / "curation_exclusion_log.json").write_text(
        json.dumps(_sanitize_json(audit_log), indent=2, allow_nan=False), encoding="utf-8"
    )
    return audit_log
