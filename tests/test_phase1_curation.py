"""Unit tests for Phase 1B RDKit parent standardization and scaffold grouping."""

from __future__ import annotations

from moadecomp.data.curate_phase1 import standardize_smiles_rdkit


def test_rdkit_collapses_salt_forms_to_same_parent_and_scaffold() -> None:
    # Imiquimod free base vs hydrochloride salt
    base = standardize_smiles_rdkit("CC(C)Cn1cnc2c(N)nc3ccccc3c21")
    hcl = standardize_smiles_rdkit("CC(C)Cn1cnc2c(N)nc3ccccc3c21.Cl")

    assert base["rdkit_valid"] is True
    assert hcl["rdkit_valid"] is True
    assert base["inchikey_conn"] == hcl["inchikey_conn"]
    assert base["murcko_scaffold"] == hcl["murcko_scaffold"]
    assert len(base["inchikey_conn"]) == 14


def test_rdkit_handles_acyclic_and_invalid_smiles() -> None:
    acyclic = standardize_smiles_rdkit("CCCC(=O)O")
    assert acyclic["rdkit_valid"] is True
    assert acyclic["murcko_scaffold"].startswith("ACYCLIC:")

    invalid = standardize_smiles_rdkit("not_a_smiles!!!")
    assert invalid["rdkit_valid"] is False
    assert invalid["inchikey_conn"] == ""
