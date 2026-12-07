"""Unit tests for RDKit parent standardization and scaffold grouping."""

from __future__ import annotations

from moadecomp.data.curate import make_parent_stereo_id, standardize_smiles_rdkit


def test_rdkit_collapses_salt_forms_to_same_parent_and_scaffold() -> None:
    # Imiquimod free base vs hydrochloride salt
    base = standardize_smiles_rdkit("CC(C)Cn1cnc2c(N)nc3ccccc3c21")
    hcl = standardize_smiles_rdkit("CC(C)Cn1cnc2c(N)nc3ccccc3c21.Cl")

    assert base["rdkit_valid"] is True
    assert hcl["rdkit_valid"] is True
    assert base["inchikey_conn"] == hcl["inchikey_conn"]
    assert base["inchikey_full"] == hcl["inchikey_full"]
    assert base["murcko_scaffold"] == hcl["murcko_scaffold"]
    assert len(base["inchikey_conn"]) == 14
    assert len(base["inchikey_full"]) == 27


def test_parent_stereo_id_distinguishes_crizotinib_enantiomers() -> None:
    # Chiral SMILES: (R)-Crizotinib vs (S)-Crizotinib share 14-char parent_id, differ in 27-char
    r_chiral = standardize_smiles_rdkit(
        "C[C@H](Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl"
    )
    s_chiral = standardize_smiles_rdkit(
        "C[C@@H](Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl"
    )
    assert r_chiral["inchikey_conn"] == s_chiral["inchikey_conn"]
    assert r_chiral["inchikey_full"] != s_chiral["inchikey_full"]

    # Flat Tahoe SMILES: crizotinib + HCl salt collapse, while (S)-Crizotinib stays distinct
    flat = standardize_smiles_rdkit("CC(Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl")
    flat_hcl = standardize_smiles_rdkit("CC(Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl.Cl")
    ps_criz = make_parent_stereo_id(
        "crizotinib", "crizotinib", flat["inchikey_conn"], flat["inchikey_full"]
    )
    ps_hcl = make_parent_stereo_id(
        "Crizotinib (hydrochloride)",
        "crizotinib",
        flat_hcl["inchikey_conn"],
        flat_hcl["inchikey_full"],
    )
    ps_s = make_parent_stereo_id(
        "(S)-Crizotinib", "(s)-crizotinib", flat["inchikey_conn"], flat["inchikey_full"]
    )
    assert ps_criz == ps_hcl
    assert ps_s != ps_criz


def test_rdkit_handles_acyclic_and_invalid_smiles() -> None:
    acyclic = standardize_smiles_rdkit("CCCC(=O)O")
    assert acyclic["rdkit_valid"] is True
    assert acyclic["murcko_scaffold"].startswith("ACYCLIC:")

    invalid = standardize_smiles_rdkit("not_a_smiles!!!")
    assert invalid["rdkit_valid"] is False
    assert invalid["inchikey_conn"] == ""
