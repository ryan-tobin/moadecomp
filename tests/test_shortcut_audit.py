"""Unit tests for Morgan fingerprints, profile Pearson r, and PDS."""

from __future__ import annotations

import numpy as np

from moadecomp.eval.shortcut_audit import (
    _evaluate_drug_split_shortcut,
    perturbation_discrimination_scores,
    profile_pearson_rows,
    smiles_to_morgan_fp,
)


def test_within_fold_pds_shuffled_calibrates_at_chance() -> None:
    rng = np.random.default_rng(99)
    n_drugs, n_feat, n_genes = 100, 32, 80
    x = rng.normal(size=(n_drugs, n_feat)).astype(np.float32)
    # Shared low-rank structure + drug noise, with shuffled labels
    latent = rng.normal(size=(n_drugs, 5))
    loadings = rng.normal(size=(5, n_genes))
    y = latent @ loadings + 0.5 * rng.normal(size=(n_drugs, n_genes))
    folds = np.arange(n_drugs, dtype=np.int32) % 5
    has_null = np.ones(n_drugs, dtype=bool)
    res = _evaluate_drug_split_shortcut(
        x_fp=x[rng.permutation(n_drugs)],
        y_consensus=y,
        y_null_only=y,
        has_null_mask=has_null,
        folds=folds,
        null_k=5,
        ridge_alpha=10.0,
        n_boot=50,
        seed=42,
    )
    for key in ("raw", "GlobalMeanSub", "TargetNull_k5", "AllDrugs_SVD_k5"):
        pds = float(res["matched_rank_baselines"][key]["within_fold_pds"])
        assert 0.42 <= pds <= 0.58, f"Shuffled within-fold PDS for {key} out of chance: {pds}"


def test_smiles_to_morgan_fp_valid_and_invalid() -> None:
    fps = smiles_to_morgan_fp(["CCO", "c1ccccc1", "not_valid"])
    assert fps.shape == (3, 1024)
    assert float(fps[0].sum()) > 0.0
    assert float(fps[1].sum()) > 0.0
    assert float(fps[2].sum()) == 0.0


def test_pds_and_profile_pearson_exact_recovery() -> None:
    rng = np.random.default_rng(7)
    y = rng.normal(size=(25, 100))
    r = profile_pearson_rows(y, y)
    pds = perturbation_discrimination_scores(y, y)
    assert np.allclose(r, 1.0, atol=1e-6)
    assert np.allclose(pds, 1.0, atol=1e-6)
