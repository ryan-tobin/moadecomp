"""Unit tests for Phase 3C Morgan fingerprints, profile Pearson r, and PDS."""

from __future__ import annotations

import numpy as np

from moadecomp.eval.phase3_shortcut_audit import (
    perturbation_discrimination_scores,
    profile_pearson_rows,
    smiles_to_morgan_fp,
)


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
