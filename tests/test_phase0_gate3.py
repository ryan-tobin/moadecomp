"""Unit tests for Phase 0C leave-target-out subspace projection and paired bootstrap."""

from __future__ import annotations

import numpy as np

from moadecomp.eval.phase0_gate3 import (
    fit_subspace_basis,
    orthogonal_project_out,
    paired_bootstrap_diff,
)


def test_orthogonal_project_out_removes_nuisance_direction() -> None:
    rng = np.random.default_rng(7)
    d = 50
    nuisance = np.zeros(d)
    nuisance[:5] = 1.0
    nuisance /= np.linalg.norm(nuisance)

    true_sig = np.zeros(d)
    true_sig[10:15] = 1.0
    true_sig /= np.linalg.norm(true_sig)

    profiles = rng.normal(size=(20, 1)) @ nuisance[None, :] + rng.normal(scale=1e-4, size=(20, d))
    basis = fit_subspace_basis(profiles, k=1)

    mixed = 4.0 * nuisance + 1.0 * true_sig
    cleaned = orthogonal_project_out(mixed, basis)
    assert abs(float(np.dot(cleaned, nuisance))) < 1e-3
    assert abs(float(np.dot(cleaned, true_sig)) - 1.0) < 1e-3


def test_paired_bootstrap_detects_clear_lift() -> None:
    a = np.array([0.90, 0.88, 0.92, 0.85, 0.91, 0.87, 0.93, 0.89])
    b = np.array([0.60, 0.62, 0.58, 0.65, 0.61, 0.59, 0.64, 0.60])
    res = paired_bootstrap_diff(a, b, n_resamples=1000, seed=42)
    assert res["mean_diff"] > 0.25
    assert res["ci95_lo"] > 0.20
    assert res["p_two_sided"] < 0.01
