"""Unit tests for target-null audit parsing, cosine similarity, and SVD subspace summary."""

from __future__ import annotations

import numpy as np

from moadecomp.eval.target_null_audit import (
    cosine_similarity_vec,
    parse_pert_key,
    summarize_subspace_svd,
)


def test_parse_pert_key() -> None:
    assert parse_pert_key("(R)-Verapamil (hydrochloride)_0.05uM") == (
        "(R)-Verapamil (hydrochloride)",
        0.05,
    )
    assert parse_pert_key("Erlotinib_5.0uM") == ("Erlotinib", 5.0)
    assert parse_pert_key("DMSO_TF") == ("DMSO_TF", None)


def test_cosine_similarity_handles_nans() -> None:
    a = np.array([1.0, 2.0, np.nan] * 30, dtype=np.float32)
    b = np.array([2.0, 4.0, 9.0] * 30, dtype=np.float32)
    assert abs(cosine_similarity_vec(a, b) - 1.0) < 1e-6


def test_summarize_subspace_svd_recovers_rank1_signal() -> None:
    rng = np.random.default_rng(42)
    n_drugs, n_genes = 20, 100
    scores = rng.normal(size=(n_drugs, 1))
    loadings = np.zeros((1, n_genes))
    loadings[0, :5] = 5.0
    loadings[0, -5:] = -5.0
    mat = scores @ loadings + rng.normal(scale=0.05, size=(n_drugs, n_genes))
    genes = [f"G{i}" for i in range(n_genes)]

    res = summarize_subspace_svd(mat, genes, top_k_genes=5)
    assert res["pc1_var_frac"] > 0.95
    assert set(res["pc1_top_genes"]["pos"]) == {"G0", "G1", "G2", "G3", "G4"} or set(
        res["pc1_top_genes"]["neg"]
    ) == {"G0", "G1", "G2", "G3", "G4"}
