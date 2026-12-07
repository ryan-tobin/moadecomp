"""Unit tests for out-of-fold PRISM viability evaluator and cluster bootstrap."""

from __future__ import annotations

import numpy as np

from moadecomp.eval.prism_deconv import (
    _oof_prism_viability_by_fold,
    evaluate_viability_predictions,
)
from moadecomp.features.subspaces import PrismViabilityDecomposer


def test_prism_decomposer_drug_grouped_inner_cv() -> None:
    rng = np.random.default_rng(123)
    n, d = 100, 15
    x = rng.normal(size=(n, d))
    w = np.zeros(d)
    w[:3] = -1.2
    y = x @ w + rng.normal(scale=0.25, size=n)
    groups = [f"DRUG_{i // 5}" for i in range(n)]

    dec = PrismViabilityDecomposer(ridge_alpha=None, alphas=(1.0, 10.0, 100.0), seed=42)
    dec.fit(x, y, drug_groups=groups)
    assert dec.used_drug_grouped_inner_cv_ is True
    assert np.isfinite(dec.selected_alpha_)
    assert dec.selected_alpha_ in {1.0, 10.0, 100.0}


def test_oof_viability_and_cluster_bootstrap() -> None:
    rng = np.random.default_rng(42)
    n, d = 120, 20
    x = rng.normal(size=(n, d))
    w = np.zeros(d)
    w[:4] = -1.5
    y = x @ w + rng.normal(scale=0.3, size=n)
    clusters = [f"P{i // 4}" for i in range(n)]
    folds = np.array([(i // 4) % 5 for i in range(n)], dtype=np.int32)

    oof = _oof_prism_viability_by_fold(x, y, folds=folds, ridge_alpha=10.0)
    res = evaluate_viability_predictions(
        y_true=y,
        y_pred=oof,
        cluster_ids=clusters,
        cytotoxic_thresh=-1.0,
        n_boot=200,
        seed=42,
    )
    assert res["n_pairs"] == n
    assert res["n_clusters"] == 30
    assert res["pearson_r"] > 0.85
    assert res["cytotoxic_auroc"] is not None
    assert res["cytotoxic_auroc"] > 0.90
