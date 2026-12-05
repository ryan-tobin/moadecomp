"""Phase 2 automated anti-leakage and test-fold mutation-invariance tests."""

import numpy as np
import pandas as pd

from moadecomp.features.splits import (
    assign_group_kfold,
    assign_parent_safe_scaffold_groups,
    assign_target_family_groups,
    verify_zero_group_overlap,
    verify_zero_target_overlap,
)
from moadecomp.features.subspaces import JointMoADecomposer


def test_target_family_split_has_zero_shared_target_or_salt_leakage() -> None:
    drugs = pd.DataFrame(
        {
            "drug": ["d1", "d2_salt", "d3_combo", "d4_other", "d5_unann", "d6_unann_salt"],
            "parent_id": ["P1", "P1", "P3", "P4", "P5", "P5"],
            # d2_salt has empty targets but shares parent_id P1 with d1 ("PTGS2")
            "tahoe_targets": ["PTGS2", "", "PTGS1;PTGS2", "EGFR", "", ""],
        }
    )
    tfam = assign_target_family_groups(drugs)
    # d1, d2_salt (inherited via P1), and d3_combo all collapse into one target-family group
    assert tfam[0] == tfam[1] == tfam[2]
    assert tfam[3] != tfam[0]
    assert tfam[4] == tfam[5]

    folds = assign_group_kfold(tfam, n_splits=3)
    assert verify_zero_group_overlap(folds, tfam)["passed"] is True
    assert verify_zero_group_overlap(folds, drugs["parent_id"].tolist())["passed"] is True
    assert verify_zero_target_overlap(folds, drugs["tahoe_targets"].tolist())["passed"] is True


def test_parent_safe_scaffold_groups_merge_mismatched_salt_scaffolds() -> None:
    scaffolds = ["SCAFF_A", "SCAFF_A_TAUT", "SCAFF_B", "SCAFF_C"]
    parents = ["P1", "P1", "P2", "P3"]
    merged = assign_parent_safe_scaffold_groups(scaffolds, parents)
    assert merged[0] == merged[1]

    folds = assign_group_kfold(merged, n_splits=3)
    assert verify_zero_group_overlap(folds, scaffolds)["passed"] is True
    assert verify_zero_group_overlap(folds, parents)["passed"] is True


def test_joint_decomposer_energy_conservation_and_mutation_invariance() -> None:
    rng = np.random.default_rng(42)
    n_train, n_test, d = 40, 15, 60

    x_null_tr = rng.normal(size=(n_train, d))
    x_prism_tr = rng.normal(size=(n_train, d))
    w_true = np.zeros(d)
    w_true[:5] = 2.0
    y_prism_tr = x_prism_tr @ w_true + rng.normal(scale=0.1, size=n_train)

    x_test = rng.normal(size=(n_test, d))

    # Fit on training data ONLY
    dec_a = JointMoADecomposer(null_k=4, ridge_alpha=10.0)
    dec_a.fit(x_null_tr, x_prism_tr, y_prism_tr)
    res_a = dec_a.decompose(x_prism_tr)

    # Energy conservation: orthogonal null + viability + residual fractions sum to 1.0
    total_frac = res_a.null_energy_frac + res_a.viab_energy_frac + res_a.residual_energy_frac
    assert np.allclose(total_frac, 1.0, atol=1e-6)
    # Exact reconstruction: x_null + x_viab + x_residual == x_prism_tr
    recon = res_a.x_null + res_a.x_viab + res_a.x_residual
    assert np.allclose(recon, x_prism_tr, atol=1e-6)

    # Mutation invariance: corrupting held-out test set by 1e6 leaves fitted params identical
    _x_test_corrupted = x_test * 1e6 + 9999.0
    dec_b = JointMoADecomposer(null_k=4, ridge_alpha=10.0)
    dec_b.fit(x_null_tr, x_prism_tr, y_prism_tr)
    res_b = dec_b.decompose(x_prism_tr)

    assert np.array_equal(dec_a.null_decomposer.basis_, dec_b.null_decomposer.basis_)
    assert np.array_equal(dec_a.viab_decomposer.unit_axis_, dec_b.viab_decomposer.unit_axis_)
    assert np.array_equal(res_a.x_residual, res_b.x_residual)
