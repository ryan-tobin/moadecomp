"""Unit tests for Phase 0B 3-stratum target-null classification on sequenced cell lines."""

from __future__ import annotations

import pandas as pd

from moadecomp.data.phase0_pie import audit_sequenced_strata


def test_audit_sequenced_strata_classifies_abc() -> None:
    expr = pd.DataFrame(
        {
            "EGFR": [0.0, 0.2, 0.4, 0.5, 0.9, 4.2, 4.5, 5.0, 5.5, 6.0],
            "BTK": [0.0, 0.1, 0.0, 0.2, 0.3, 0.1, 0.4, 0.5, 0.8, 1.5],
            "RET": [0.0, 0.1, 0.2, 0.1, 0.4, 0.2, 0.5, 4.5, 5.0, 5.5],
            "TOP2A": [5.5, 5.8, 6.0, 6.1, 5.9, 6.2, 6.3, 6.0, 5.7, 6.4],
        },
        index=pd.Index([f"ACH-{i:06d}" for i in range(10)]),
    )
    drugs = pd.DataFrame(
        {
            "drug": ["d_contrast", "d_global_null", "d_multi_null", "d_ubiq"],
            "targets": ["['EGFR']", "['BTK']", "['BTK', 'RET']", "['TOP2A']"],
        }
    )

    out_df, counts = audit_sequenced_strata(
        drug_df=drugs,
        expr_sequenced=expr,
        null_max=1.0,
        high_min=4.0,
        min_null=5,
        min_high=5,
        global_null_min_frac=0.80,
    )

    assert counts["stratum_a_contrastive_single_target"] == 1
    assert counts["stratum_a_unique_targets"] == 1
    assert counts["stratum_b_globally_null_single_target"] == 1
    assert counts["stratum_b_unique_targets"] == 1
    assert counts["stratum_c_multi_target_all_null"] == 1
    assert counts["ubiquitous_single_target"] == 1
    strata_by_drug = dict(zip(out_df["drug"].tolist(), out_df["stratum"].tolist(), strict=True))
    assert strata_by_drug["d_contrast"] == "A_contrastive_single"
    assert strata_by_drug["d_global_null"] == "B_globally_null_single"
    assert strata_by_drug["d_multi_null"] == "C_multi_target_all_null"
