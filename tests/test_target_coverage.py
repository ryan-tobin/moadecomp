"""Unit tests for target parsing, DepMap normalization, and target-null coverage math."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from moadecomp.eval.target_coverage import (
    evaluate_drug_coverage,
    load_depmap_expression,
    normalize_depmap_gene_col,
    parse_targets,
)


def test_parse_targets_variants() -> None:
    assert parse_targets("['EGFR']") == ["EGFR"]
    assert parse_targets("['EGFR', 'ERBB2']") == ["EGFR", "ERBB2"]
    assert parse_targets("kras, braf; kras") == ["KRAS", "BRAF"]
    assert parse_targets(["MET", "met"]) == ["MET"]
    assert parse_targets("None") == []
    assert parse_targets(None) == []
    assert parse_targets(float("nan")) == []


def test_normalize_depmap_gene_col() -> None:
    assert normalize_depmap_gene_col("EGFR (1956)") == "EGFR"
    assert normalize_depmap_gene_col("tp53") == "TP53"


def test_load_depmap_expression_handles_entrez_headers(tmp_path: Path) -> None:
    csv_path = tmp_path / "expr.csv"
    df = pd.DataFrame(
        {
            "Unnamed: 0": ["ACH-000001", "ACH-000002"],
            "EGFR (1956)": [0.2, 5.4],
            "MET (4233)": [4.8, 0.1],
        }
    )
    df.to_csv(csv_path, index=False)

    loaded, stats = load_depmap_expression(csv_path)
    assert list(loaded.index) == ["ACH-000001", "ACH-000002"]
    assert list(loaded.columns) == ["EGFR", "MET"]
    assert stats["n_depmap_models"] == 2
    assert stats["n_duplicate_symbols_dropped"] == 0


def test_evaluate_drug_coverage_counts_and_exclusions() -> None:
    expr = pd.DataFrame(
        {
            "EGFR": [0.0, 0.2, 0.5, 0.9, 1.0, 4.0, 4.5, 5.1, 6.0, 6.2],
            "UBIQ": [5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9],
        },
        index=pd.Index([f"ACH-{i:06d}" for i in range(10)]),
    )
    drugs = pd.DataFrame(
        {
            "drug": ["d_pass", "d_ubiq", "d_multi", "d_none", "d_missing"],
            "targets": ["['EGFR']", "UBIQ", "['EGFR', 'UBIQ']", None, "FAKEGENE"],
        }
    )

    out_df, counts = evaluate_drug_coverage(
        drug_df=drugs,
        expr_subset=expr,
        drug_col="drug",
        target_col="targets",
        null_max=1.0,
        high_min=4.0,
        min_null=5,
        min_high=5,
    )
    assert counts["n_unique_drugs"] == 5
    assert counts["n_drugs_no_target_annotation"] == 1
    assert counts["n_drugs_multi_target"] == 1
    assert counts["n_drugs_single_target"] == 3
    assert counts["n_single_target_missing_from_depmap_expr"] == 1
    assert counts["n_single_target_in_depmap_expr"] == 2
    assert counts["n_qualifying_drugs"] == 1
    assert out_df.loc[0, "drug"] == "d_pass"
    assert bool(out_df.loc[0, "qualifies_coverage"]) is True