"""Smoke tests for moadecomp repository scaffold and configuration schemas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from moadecomp import __version__
from moadecomp.cli import app
from moadecomp.config import TargetNullAuditConfig, load_data_manifest, load_experiment_config
from moadecomp.eval.plate_control_audit import _sanitize_json

runner = CliRunner()


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_default_configs_load() -> None:
    exp = load_experiment_config(Path("configs/experiment_default.yaml"))
    manifest = load_data_manifest(Path("configs/data_manifest.yaml"))
    assert exp.splits.enforce_plate_triplet_grouping is True
    assert exp.splits.primary_axes == [
        "murcko_scaffold",
        "target_family",
        "plate_batch",
        "cell_line",
        "organ",
    ]
    assert "tahoe100m_metadata" in manifest.sources


def test_strict_json_sanitization_blocks_nan() -> None:
    dirty = {"ok": np.float64(1.5), "bad_nan": float("nan"), "bad_inf": float("inf")}
    clean = _sanitize_json(dirty)
    raw = json.dumps(clean, allow_nan=False)
    parsed = json.loads(raw)
    assert parsed == {"ok": 1.5, "bad_nan": None, "bad_inf": None}


def test_invalid_expression_thresholds_rejected() -> None:
    with pytest.raises(ValueError, match="strictly greater"):
        TargetNullAuditConfig(target_null_max_log2_tpm1=4.0, target_high_min_log2_tpm1=2.0)


def test_cli_verify_config() -> None:
    result = runner.invoke(app, ["verify-config"])
    assert result.exit_code == 0
    assert "Config valid." in result.stdout