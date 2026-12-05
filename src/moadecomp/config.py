"""Configuration schemas and loaders for moadecomp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")


class Phase0KillTestConfig(BaseModel):
    target_null_max_log2_tpm1: float = Field(default=1.0, ge=0.0)
    target_high_min_log2_tpm1: float = Field(default=4.0, gt=0.0)
    min_null_lines_per_drug: int = Field(default=5, ge=2)
    min_high_lines_per_drug: int = Field(default=5, ge=2)
    min_qualifying_single_target_drugs: int = Field(default=40, ge=1)
    min_target_null_persistent_fraction: float = Field(default=0.25, gt=0.0, lt=1.0)
    min_cross_well_replicate_cosine: float = Field(default=0.25, ge=-1.0, le=1.0)
    bootstrap_resamples: int = Field(default=2000, ge=100)

    @model_validator(mode="after")
    def _check_expression_gap(self) -> Phase0KillTestConfig:
        if self.target_high_min_log2_tpm1 <= self.target_null_max_log2_tpm1:
            raise ValueError(
                "target_high_min_log2_tpm1 must be strictly greater than target_null_max_log2_tpm1"
            )
        return self


class SplitsConfig(BaseModel):
    enforce_well_grouping: bool = True
    primary_axes: list[str] = Field(
        default_factory=lambda: ["well_group", "murcko_scaffold", "target_family", "cell_line"]
    )
    n_folds: int = Field(default=5, ge=2)


class ExperimentConfig(BaseModel):
    seed: int = 42
    multi_seeds: list[int] = Field(default_factory=lambda: [42, 137, 2026])
    paths: PathsConfig = Field(default_factory=PathsConfig)
    phase0_kill_test: Phase0KillTestConfig = Field(default_factory=Phase0KillTestConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)


class DataSourceEntry(BaseModel):
    provider: str
    license: str
    phase: int = Field(ge=0, le=7)
    sha256: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    files: list[str] | None = None
    path_prefix: str | None = None
    release: str | None = None
    filename: str | None = None
    study: str | None = None
    url: str | None = None


class DataManifest(BaseModel):
    manifest_version: str
    project: str
    sources: dict[str, DataSourceEntry]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return payload


def load_experiment_config(
    path: Path = Path("configs/experiment_default.yaml"),
) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_load_yaml(path))


def load_data_manifest(path: Path = Path("configs/data_manifest.yaml")) -> DataManifest:
    return DataManifest.model_validate(_load_yaml(path))