"""Strict anti-leakage split generators and cross-fold integrity audits."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json
from moadecomp.eval.target_coverage import parse_targets


def _is_present(val: object) -> bool:
    res = pd.notna(val)
    return bool(res) if isinstance(res, bool | np.bool_) else bool(np.all(res))


class _UnionFind:
    """Deterministic union-find for target-gene connected components."""

    def __init__(self, items: list[str]) -> None:
        self._parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        curr = x
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Deterministic lexicographic canonical root
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def assign_target_family_groups(drugs_df: pd.DataFrame) -> list[str]:
    """Group drugs into connected components sharing any annotated protein target."""
    drug_names = _as_series(drugs_df, "drug").astype(str).tolist()
    parent_ids = _as_series(drugs_df, "parent_id").astype(str).tolist()
    raw_targets = _as_series(drugs_df, "tahoe_targets").tolist()

    target_lists = [parse_targets(t) if _is_present(t) else [] for t in raw_targets]
    all_targets = sorted({g for tlist in target_lists for g in tlist})
    uf = _UnionFind(all_targets)

    # Link all targets co-occurring on the same drug, plus link same parent_id entries
    parent_to_targets: dict[str, set[str]] = defaultdict(set)
    for pid, tlist in zip(parent_ids, target_lists, strict=True):
        if len(tlist) >= 2:
            for t in tlist[1:]:
                uf.union(tlist[0], t)
        for t in tlist:
            parent_to_targets[pid].add(t)

    for tset in parent_to_targets.values():
        tsorted = sorted(tset)
        for t in tsorted[1:]:
            uf.union(tsorted[0], t)

    groups: list[str] = []
    for _drug, pid, tlist in zip(drug_names, parent_ids, target_lists, strict=True):
        inherited = tlist if tlist else sorted(parent_to_targets.get(pid, set()))
        if inherited:
            groups.append(f"TFAM:{uf.find(inherited[0])}")
        else:
            groups.append(f"UNANN:{pid}")
    return groups


def assign_parent_safe_scaffold_groups(
    scaffolds: list[str],
    parents: list[str],
) -> list[str]:
    """Union Murcko scaffolds that share a parent_id so zero salt/isomer forms split."""
    uf = _UnionFind(sorted(set(scaffolds)))
    parent_to_scaffs: dict[str, set[str]] = defaultdict(set)
    for sc, pid in zip(scaffolds, parents, strict=True):
        parent_to_scaffs[pid].add(sc)
    for sc_set in parent_to_scaffs.values():
        ordered = sorted(sc_set)
        for sc in ordered[1:]:
            uf.union(ordered[0], sc)
    return [uf.find(sc) for sc in scaffolds]


def assign_group_kfold(groups: list[str], n_splits: int) -> np.ndarray:
    """Assign deterministic GroupKFold test-fold indices (0..k-1) for arbitrary group labels."""
    n_items = len(groups)
    n_unique = len(set(groups))
    k_eff = min(n_splits, n_unique)
    if k_eff < 2:
        raise ValueError(f"Need at least 2 unique groups for GroupKFold, got {n_unique}")

    gkf = GroupKFold(n_splits=k_eff)
    folds = np.full(n_items, -1, dtype=np.int32)
    dummy_x = np.zeros((n_items, 1), dtype=np.float32)
    for fold_idx, (_, test_idx) in enumerate(gkf.split(dummy_x, groups=groups)):
        folds[test_idx] = fold_idx
    return folds


def assign_primary_plate_batches(
    drugs_df: pd.DataFrame,
    samples_df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Map each drug to its primary plate triplet batch and full sorted plate list."""
    drug_to_plates: dict[str, set[str]] = defaultdict(set)
    drug_to_batches: dict[str, list[int]] = defaultdict(list)

    valid_samples = _as_dataframe(samples_df[~_as_series(samples_df, "is_dmso_control")])
    for d, plate, batch in zip(
        _as_series(valid_samples, "drug").astype(str).tolist(),
        _as_series(valid_samples, "plate").astype(str).tolist(),
        _as_series(valid_samples, "plate_triplet_batch").astype(int).tolist(),
        strict=True,
    ):
        drug_to_plates[d].add(plate)
        if batch > 0:
            drug_to_batches[d].append(batch)

    primary_batches: list[str] = []
    plate_lists: list[str] = []
    for d in _as_series(drugs_df, "drug").astype(str).tolist():
        plates = sorted(drug_to_plates.get(d, set()))
        plate_lists.append(";".join(plates))
        batches = drug_to_batches.get(d, [])
        if batches:
            # Deterministic mode (tie-broken by smallest batch ID)
            counts: dict[int, int] = defaultdict(int)
            for b in batches:
                counts[b] += 1
            best_batch = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            primary_batches.append(f"BATCH_{best_batch}")
        else:
            primary_batches.append("BATCH_UNKNOWN")
    return primary_batches, plate_lists


def verify_zero_group_overlap(folds: np.ndarray, groups: list[str]) -> dict[str, Any]:
    """Assert every group label appears in strictly one fold."""
    group_to_folds: dict[str, set[int]] = defaultdict(set)
    for f, g in zip(folds.tolist(), groups, strict=True):
        group_to_folds[str(g)].add(int(f))
    leaked = {g: sorted(fs) for g, fs in group_to_folds.items() if len(fs) > 1}
    fold_sizes = {int(f): int((folds == f).sum()) for f in sorted(set(folds.tolist()))}
    return {
        "n_unique_groups": len(group_to_folds),
        "n_leaked_groups": len(leaked),
        "passed": len(leaked) == 0,
        "fold_sizes": fold_sizes,
    }


def verify_zero_target_overlap(folds: np.ndarray, target_strings: list[str]) -> dict[str, Any]:
    """Assert zero individual protein target symbols span across train/test folds."""
    target_to_folds: dict[str, set[int]] = defaultdict(set)
    for f, t_str in zip(folds.tolist(), target_strings, strict=True):
        for t in parse_targets(t_str):
            target_to_folds[t].add(int(f))
    leaked = {t: sorted(fs) for t, fs in target_to_folds.items() if len(fs) > 1}
    return {
        "n_unique_targets": len(target_to_folds),
        "n_leaked_targets": len(leaked),
        "passed": len(leaked) == 0,
    }


def build_strict_splits(cfg: ExperimentConfig) -> dict[str, Any]:
    """Generate and audit all strict anti-leakage splits for drugs and cell lines."""
    proc_dir = cfg.paths.processed_dir
    out_dir = cfg.paths.results_dir / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    drugs_df = pd.read_parquet(proc_dir / "drugs_canonical.parquet")
    cells_df = pd.read_parquet(proc_dir / "cell_lines_canonical.parquet")
    samples_df = pd.read_parquet(proc_dir / "samples_canonical.parquet")

    n_folds = cfg.splits.n_folds

    # 1. Drug-level strict anti-leakage groups & folds
    scaffolds = _as_series(drugs_df, "murcko_scaffold").astype(str).tolist()
    parents = _as_series(drugs_df, "parent_id").astype(str).tolist()
    tfam_groups = assign_target_family_groups(drugs_df)
    plate_batches, plate_lists = assign_primary_plate_batches(drugs_df, samples_df)

    # Collapse plate_batches by parent_id so salt duplicates cannot split across plate folds
    parent_to_batch: dict[str, str] = {}
    for pid, pb in zip(parents, plate_batches, strict=True):
        if pid not in parent_to_batch or (
            parent_to_batch[pid] == "BATCH_UNKNOWN" and pb != "BATCH_UNKNOWN"
        ):
            parent_to_batch[pid] = pb
    plate_batches_safe = [parent_to_batch[pid] for pid in parents]

    scaffold_groups = assign_parent_safe_scaffold_groups(scaffolds, parents)

    fold_scaffold = assign_group_kfold(scaffold_groups, n_splits=n_folds)
    fold_tfam = assign_group_kfold(tfam_groups, n_splits=n_folds)
    fold_plate_batch = assign_group_kfold(plate_batches_safe, n_splits=n_folds)

    # Naive random split stored ONLY for leakage-inflation audit
    rng = np.random.default_rng(cfg.seed)
    fold_naive_random = (rng.permutation(len(drugs_df)) % n_folds).astype(np.int32)

    splits_drugs = pd.DataFrame(
        {
            "drug": _as_series(drugs_df, "drug").astype(str).tolist(),
            "parent_id": parents,
            "parent_stereo_id": _as_series(drugs_df, "parent_stereo_id").astype(str).tolist(),
            "murcko_scaffold": scaffolds,
            "target_family_group": tfam_groups,
            "plate_triplet_batch": plate_batches_safe,
            "plates": plate_lists,
            "stratum": _as_series(drugs_df, "stratum").astype(str).tolist(),
            "fold_murcko_scaffold": fold_scaffold,
            "fold_target_family": fold_tfam,
            "fold_plate_batch": fold_plate_batch,
            "fold_naive_random_audit_only": fold_naive_random,
        }
    )

    # 2. Cell-line & organ splits
    ctx_cvcls = _as_series(cells_df, "ctx_cvcl").astype(str).tolist()
    organs = _as_series(cells_df, "organ").astype(str).tolist()
    fold_cell = assign_group_kfold(ctx_cvcls, n_splits=n_folds)
    fold_organ = assign_group_kfold(organs, n_splits=n_folds)

    splits_cells = pd.DataFrame(
        {
            "ctx_id": _as_series(cells_df, "ctx_id").astype(int).tolist(),
            "ctx_cvcl": ctx_cvcls,
            "cell_name": _as_series(cells_df, "cell_name").astype(str).tolist(),
            "depmap_id": _as_series(cells_df, "depmap_id").astype(str).tolist(),
            "organ": organs,
            "fold_cell_line": fold_cell,
            "fold_organ": fold_organ,
        }
    )

    splits_drugs.to_parquet(proc_dir / "splits_drugs.parquet", index=False)
    splits_cells.to_parquet(proc_dir / "splits_cells.parquet", index=False)

    # 3. Automated integrity audit
    target_strs = _as_series(drugs_df, "tahoe_targets").fillna("").astype(str).tolist()
    audit: dict[str, Any] = {
        "n_folds_configured": n_folds,
        "murcko_scaffold_split": {
            "scaffold_check": verify_zero_group_overlap(fold_scaffold, scaffolds),
            "parent_salt_check": verify_zero_group_overlap(fold_scaffold, parents),
        },
        "target_family_split": {
            "family_group_check": verify_zero_group_overlap(fold_tfam, tfam_groups),
            "individual_target_check": verify_zero_target_overlap(fold_tfam, target_strs),
            "parent_salt_check": verify_zero_group_overlap(fold_tfam, parents),
        },
        "plate_batch_split": {
            "batch_check": verify_zero_group_overlap(fold_plate_batch, plate_batches_safe),
            "parent_salt_check": verify_zero_group_overlap(fold_plate_batch, parents),
        },
        "cell_line_split": {
            "ctx_check": verify_zero_group_overlap(fold_cell, ctx_cvcls),
            "organ_check": verify_zero_group_overlap(fold_organ, organs),
        },
        "naive_random_leakage_preview": {
            "leaked_parents_in_random": verify_zero_group_overlap(fold_naive_random, parents)[
                "n_leaked_groups"
            ],
            "leaked_scaffolds_in_random": verify_zero_group_overlap(fold_naive_random, scaffolds)[
                "n_leaked_groups"
            ],
            "leaked_targets_in_random": verify_zero_target_overlap(fold_naive_random, target_strs)[
                "n_leaked_targets"
            ],
        },
    }

    (out_dir / "splits_audit.json").write_text(
        json.dumps(_sanitize_json(audit), indent=2, allow_nan=False), encoding="utf-8"
    )
    return audit
