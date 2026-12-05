"""Phase 0A data fetching, HuggingFace inventory, and SHA-256 receipt logging."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

TAHOE_REPO_ID = "tahoebio/Tahoe-100M"
PIE_REPO_ID = "arcinstitute/PIE_tahoe100m"
TAHOE_METADATA_FILES = [
    "metadata/cell_line_metadata.parquet",
    "metadata/drug_metadata.parquet",
    "metadata/sample_metadata.parquet",
    "metadata/gene_metadata.parquet",
]
DEPMAP_REUSABLE_FILES = ["OmicsExpressionProteinCodingGenesTPMLogp1.csv", "Model.csv"]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest streaming in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_hf_pseudobulk_files() -> dict[str, list[str]]:
    """List relevant metadata/pseudobulk files across Tahoe-100M and Arc PIE repos."""
    api = HfApi()
    inventory: dict[str, list[str]] = {}

    tahoe_files = api.list_repo_files(repo_id=TAHOE_REPO_ID, repo_type="dataset")
    inventory[TAHOE_REPO_ID] = [
        f
        for f in tahoe_files
        if any(
            k in f.lower() for k in ("metadata", "pseudobulk", "diff", "de_", "summary", "readme")
        )
    ]

    try:
        pie_files = api.list_repo_files(repo_id=PIE_REPO_ID, repo_type="dataset")
        inventory[PIE_REPO_ID] = pie_files[:100]
    except Exception as exc:
        inventory[PIE_REPO_ID] = [f"ERROR_LISTING_REPO: {exc}"]

    return inventory


def fetch_phase0_assets(
    raw_dir: Path,
    depmap_source_dir: Path | None = None,
) -> dict[str, Any]:
    """Download Tahoe-100M metadata, link DepMap files, and log SHA-256 receipt."""
    tahoe_dir = raw_dir / "tahoe100m"
    depmap_dir = raw_dir / "depmap"
    tahoe_dir.mkdir(parents=True, exist_ok=True)
    depmap_dir.mkdir(parents=True, exist_ok=True)

    receipt: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "files": {},
        "schemas": {},
    }

    # 1. Fetch Tahoe-100M metadata parquets
    for rel_path in TAHOE_METADATA_FILES:
        local_path = Path(
            hf_hub_download(
                repo_id=TAHOE_REPO_ID,
                repo_type="dataset",
                filename=rel_path,
                local_dir=str(tahoe_dir),
            )
        )
        df = pd.read_parquet(local_path)
        receipt["files"][rel_path] = {
            "path": str(local_path),
            "bytes": local_path.stat().st_size,
            "sha256": sha256_file(local_path),
        }
        receipt["schemas"][rel_path] = {
            "shape": list(df.shape),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample_rows": df.head(3).astype(str).to_dict(orient="records"),
        }

    # 2. Copy DepMap raw files into data/raw/depmap/ (self-contained) and log SHA-256
    for fname in DEPMAP_REUSABLE_FILES:
        dst = depmap_dir / fname
        if depmap_source_dir is not None:
            src = depmap_source_dir / fname
            if not src.exists():
                raise FileNotFoundError(f"Expected DepMap file not found: {src}")
            if dst.is_symlink():
                dst.unlink()
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
        if dst.exists():
            receipt["files"][f"depmap/{fname}"] = {
                "path": str(dst),
                "bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
            }

    # 3. Inventory remote pseudobulk/DE paths for Phase 0B
    inventory = inventory_hf_pseudobulk_files()
    inv_path = raw_dir / "phase0_hf_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    receipt_path = raw_dir / "phase0_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return {"receipt_path": str(receipt_path), "inventory_path": str(inv_path), "receipt": receipt}
