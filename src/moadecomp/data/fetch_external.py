"""Fetch PRISM 24Q2, Replogle RPE1, copy Chronos, and log unified SHA-256 receipt."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd
import requests

from moadecomp.data.fetch_replogle import fetch_replogle_bulk
from moadecomp.data.fetch_tahoe import sha256_file

PRISM_FIGSHARE_API = "https://api.figshare.com/v2/articles/25917643"
PRISM_WANTED_PATTERNS = (
    "Extended_Primary_Data_Matrix.csv",
    "Extended_Primary_Compound_List.csv",
    "Cell_Line_Meta_Data.csv",
)


def _download_figshare_article_files(
    api_url: str,
    dest_dir: Path,
    wanted_suffixes: tuple[str, ...],
) -> dict[str, Any]:
    """Fetch matching files from a Figshare v2 article API with size-checked caching."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(api_url, timeout=60)
    resp.raise_for_status()
    article = resp.json()
    all_files = article.get("files", [])

    available = [str(f["name"]) for f in all_files]
    downloaded: dict[str, Any] = {}

    for meta in all_files:
        fname = str(meta["name"])
        if not any(fname.endswith(suf) for suf in wanted_suffixes):
            continue
        dst = dest_dir / fname
        expected_size = int(meta["size"])
        if not dst.exists() or dst.stat().st_size != expected_size:
            url = str(meta["download_url"])
            with requests.get(url, stream=True, timeout=180) as dl:
                dl.raise_for_status()
                with dst.open("wb") as fh:
                    for chunk in dl.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
        downloaded[fname] = {
            "path": str(dst),
            "bytes": dst.stat().st_size,
            "figshare_md5": str(meta.get("computed_md5", "")),
            "sha256": sha256_file(dst),
            "download_url": str(meta["download_url"]),
        }

    return {"available_files": sorted(available), "downloaded": downloaded}


def _inspect_csv_header(path: Path, max_cols: int = 15) -> dict[str, Any]:
    df = pd.read_csv(path, nrows=3, low_memory=False)
    cols = list(df.columns)
    return {
        "n_cols": len(cols),
        "first_cols": cols[:max_cols],
        "sample_row0": {c: str(df.iloc[0][c]) for c in cols[: min(8, len(cols))]}
        if len(df) > 0
        else {},
    }


def fetch_external_assets(
    raw_dir: Path,
    depmap_source_dir: Path | None = None,
) -> dict[str, Any]:
    """Fetch external datasets, inspect schemas, and emit consolidated download_receipt.json."""
    depmap_dir = raw_dir / "depmap"
    prism_dir = raw_dir / "prism_24q2"
    depmap_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy CRISPRGeneEffect.csv into data/raw/depmap/
    chronos_dst = depmap_dir / "CRISPRGeneEffect.csv"
    if depmap_source_dir is not None:
        chronos_src = depmap_source_dir / "CRISPRGeneEffect.csv"
        if not chronos_src.exists():
            raise FileNotFoundError(f"Expected Chronos file not found: {chronos_src}")
        if chronos_dst.is_symlink():
            chronos_dst.unlink()
        if chronos_src.resolve() != chronos_dst.resolve():
            shutil.copy2(chronos_src, chronos_dst)
    if not chronos_dst.exists():
        raise FileNotFoundError(f"Missing {chronos_dst}; pass --depmap-source-dir.")

    # 2. Fetch Replogle K562 (cached) + RPE1 bulk .h5ad
    replogle_res = fetch_replogle_bulk(
        raw_dir,
        filenames=[
            "K562_gwps_normalized_bulk_01.h5ad",
            "rpe1_normalized_bulk_01.h5ad",
        ],
    )

    # 3. Fetch PRISM 24Q2 Extended Primary files from Figshare 25917643
    prism_res = _download_figshare_article_files(
        api_url=PRISM_FIGSHARE_API,
        dest_dir=prism_dir,
        wanted_suffixes=PRISM_WANTED_PATTERNS,
    )

    # 4. Inspect schemas of new files for canonical ID curation
    schemas: dict[str, Any] = {
        "depmap/CRISPRGeneEffect.csv": _inspect_csv_header(chronos_dst),
    }
    for fname, info in prism_res["downloaded"].items():
        schemas[f"prism_24q2/{fname}"] = _inspect_csv_header(Path(info["path"]))

    rpe1_path = raw_dir / "replogle2022/rpe1_normalized_bulk_01.h5ad"
    if rpe1_path.exists():
        adata = ad.read_h5ad(rpe1_path)
        obs_df = adata.obs if isinstance(adata.obs, pd.DataFrame) else adata.obs.to_memory()
        var_df = adata.var if isinstance(adata.var, pd.DataFrame) else adata.var.to_memory()
        schemas["replogle2022/rpe1_normalized_bulk_01.h5ad"] = {
            "shape": [int(adata.n_obs), int(adata.n_vars)],
            "obs_cols": list(obs_df.columns),
            "var_cols": list(var_df.columns),
            "sample_obs_index": [str(x) for x in obs_df.index[:5].tolist()],
        }

    # 5. Consolidate all local raw assets into one canonical download_receipt.json
    tracked_paths = [
        raw_dir / "tahoe100m/metadata/cell_line_metadata.parquet",
        raw_dir / "tahoe100m/metadata/drug_metadata.parquet",
        raw_dir / "tahoe100m/metadata/sample_metadata.parquet",
        raw_dir / "tahoe100m/metadata/gene_metadata.parquet",
        raw_dir / "pie_tahoe100m/preprocessed/meta.json",
        raw_dir / "pie_tahoe100m/preprocessed/contexts.yaml",
        raw_dir / "pie_tahoe100m/preprocessed/pert_ids.npy",
        raw_dir / "pie_tahoe100m/preprocessed/ctx_ids.npy",
        raw_dir / "pie_tahoe100m/preprocessed/ctrl_means.npy",
        raw_dir / "pie_tahoe100m/preprocessed/lfc_true.npy",
        raw_dir / "pie_tahoe100m/preprocessed/fdr.npy",
        raw_dir / "depmap/Model.csv",
        raw_dir / "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        chronos_dst,
        raw_dir / "replogle2022/K562_gwps_normalized_bulk_01.h5ad",
        rpe1_path,
    ]
    for info in prism_res["downloaded"].values():
        tracked_paths.append(Path(info["path"]))

    # Reuse prior SHA-256 for multi-GB .npy files if already recorded to avoid re-hashing 12 GB
    cached_hashes: dict[str, str] = {}
    for prev_name in ("download_receipt.json", "pie_matrices_receipt.json", "tahoe_receipt.json"):
        prev_path = raw_dir / prev_name
        if prev_path.exists():
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            entries = prev.get("files", prev)
            if isinstance(entries, dict):
                for val in entries.values():
                    if isinstance(val, dict) and "path" in val and "sha256" in val:
                        cached_hashes[str(Path(val["path"]).resolve())] = str(val["sha256"])

    unified_files: dict[str, Any] = {}
    for p in tracked_paths:
        if not p.exists():
            continue
        rel = str(p.relative_to(raw_dir))
        res_key = str(p.resolve())
        digest = cached_hashes.get(res_key) or sha256_file(p)
        unified_files[rel] = {
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": digest,
        }

    receipt: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "manifest_version": "0.2.0",
        "n_files_verified": len(unified_files),
        "prism_available_figshare_files": prism_res["available_files"],
        "replogle_available_h5ad": replogle_res["available_h5ad"],
        "files": unified_files,
        "external_schemas": schemas,
    }
    receipt_path = raw_dir / "download_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
