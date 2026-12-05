"""Phase 0C: Download Replogle et al. (2022) pseudobulk Perturb-seq .h5ad via Figshare+ API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from moadecomp.data.phase0_fetch import sha256_file

REPLOGLE_FIGSHARE_API = "https://api.figshare.com/v2/articles/20029387"
DEFAULT_REPLOGLE_FILES = [
    "K562_gwps_normalized_bulk_01.h5ad",
]


def fetch_replogle_bulk(
    raw_dir: Path,
    filenames: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch Replogle et al. 2022 normalized pseudobulk .h5ad file(s) with SHA-256 logging."""
    wanted = filenames or DEFAULT_REPLOGLE_FILES
    out_dir = raw_dir / "replogle2022"
    out_dir.mkdir(parents=True, exist_ok=True)

    resp = requests.get(REPLOGLE_FIGSHARE_API, timeout=60)
    resp.raise_for_status()
    article = resp.json()
    file_index = {str(f["name"]): f for f in article.get("files", [])}

    receipt: dict[str, Any] = {
        "article_id": 20029387,
        "available_h5ad": sorted([k for k in file_index if k.endswith(".h5ad")]),
        "files": {},
    }

    for fname in wanted:
        if fname not in file_index:
            raise FileNotFoundError(
                f"{fname} not found in Figshare article 20029387. "
                f"Available: {receipt['available_h5ad']}"
            )
        meta = file_index[fname]
        dst = out_dir / fname
        if not dst.exists() or dst.stat().st_size != int(meta["size"]):
            url = str(meta["download_url"])
            with requests.get(url, stream=True, timeout=120) as dl:
                dl.raise_for_status()
                with dst.open("wb") as fh:
                    for chunk in dl.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)

        receipt["files"][fname] = {
            "path": str(dst),
            "bytes": dst.stat().st_size,
            "figshare_md5": str(meta.get("computed_md5", "")),
            "sha256": sha256_file(dst),
            "download_url": str(meta["download_url"]),
        }

    receipt_path = raw_dir / "phase0_replogle_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
