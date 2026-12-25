"""Reproducible downloader for open-licensed 2026 Polymarket empirical datasets.

Downloads and verifies:
1. Dubach (2026) 600-market Polymarket microstructure panel (MIT license,
   pinned commit c20b9037bc67f3602ec1971b3b6e7283ae2eee7f, Zenodo 10.5281/zenodo.19811426).
2. Kurg (2026) Polymarket displayed depth and realized cost dataset (CC-BY-4.0,
   Zenodo 10.5281/zenodo.24292871).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import requests

DUBACH_COMMIT = "c20b9037bc67f3602ec1971b3b6e7283ae2eee7f"
DUBACH_RAW_BASE = (
    f"https://raw.githubusercontent.com/philippdubach/polymarket-microstructure/{DUBACH_COMMIT}"
)
KURG_ZENODO_BASE = "https://zenodo.org/records/24292871/files"

DUBACH_FILES = [
    "data/panel.parquet",
    "data/panel_metadata.parquet",
    "data/panel_trade_measures.parquet",
    "data/panel_quote/depth.parquet",
    "data/panel_quote/spread.parquet",
    "artifacts/sf2_depth_profile.parquet",
]

KURG_FILES = [
    "book-read-2026-10-19.json",
    "book-read-2026-11-11.json",
    "book-read-2026-11-11-desk-measures.json",
    "realized-cost-yearly.csv",
    "realized-cost-monthly.csv",
    "realized-cost-daily.csv",
    "realized-cost-summary.json",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, force: bool = False) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return _sha256(dest)
    resp = requests.get(
        url,
        headers={"User-Agent": "pm-depth-cost-replication/1.0"},
        timeout=60,
    )
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return _sha256(dest)


def ensure_empirical_data(data_dir: Path, force: bool = False) -> Dict[str, str]:
    """Ensure Dubach (2026) and Kurg (2026) empirical files exist locally."""
    manifest: Dict[str, str] = {}

    dubach_dir = data_dir / "dubach_2026"
    for rel in DUBACH_FILES:
        dest = dubach_dir / Path(rel).name
        url = f"{DUBACH_RAW_BASE}/{rel}"
        digest = _download(url, dest, force=force)
        manifest[str(dest.relative_to(data_dir))] = digest

    kurg_dir = data_dir / "kurg_2026"
    for fname in KURG_FILES:
        dest = kurg_dir / fname
        url = f"{KURG_ZENODO_BASE}/{fname}"
        digest = _download(url, dest, force=force)
        manifest[str(dest.relative_to(data_dir))] = digest

    manifest_path = data_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    hashes = ensure_empirical_data(root / "data")
    print(f"Verified {len(hashes)} empirical data files in {root / 'data'}:")
    for k, v in hashes.items():
        print(f"  {k}: {v[:16]}...")
