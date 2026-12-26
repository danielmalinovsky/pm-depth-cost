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

# Pinned expected SHA-256 digests for strict verification (never silently overwritten).
EXPECTED_SHA256: Dict[str, str] = {
    "dubach_2026/depth.parquet": "e04dccb27620226b7df4cd527215ba5e110847a89a9e0df32e17cf3b6ed2fc71",
    "dubach_2026/panel.parquet": "eac535cdeae72779ec6aba5022a6e47ea8a8b7295350c17729596ea698dae501",
    "dubach_2026/panel_metadata.parquet": "197591ee58a2fe2f79085308c9ab4af144a9252177b2bb76c70b3775cd959a85",
    "dubach_2026/panel_trade_measures.parquet": "9c96e35ee5c23f9a8055b09a9eefc532c89271cdfb83c41e99d82aad85e75aa5",
    "dubach_2026/sf2_depth_profile.parquet": "9bf77eeab2c2fa5a9e17339e9481e1582193e8ee74640e9e92cbbfca7ad3439b",
    "dubach_2026/spread.parquet": "e38ba5e77ba5022edf0ef437fa881426be06846c7aa9572c8701c26beeae0194",
    "kurg_2026/book-read-2026-10-19.json": "62ddf0cc551944441a8356167fe379fa9ed3df3e4521a9ddbdbbd3e119c04753",
    "kurg_2026/book-read-2026-11-11-desk-measures.json": "6140c904ce012a3fe0ad454411abc6dff2c4560dfe8353babdbf3a037144ebc5",
    "kurg_2026/book-read-2026-11-11.json": "5dd9582d4d332dd3e96884b446b6ca24e1d69a895fe7eed437cc92ba56967386",
    "kurg_2026/realized-cost-daily.csv": "fd98885a2cde898f2bd05da71948092ce401f926ea3d7d11526efe5c14da2479",
    "kurg_2026/realized-cost-monthly.csv": "7dcb488d8ecdb06fe842347a65a3978a2b51c0d2cf77e87fe3b996e528438ee8",
    "kurg_2026/realized-cost-summary.json": "3b4a8aab5f884a49a4ccf12eff9ff60cca7b7180a20a13d52e4886aa0766d4d3",
    "kurg_2026/realized-cost-yearly.csv": "a2588e8178c986052ad7ef9377a042843d9214a36dec17fa237fa876c27a80d7",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(
    url: str,
    dest: Path,
    force: bool = False,
    expected_digest: str | None = None,
) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return _sha256(dest)
    resp = requests.get(
        url,
        headers={"User-Agent": "pm-depth-cost-replication/1.0"},
        timeout=60,
    )
    resp.raise_for_status()
    digest = hashlib.sha256(resp.content).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(
            f"Downloaded file {dest.name} failed SHA-256 verification before writing: "
            f"expected {expected_digest}, got {digest}"
        )
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    tmp_dest.write_bytes(resp.content)
    tmp_dest.replace(dest)
    return digest


def ensure_empirical_data(
    data_dir: Path,
    force: bool = False,
    write_manifest: bool = False,
) -> Dict[str, str]:
    """Ensure Dubach (2026) and Kurg (2026) files exist and strictly verify SHA-256 digests.

    Verifies every file against BOTH `EXPECTED_SHA256` and an existing
    `data_manifest.json` (if present), raising ValueError on any mismatch or
    missing entry. Never silently overwrites `data_manifest.json`, and verifies
    downloaded bytes before replacing local files when `force=True`.
    """
    actual: Dict[str, str] = {}

    dubach_dir = data_dir / "dubach_2026"
    for rel in DUBACH_FILES:
        dest = dubach_dir / Path(rel).name
        key = str(dest.relative_to(data_dir))
        url = f"{DUBACH_RAW_BASE}/{rel}"
        digest = _download(url, dest, force=force, expected_digest=EXPECTED_SHA256.get(key))
        actual[key] = digest

    kurg_dir = data_dir / "kurg_2026"
    for fname in KURG_FILES:
        dest = kurg_dir / fname
        key = str(dest.relative_to(data_dir))
        url = f"{KURG_ZENODO_BASE}/{fname}"
        digest = _download(url, dest, force=force, expected_digest=EXPECTED_SHA256.get(key))
        actual[key] = digest

    mismatches = []
    for key, expected_digest in sorted(EXPECTED_SHA256.items()):
        got = actual.get(key)
        if got != expected_digest:
            mismatches.append(f"{key}: expected {expected_digest}, got {got}")

    manifest_path = data_dir / "data_manifest.json"
    if manifest_path.exists() and not write_manifest:
        pinned = json.loads(manifest_path.read_text())
        for key, pinned_digest in sorted(pinned.items()):
            got = actual.get(key)
            if got != pinned_digest:
                mismatches.append(
                    f"{key} (data_manifest.json): expected {pinned_digest}, got {got}"
                )
        extra_or_missing = set(pinned.keys()) ^ set(actual.keys())
        if extra_or_missing:
            mismatches.append(f"Manifest key mismatch: {sorted(extra_or_missing)}")

    if mismatches:
        raise ValueError(
            "SHA-256 verification failed for empirical data files:\n  "
            + "\n  ".join(mismatches)
        )

    if write_manifest or not manifest_path.exists():
        manifest_path.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    return actual


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    hashes = ensure_empirical_data(root / "data")
    print(f"Verified {len(hashes)} empirical data files in {root / 'data'}:")
    for k, v in hashes.items():
        print(f"  {k}: {v[:16]}...")
