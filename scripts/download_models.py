#!/usr/bin/env python3
"""Download CMUDict (cmudict-0.7b) into data/ and verify espeak-ng is available."""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CMUDICT_URLS = [
    "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
]


def download_cmudict() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / "cmudict.dict"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"✓ cmudict.dict already present at {target} ({target.stat().st_size:,} bytes)")
        return target
    for url in CMUDICT_URLS:
        print(f"downloading {url} ...")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, target.open("wb") as f:
                shutil.copyfileobj(r, f)
            print(f"✓ saved {target} ({target.stat().st_size:,} bytes)")
            return target
        except Exception as exc:
            print(f"  failed: {exc}")
    print("✗ could not download CMUDict (espeak-ng will still work as fallback)")
    return target


def check_espeak() -> None:
    binp = shutil.which("espeak-ng") or shutil.which("espeak")
    if binp:
        print(f"✓ espeak found: {binp}")
    else:
        print("✗ espeak-ng not found. Install with: sudo apt-get install espeak-ng")


if __name__ == "__main__":
    download_cmudict()
    check_espeak()
    sys.exit(0)
