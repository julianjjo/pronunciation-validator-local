#!/usr/bin/env python3
"""Helper to download an Allosaurus pretrained model.

Usage:
    python scripts/download_allosaurus.py             # downloads 'latest' (auto)
    python scripts/download_allosaurus.py eng2102     # downloads English-only model
    python scripts/download_allosaurus.py --list      # list locally available models

Note: ``latest`` is auto-downloaded on first use. The English-only ``eng2102``
model is **not** auto-downloaded and must be fetched manually. It is
significantly more accurate for English than the universal ``latest`` model.
"""
from __future__ import annotations

import argparse
import sys


def list_models() -> None:
    try:
        from allosaurus.model import get_all_models
    except Exception as exc:
        print(f"allosaurus is not installed ({exc})")
        sys.exit(1)
    models = get_all_models()
    if not models:
        print("No local models. Run without arguments to download 'latest'.")
        return
    for m in models:
        print(f"  {m.name}")


def download(model_name: str) -> int:
    try:
        from allosaurus.bin.download_model import download_model
    except Exception as exc:
        print(f"allosaurus is not installed ({exc})")
        return 1
    print(f"downloading model '{model_name}' from GitHub releases ...")
    try:
        download_model(model_name)
        print("✓ done")
        return 0
    except Exception as exc:
        print(f"✗ download failed: {exc}")
        return 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model", nargs="?", default=None, help="model name (e.g. eng2102)")
    p.add_argument("--list", action="store_true", help="list locally available models")
    args = p.parse_args()

    if args.list:
        list_models()
        return 0
    name = args.model or "latest"
    return download(name)


if __name__ == "__main__":
    raise SystemExit(main())
