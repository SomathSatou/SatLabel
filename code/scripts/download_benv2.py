#!/usr/bin/env python3
"""Download and verify the GeoBench-2 BigEarthNet v2 tortilla subset."""

import argparse
from pathlib import Path

from satlabel.acquisition import benv2
from satlabel.paths import data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=data_dir() / "benv2",
        help="Download directory (default: data/benv2)",
    )
    parser.add_argument(
        "--info-only", action="store_true",
        help="Only print the per-split census of a local copy",
    )
    args = parser.parse_args()

    if args.info_only:
        for split, n in benv2.census(args.root).items():
            print(f"{split}: {n}")
        return

    tortilla = benv2.download(args.root)
    print(f"Downloaded and verified: {tortilla}")
    manifest = benv2.write_manifest(args.root)
    print(f"Manifest written: {manifest}")
    print(manifest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
