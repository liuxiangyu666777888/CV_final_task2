#!/usr/bin/env python3
"""Create an aria2 input file for every file in a Hugging Face repo."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from huggingface_hub import HfApi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-type", default="dataset")
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats-csv", required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--api-endpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir)
    output = Path(args.output)
    stats_csv = Path(args.stats_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    stats_csv.parent.mkdir(parents=True, exist_ok=True)

    api = HfApi(endpoint=args.api_endpoint) if args.api_endpoint else HfApi()
    info = api.repo_info(args.repo_id, repo_type=args.repo_type, files_metadata=True)

    total_size = 0
    total_files = 0
    with output.open("w", encoding="utf-8") as manifest, stats_csv.open("w", newline="", encoding="utf-8") as stats:
        writer = csv.DictWriter(stats, fieldnames=["path", "size_bytes"])
        writer.writeheader()
        for sibling in sorted(info.siblings, key=lambda item: item.rfilename):
            relpath = sibling.rfilename
            size = getattr(sibling, "size", None) or 0
            total_files += 1
            total_size += size
            writer.writerow({"path": relpath, "size_bytes": size})

            url = f"{args.endpoint.rstrip('/')}/{args.repo_type}s/{args.repo_id}/resolve/main/{relpath}"
            target_dir = local_dir / Path(relpath).parent
            manifest.write(f"{url}\n")
            manifest.write(f"  dir={target_dir}\n")
            manifest.write(f"  out={Path(relpath).name}\n")

    print(f"files={total_files}")
    print(f"bytes={total_size}")
    print(f"gib={total_size / 1024**3:.3f}")
    print(f"manifest={output}")
    print(f"stats={stats_csv}")


if __name__ == "__main__":
    main()
