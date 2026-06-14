#!/usr/bin/env python3
"""Download a small episode range from a Hugging Face LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id, e.g. fywang/calvin-task-D-D-lerobot")
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, required=True)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--endpoint", default=None, help="Direct endpoint, e.g. https://hf-mirror.com")
    return parser.parse_args()


def download_direct(repo_id: str, local_dir: Path, relpaths: list[str], endpoint: str, workers: int) -> None:
    input_file = local_dir / ".aria2_downloads.txt"
    with input_file.open("w", encoding="utf-8") as f:
        for relpath in relpaths:
            target_dir = local_dir / Path(relpath).parent
            target_dir.mkdir(parents=True, exist_ok=True)
            url = f"{endpoint.rstrip('/')}/datasets/{repo_id}/resolve/main/{relpath}"
            f.write(f"{url}\n")
            f.write(f"  dir={target_dir}\n")
            f.write(f"  out={Path(relpath).name}\n")

    subprocess.run(
        [
            "aria2c",
            "-c",
            "-x",
            str(workers),
            "-s",
            str(workers),
            "-k",
            "1M",
            "-i",
            str(input_file),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir).expanduser()
    local_dir.mkdir(parents=True, exist_ok=True)

    end_episode = args.start_episode + args.max_episodes
    relpaths = ["meta/info.json", "meta/episodes.jsonl", "meta/episodes_stats.jsonl", "meta/tasks.jsonl"]
    for episode_index in range(args.start_episode, end_episode):
        chunk_index = episode_index // 1000
        relpaths.append(f"data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet")

    if args.endpoint:
        download_direct(args.repo_id, local_dir, relpaths, args.endpoint, args.num_workers)
        print(f"Downloaded episodes [{args.start_episode}, {end_episode}) to {local_dir}")
        return

    snapshot_download(
        args.repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=relpaths,
        max_workers=args.num_workers,
    )

    print(f"Downloaded episodes [{args.start_episode}, {end_episode}) to {local_dir}")


if __name__ == "__main__":
    main()
