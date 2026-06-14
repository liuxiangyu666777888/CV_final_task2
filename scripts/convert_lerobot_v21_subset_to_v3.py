#!/usr/bin/env python3
"""Convert a local LeRobot v2.1 parquet subset into a LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

try:
    from lerobot.datasets import LeRobotDataset
except ImportError:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset


EP_RE = re.compile(r"episode_(\d+)\.parquet$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", nargs="+", required=True, help="One or more local v2.1 dataset roots")
    parser.add_argument("--repo-id", required=True, help="Output local repo id")
    parser.add_argument("--root", required=True, help="Output v3 dataset root")
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None, help="Max episodes per source. Defaults to all.")
    parser.add_argument("--top-image-key", default="image")
    parser.add_argument("--wrist-image-key", default="wrist_image")
    parser.add_argument("--state-key", default="state")
    parser.add_argument("--action-key", default="actions")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("H", "W"), default=None)
    return parser.parse_args()


def load_tasks(source_root: Path) -> dict[int, str]:
    tasks_path = source_root / "meta" / "tasks.jsonl"
    tasks: dict[int, str] = {}
    with tasks_path.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            tasks[int(item["task_index"])] = str(item["task"])
    return tasks


def feature_from_source(info: dict, source_key: str, out_key: str, image_size: list[int] | None = None) -> dict:
    value = info["features"][source_key]
    shape = tuple(value["shape"])
    if image_size is not None:
        h, w = image_size
        shape = (h, w, shape[2])
    return {
        "dtype": value["dtype"],
        "shape": shape,
        "names": value.get("names"),
    }


def build_features(info: dict, args: argparse.Namespace) -> dict:
    return {
        "observation.images.top": feature_from_source(info, args.top_image_key, "observation.images.top", args.image_size),
        "observation.images.wrist": feature_from_source(
            info, args.wrist_image_key, "observation.images.wrist", args.image_size
        ),
        "observation.state": feature_from_source(info, args.state_key, "observation.state"),
        "action": feature_from_source(info, args.action_key, "action"),
    }


def decode_image(value, image_size: list[int] | None = None) -> np.ndarray:
    if isinstance(value, dict):
        data = value.get("bytes")
    else:
        data = value
    if data is None:
        raise ValueError("Image cell does not contain bytes")
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if image_size is not None and image.size != (image_size[1], image_size[0]):
        image = image.resize((image_size[1], image_size[0]), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(image))


def episode_index(path: Path) -> int:
    match = EP_RE.match(path.name)
    if match is None:
        raise ValueError(f"Cannot parse episode index from {path}")
    return int(match.group(1))


def selected_episode_paths(source_root: Path, start: int, max_episodes: int) -> list[Path]:
    if max_episodes is None:
        info = json.loads((source_root / "meta" / "info.json").read_text(encoding="utf-8"))
        max_episodes = int(info["total_episodes"]) - start
    end = start + max_episodes
    paths = []
    for idx in range(start, end):
        path = source_root / "data" / f"chunk-{idx // 1000:03d}" / f"episode_{idx:06d}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def main() -> None:
    args = parse_args()
    source_roots = [Path(source).expanduser() for source in args.source_root]
    root = Path(args.root).expanduser()

    if root.exists() and args.overwrite:
        shutil.rmtree(root)
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} already exists. Pass --overwrite to replace it.")

    info = json.loads((source_roots[0] / "meta" / "info.json").read_text(encoding="utf-8"))
    features = build_features(info, args)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=root,
        fps=int(info["fps"]),
        features=features,
        robot_type=info.get("robot_type", "calvin_robot"),
        use_videos=not args.no_videos,
        image_writer_processes=4,
        image_writer_threads=8,
    )

    try:
        total_paths = 0
        for source_root in source_roots:
            tasks = load_tasks(source_root)
            paths = selected_episode_paths(source_root, args.start_episode, args.max_episodes)
            total_paths += len(paths)
            for path in tqdm(paths, desc=f"convert {source_root.name}"):
                df = pd.read_parquet(path)
                for _, row in df.iterrows():
                    task = tasks.get(int(row["task_index"]), "calvin task")
                    frame = {
                        "observation.images.top": decode_image(row[args.top_image_key], args.image_size),
                        "observation.images.wrist": decode_image(row[args.wrist_image_key], args.image_size),
                        "observation.state": np.asarray(row[args.state_key], dtype=np.float32),
                        "action": np.asarray(row[args.action_key], dtype=np.float32),
                        "task": task,
                    }
                    dataset.add_frame(frame)
                dataset.save_episode()
    finally:
        dataset.finalize()

    print(f"Saved {total_paths} LeRobot v3 episodes to {root}")


if __name__ == "__main__":
    main()
