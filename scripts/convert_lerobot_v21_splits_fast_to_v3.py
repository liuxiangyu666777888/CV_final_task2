#!/usr/bin/env python3
"""Fast local conversion from assignment LeRobot v2.1 splits to LeRobot v3.

The provided CALVIN split data already stores images as embedded PNG bytes in
parquet. This converter avoids decoding and re-encoding those images. It only
renames columns, reindexes episodes/frames for combined splits, and rewrites the
v3 metadata expected by the current LeRobot checkout.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import jsonlines
import numpy as np
import pandas as pd
import pyarrow as pa
import tqdm
from datasets import Dataset, Features, Image, Sequence, Value

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_EPISODES_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_PATH,
    cast_stats_to_numpy,
    flatten_dict,
    get_parquet_file_size_in_mb,
    get_parquet_num_frames,
    write_info,
    write_stats,
    write_tasks,
)


COLUMN_MAP = {
    "image": "observation.images.top",
    "wrist_image": "observation.images.wrist",
    "state": "observation.state",
    "actions": "action",
}

OUTPUT_COLUMNS = [
    "observation.images.top",
    "observation.images.wrist",
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", nargs="+", required=True, help="One or more local v2.1 split roots")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", required=True, help="Output LeRobot v3 root")
    parser.add_argument("--data-file-size-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_IN_MB)
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional max episodes per source")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_jsonlines(path: Path) -> list[dict[str, Any]]:
    with jsonlines.open(path, "r") as reader:
        return list(reader)


def read_info(root: Path) -> dict[str, Any]:
    return json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))


def convert_features(info: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for old_key, new_key in COLUMN_MAP.items():
        value = dict(info["features"][old_key])
        out[new_key] = value

    for key in ["timestamp", "frame_index", "episode_index", "index", "task_index"]:
        value = dict(info["features"][key])
        value["names"] = None
        out[key] = value

    return out


def write_converted_info(
    source_roots: list[Path],
    output_root: Path,
    repo_id: str,
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    data_file_size_mb: int,
) -> dict[str, Any]:
    first_info = read_info(source_roots[0])
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": first_info.get("robot_type", "franka_emika"),
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "chunks_size": DEFAULT_CHUNK_SIZE,
        "data_files_size_in_mb": data_file_size_mb,
        "video_files_size_in_mb": DEFAULT_VIDEO_FILE_SIZE_IN_MB,
        "fps": int(first_info["fps"]),
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": DEFAULT_DATA_PATH,
        "video_path": DEFAULT_VIDEO_PATH,
        "features": convert_features(first_info),
        "repo_id": repo_id,
        "source_datasets": [str(root) for root in source_roots],
    }
    write_info(info, output_root)
    return info


def load_tasks(source_roots: list[Path]) -> tuple[pd.DataFrame, dict[Path, dict[int, int]]]:
    task_names: set[str] = set()
    old_index_to_task_by_root: dict[Path, dict[int, str]] = {}
    for root in source_roots:
        old_index_to_task: dict[int, str] = {}
        for item in load_jsonlines(root / "meta" / "tasks.jsonl"):
            task = str(item["task"])
            task_index = int(item["task_index"])
            old_index_to_task[task_index] = task
            task_names.add(task)
        old_index_to_task_by_root[root] = old_index_to_task

    task_to_new_index = {task: idx for idx, task in enumerate(sorted(task_names))}
    old_to_new_by_root = {
        root: {old_idx: task_to_new_index[task] for old_idx, task in old_index_to_task.items()}
        for root, old_index_to_task in old_index_to_task_by_root.items()
    }
    tasks = pd.DataFrame({"task_index": list(task_to_new_index.values())}, index=list(task_to_new_index.keys()))
    return tasks.sort_values("task_index"), old_to_new_by_root


def arrow_schema_for_output(features: dict[str, Any]) -> pa.Schema:
    parquet_features = {}
    for key, ft in features.items():
        shape = tuple(ft["shape"])
        dtype = ft["dtype"]
        if dtype == "image":
            parquet_features[key] = Image()
        elif shape == (1,):
            parquet_features[key] = Value(dtype=dtype)
        elif len(shape) == 1:
            parquet_features[key] = Sequence(length=shape[0], feature=Value(dtype=dtype))
        else:
            raise ValueError(f"Unsupported feature shape for direct converter: {key} {ft}")
    return Features(parquet_features).arrow_schema


def convert_data_frame(
    df: pd.DataFrame,
    episode_index: int,
    global_from_index: int,
    task_index_map: dict[int, int],
) -> pd.DataFrame:
    out = df.rename(columns=COLUMN_MAP)
    length = len(out)
    out["episode_index"] = np.full((length,), episode_index, dtype=np.int64)
    out["index"] = np.arange(global_from_index, global_from_index + length, dtype=np.int64)
    out["task_index"] = out["task_index"].map(task_index_map).astype(np.int64)
    out = out[OUTPUT_COLUMNS]
    return out


def write_data_file(frames: list[pd.DataFrame], output_root: Path, chunk_idx: int, file_idx: int, schema: pa.Schema) -> None:
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    path = output_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, schema=schema)


def convert_episode_stats(raw_stats: dict[str, Any], length: int) -> dict[str, dict[str, np.ndarray]]:
    stats = cast_stats_to_numpy(raw_stats)
    converted = {
        "observation.state": stats["state"],
        "action": stats["actions"],
    }
    for value in converted.values():
        value["count"] = np.array([length])
    return converted


def add_image_stats(stats: dict[str, dict[str, np.ndarray]], total_frames: int) -> dict[str, dict[str, np.ndarray]]:
    """Add minimal image stats so LeRobot can replace them with ImageNet stats."""
    count = np.array([total_frames])
    for key in ["observation.images.top", "observation.images.wrist"]:
        stats[key] = {
            "min": np.zeros((3, 1, 1), dtype=np.float32),
            "max": np.ones((3, 1, 1), dtype=np.float32),
            "mean": np.array([[[0.485]], [[0.456]], [[0.406]]], dtype=np.float32),
            "std": np.array([[[0.229]], [[0.224]], [[0.225]]], dtype=np.float32),
            "count": count,
        }
    return stats


def episode_path(root: Path, episode_index: int) -> Path:
    return root / "data" / f"chunk-{episode_index // 1000:03d}" / f"episode_{episode_index:06d}.parquet"


def convert_data_and_episodes(
    source_roots: list[Path],
    output_root: Path,
    schema: pa.Schema,
    data_file_size_mb: int,
    max_episodes: int | None,
    old_to_new_task_index_by_root: dict[Path, dict[int, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, dict[str, np.ndarray]]], int, int]:
    episode_rows: list[dict[str, Any]] = []
    all_episode_stats: list[dict[str, dict[str, np.ndarray]]] = []
    frames_to_write: list[pd.DataFrame] = []
    pending_size_mb = 0.0
    chunk_idx = 0
    file_idx = 0
    global_episode_index = 0
    global_frame_index = 0

    for root in source_roots:
        episodes = load_jsonlines(root / "meta" / "episodes.jsonl")
        if max_episodes is not None:
            episodes = episodes[:max_episodes]
        stats_rows = {int(item["episode_index"]): item["stats"] for item in load_jsonlines(root / "meta" / "episodes_stats.jsonl")}
        source_scene = read_info(root).get("scene", root.name)

        for episode in tqdm.tqdm(episodes, desc=f"fast convert {root.name}"):
            source_episode_index = int(episode["episode_index"])
            path = episode_path(root, source_episode_index)
            if not path.exists():
                raise FileNotFoundError(path)

            length = int(episode["length"])
            parquet_frames = get_parquet_num_frames(path)
            if parquet_frames != length:
                raise ValueError(f"{path} has {parquet_frames} frames, metadata says {length}")

            if frames_to_write and pending_size_mb + get_parquet_file_size_in_mb(path) >= data_file_size_mb:
                write_data_file(frames_to_write, output_root, chunk_idx, file_idx, schema)
                frames_to_write = []
                pending_size_mb = 0.0
                file_idx += 1
                if file_idx == DEFAULT_CHUNK_SIZE:
                    file_idx = 0
                    chunk_idx += 1

            df = pd.read_parquet(path)
            frames_to_write.append(
                convert_data_frame(
                    df,
                    episode_index=global_episode_index,
                    global_from_index=global_frame_index,
                    task_index_map=old_to_new_task_index_by_root[root],
                )
            )
            pending_size_mb += get_parquet_file_size_in_mb(path)

            ep_stats = convert_episode_stats(stats_rows[source_episode_index], length)
            all_episode_stats.append(ep_stats)
            episode_row = {
                "episode_index": global_episode_index,
                "tasks": episode["tasks"],
                "length": length,
                "data/chunk_index": chunk_idx,
                "data/file_index": file_idx,
                "dataset_from_index": global_frame_index,
                "dataset_to_index": global_frame_index + length,
                "source_split": root.name,
                "source_episode_index": source_episode_index,
                "scene": episode.get("scene", source_scene),
                **flatten_dict({"stats": ep_stats}),
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
            episode_rows.append(episode_row)

            global_episode_index += 1
            global_frame_index += length

    if frames_to_write:
        write_data_file(frames_to_write, output_root, chunk_idx, file_idx, schema)

    return episode_rows, all_episode_stats, global_episode_index, global_frame_index


def write_episode_metadata(episode_rows: list[dict[str, Any]], output_root: Path) -> None:
    dataset = Dataset.from_list(episode_rows)
    path = output_root / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(path)


def main() -> None:
    args = parse_args()
    source_roots = [Path(root).expanduser().resolve() for root in args.source_root]
    output_root = Path(args.root).expanduser()

    for root in source_roots:
        if not (root / "meta" / "info.json").exists():
            raise FileNotFoundError(root / "meta" / "info.json")
        version = read_info(root).get("codebase_version")
        if version != "v2.1":
            raise ValueError(f"{root} is {version}, expected v2.1")

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} exists; pass --overwrite to replace it")
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)
    tasks, old_to_new_task_index_by_root = load_tasks(source_roots)
    total_tasks = len(tasks)

    first_info = read_info(source_roots[0])
    features = convert_features(first_info)
    schema = arrow_schema_for_output(features)

    episode_rows, all_episode_stats, total_episodes, total_frames = convert_data_and_episodes(
        source_roots=source_roots,
        output_root=output_root,
        schema=schema,
        data_file_size_mb=args.data_file_size_mb,
        max_episodes=args.max_episodes,
        old_to_new_task_index_by_root=old_to_new_task_index_by_root,
    )

    write_converted_info(
        source_roots=source_roots,
        output_root=output_root,
        repo_id=args.repo_id,
        total_episodes=total_episodes,
        total_frames=total_frames,
        total_tasks=total_tasks,
        data_file_size_mb=args.data_file_size_mb,
    )
    write_tasks(tasks, output_root)
    write_episode_metadata(episode_rows, output_root)
    stats = add_image_stats(aggregate_stats(all_episode_stats), total_frames)
    write_stats(stats, output_root)

    print(f"Saved {total_episodes} episodes / {total_frames} frames to {output_root}")


if __name__ == "__main__":
    main()
