#!/usr/bin/env python3
"""Create a task-conditioned LeRobot v3 dataset by appending task one-hot to state."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset, Features, Image, Sequence, Value

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_EPISODES_PATH,
    cast_stats_to_numpy,
    write_info,
    write_stats,
)


STATE_KEY = "observation.state"
TASK_KEY = "task_index"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--task-map-json", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_task(task_value: Any) -> str:
    if isinstance(task_value, np.ndarray):
        task_value = task_value.tolist()
    if isinstance(task_value, (list, tuple)):
        if not task_value:
            return ""
        task_value = task_value[0]
    text = str(task_value)
    return text.split(":", 1)[0].strip()


def load_episode_table(root: Path) -> pd.DataFrame:
    paths = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(root / "meta" / "episodes")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def load_task_map(path: Path | None) -> dict[str, int]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data.items()}


def save_task_map(path: Path, task_map: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(task_map, indent=2, sort_keys=True), encoding="utf-8")


def build_task_map(episodes: pd.DataFrame, existing: dict[str, int]) -> dict[str, int]:
    task_map = dict(existing)
    for task in sorted({canonical_task(value) for value in episodes["tasks"].tolist()}):
        if task and task not in task_map:
            task_map[task] = len(task_map)
    return task_map


def arrow_schema(features: dict[str, Any]):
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
            raise ValueError(f"Unsupported feature shape: {key} {shape}")
    return Features(parquet_features).arrow_schema


def task_onehot(task_idx: int, num_tasks: int) -> np.ndarray:
    out = np.zeros(num_tasks, dtype=np.float32)
    out[task_idx] = 1.0
    return out


def append_onehot_to_state_column(states: pd.Series, onehot: np.ndarray) -> list[list[float]]:
    return [np.concatenate([np.asarray(state, dtype=np.float32), onehot]).astype(np.float32).tolist() for state in states]


def stats_with_task_onehot(state_stats: dict[str, Any], onehot: np.ndarray, length: int) -> dict[str, np.ndarray]:
    stats = cast_stats_to_numpy(state_stats)
    converted = {}
    for key in ["min", "max", "mean"]:
        converted[key] = np.concatenate([np.asarray(stats[key], dtype=np.float32), onehot.astype(np.float32)])
    std_tail = np.zeros_like(onehot, dtype=np.float32)
    converted["std"] = np.concatenate([np.asarray(stats["std"], dtype=np.float32), std_tail])
    converted["count"] = np.array([length])
    for key in ["q01", "q10", "q50", "q90", "q99"]:
        if key in stats:
            converted[key] = np.concatenate([np.asarray(stats[key], dtype=np.float32), onehot.astype(np.float32)])
    return converted


def add_image_stats(stats: dict[str, dict[str, np.ndarray]], total_frames: int) -> dict[str, dict[str, np.ndarray]]:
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


def select_output_columns(info: dict[str, Any]) -> list[str]:
    return list(info["features"].keys())


def write_data(df: pd.DataFrame, output_root: Path, file_idx: int, schema) -> None:
    path = output_root / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=file_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, schema=schema)


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.root).expanduser()
    task_map_path = Path(args.task_map_json).expanduser()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} exists; pass --overwrite")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    info = read_json(source_root / "meta" / "info.json")
    episodes = load_episode_table(source_root)
    task_map = build_task_map(episodes, load_task_map(task_map_path))
    save_task_map(task_map_path, task_map)
    num_task_dims = len(task_map)

    features = dict(info["features"])
    old_state_shape = tuple(features[STATE_KEY]["shape"])
    if len(old_state_shape) != 1:
        raise ValueError(f"Expected 1D state, got {old_state_shape}")
    new_state_dim = int(old_state_shape[0]) + num_task_dims
    features[STATE_KEY] = dict(features[STATE_KEY])
    features[STATE_KEY]["shape"] = [new_state_dim]
    features[STATE_KEY]["names"] = ["state_plus_task_onehot"]
    schema = arrow_schema(features)
    columns = select_output_columns({"features": features})

    all_stats: list[dict[str, dict[str, np.ndarray]]] = []
    new_episode_rows: list[dict[str, Any]] = []
    output_file_idx = 0

    grouped = episodes.sort_values(["data/chunk_index", "data/file_index", "episode_index"]).groupby(
        ["data/chunk_index", "data/file_index"], sort=True
    )
    for (chunk_idx, source_file_idx), file_episodes in grouped:
        src_data = source_root / DEFAULT_DATA_PATH.format(
            chunk_index=int(chunk_idx),
            file_index=int(source_file_idx),
        )
        if not src_data.exists():
            raise FileNotFoundError(src_data)
        df = pd.read_parquet(src_data).copy()
        onehot_by_episode: dict[int, np.ndarray] = {}
        task_name_by_episode: dict[int, str] = {}
        task_index_by_episode: dict[int, int] = {}

        for _, ep_row in file_episodes.iterrows():
            old_ep_idx = int(ep_row["episode_index"])
            canon = canonical_task(ep_row["tasks"])
            if canon not in task_map:
                raise KeyError(f"Unknown canonical task {canon!r}")
            onehot = task_onehot(task_map[canon], num_task_dims)
            onehot_by_episode[old_ep_idx] = onehot
            task_name_by_episode[old_ep_idx] = canon
            task_index_by_episode[old_ep_idx] = int(task_map[canon])

            length = int((df["episode_index"] == old_ep_idx).sum())
            if length != int(ep_row["length"]):
                raise ValueError(f"Episode {old_ep_idx} has {length} frames, metadata says {ep_row['length']}")

            ep_stats = {}
            state_prefix = f"stats/{STATE_KEY}/"
            raw_state_stats = {
                col.removeprefix(state_prefix): ep_row[col]
                for col in ep_row.index
                if col.startswith(state_prefix)
            }
            ep_stats[STATE_KEY] = stats_with_task_onehot(raw_state_stats, onehot, length)
            for key in ["action"]:
                prefix = f"stats/{key}/"
                raw = {col.removeprefix(prefix): ep_row[col] for col in ep_row.index if col.startswith(prefix)}
                if raw:
                    stats = cast_stats_to_numpy(raw)
                    stats["count"] = np.array([length])
                    ep_stats[key] = stats
            all_stats.append(ep_stats)

            new_row = ep_row.to_dict()
            new_row["task_condition_name"] = canon
            new_row["task_condition_index"] = int(task_map[canon])
            new_row["data/chunk_index"] = 0
            new_row["data/file_index"] = output_file_idx
            for stat_key, stat_values in ep_stats[STATE_KEY].items():
                new_row[f"stats/{STATE_KEY}/{stat_key}"] = stat_values
            new_episode_rows.append(new_row)

        df[STATE_KEY] = [
            np.concatenate([np.asarray(state, dtype=np.float32), onehot_by_episode[int(ep_idx)]]).astype(np.float32).tolist()
            for state, ep_idx in zip(df[STATE_KEY], df["episode_index"], strict=True)
        ]
        write_data(df[columns], output_root, output_file_idx, schema)
        output_file_idx += 1

    new_info = dict(info)
    new_info["repo_id"] = args.repo_id
    new_info["features"] = features
    new_info["task_conditioning"] = {
        "type": "canonical_task_onehot_appended_to_observation_state",
        "task_map_json": str(task_map_path),
        "num_task_dims": num_task_dims,
        "base_state_dim": int(old_state_shape[0]),
        "state_dim": new_state_dim,
    }
    write_info(new_info, output_root)

    for rel in ["meta/tasks.parquet"]:
        src = source_root / rel
        if src.exists():
            dst = output_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    ep_dataset = Dataset.from_list(new_episode_rows)
    ep_path = output_root / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    ep_dataset.to_parquet(ep_path)
    stats = add_image_stats(aggregate_stats(all_stats), int(new_info["total_frames"]))
    write_stats(stats, output_root)
    print(
        f"Saved {len(new_episode_rows)} episodes / {new_info['total_frames']} frames to {output_root}; "
        f"state_dim={new_state_dim} task_dims={num_task_dims}"
    )


if __name__ == "__main__":
    main()
