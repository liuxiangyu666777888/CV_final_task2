#!/usr/bin/env python3
"""Create a small LeRobot v3 dataset by filtering episodes from another v3 dataset."""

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
    flatten_dict,
    write_info,
    write_stats,
)


INDEX_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument(
        "--episode-indices-file",
        default=None,
        help="Optional text file with one source episode index per line. Overrides start/num selection.",
    )
    parser.add_argument("--data-file-size-mb", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_episode_indices(path: Path) -> list[int]:
    indices = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        indices.append(int(value))
    if not indices:
        raise ValueError(f"No episode indices found in {path}")
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate episode indices found in {path}")
    return indices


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


def load_episodes(root: Path) -> pd.DataFrame:
    paths = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(root / "meta" / "episodes")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=object).astype(np.float32)


def normalize_stats(row: pd.Series, info: dict[str, Any], length: int) -> dict[str, dict[str, np.ndarray]]:
    stats: dict[str, dict[str, Any]] = {}
    for key in info["features"]:
        if key in INDEX_COLUMNS:
            continue
        flat_prefix = f"stats/{key}/"
        key_stats = {
            col.removeprefix(flat_prefix): row[col]
            for col in row.index
            if col.startswith(flat_prefix)
        }
        if key_stats:
            stats[key] = cast_stats_to_numpy(key_stats)
            for stat_name, value in list(stats[key].items()):
                if stat_name != "count":
                    stats[key][stat_name] = as_float_array(value)
            if info["features"][key]["dtype"] == "image":
                for stat_name, value in list(stats[key].items()):
                    if stat_name != "count" and getattr(value, "shape", None) == (3,):
                        stats[key][stat_name] = value.reshape(3, 1, 1)
            stats[key]["count"] = np.array([length])
    return stats


def write_data(frames: list[pd.DataFrame], output_root: Path, file_idx: int, schema) -> None:
    df = pd.concat(frames, ignore_index=True)
    path = output_root / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=file_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, schema=schema)


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.root).expanduser()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} exists; pass --overwrite")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    info = read_json(source_root / "meta" / "info.json")
    source_episodes = load_episodes(source_root)
    if args.episode_indices_file is not None:
        selected_old = read_episode_indices(Path(args.episode_indices_file))
    else:
        if args.num_episodes is None:
            raise ValueError("--num-episodes is required unless --episode-indices-file is provided")
        selected_old = list(range(args.start_episode, args.start_episode + args.num_episodes))
    selected = source_episodes[source_episodes["episode_index"].isin(selected_old)].copy()
    if len(selected) != len(selected_old):
        found = set(int(value) for value in selected["episode_index"].tolist())
        missing = sorted(set(selected_old) - found)
        raise ValueError(f"Requested {len(selected_old)} episodes, found {len(selected)}; missing={missing[:10]}")

    features = info["features"]
    schema = arrow_schema(features)
    all_stats: list[dict[str, dict[str, np.ndarray]]] = []
    episode_rows: list[dict[str, Any]] = []
    frames_to_write: list[pd.DataFrame] = []
    pending_bytes = 0
    file_idx = 0
    global_frame = 0

    for new_ep_idx, (_, ep_row) in enumerate(selected.sort_values("episode_index").iterrows()):
        old_ep_idx = int(ep_row["episode_index"])
        src_data = source_root / DEFAULT_DATA_PATH.format(
            chunk_index=int(ep_row["data/chunk_index"]),
            file_index=int(ep_row["data/file_index"]),
        )
        df = pd.read_parquet(src_data)
        df = df[df["episode_index"] == old_ep_idx].copy().reset_index(drop=True)
        length = len(df)
        if length != int(ep_row["length"]):
            raise ValueError(f"Episode {old_ep_idx} has {length} frames, metadata says {ep_row['length']}")

        if frames_to_write and pending_bytes + df.memory_usage(deep=True).sum() > args.data_file_size_mb * 1024 * 1024:
            write_data(frames_to_write, output_root, file_idx, schema)
            frames_to_write = []
            pending_bytes = 0
            file_idx += 1

        df["episode_index"] = new_ep_idx
        df["index"] = np.arange(global_frame, global_frame + length, dtype=np.int64)
        frames_to_write.append(df[list(features.keys())])
        pending_bytes += int(df.memory_usage(deep=True).sum())

        ep_stats = normalize_stats(ep_row, info, length)
        all_stats.append(ep_stats)
        episode_rows.append(
            {
                "episode_index": new_ep_idx,
                "tasks": ep_row["tasks"],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": file_idx,
                "dataset_from_index": global_frame,
                "dataset_to_index": global_frame + length,
                "source_episode_index": old_ep_idx,
                **flatten_dict({"stats": ep_stats}),
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
        )
        global_frame += length

    if frames_to_write:
        write_data(frames_to_write, output_root, file_idx, schema)

    new_info = dict(info)
    new_info["repo_id"] = args.repo_id
    new_info["total_episodes"] = len(episode_rows)
    new_info["total_frames"] = global_frame
    new_info["splits"] = {"train": f"0:{len(episode_rows)}"}
    new_info["data_files_size_in_mb"] = args.data_file_size_mb
    write_info(new_info, output_root)
    shutil.copy(source_root / "meta" / "tasks.parquet", output_root / "meta" / "tasks.parquet")

    episode_dataset = Dataset.from_list(episode_rows)
    ep_path = output_root / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    episode_dataset.to_parquet(ep_path)
    write_stats(aggregate_stats(all_stats), output_root)
    print(f"Saved {len(episode_rows)} episodes / {global_frame} frames to {output_root}")


if __name__ == "__main__":
    main()
