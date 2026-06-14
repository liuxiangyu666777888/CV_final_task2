#!/usr/bin/env python3
"""Prepare small env-filtered CALVIN raw subsets from a mixed raw split."""

from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


EP_RE = re.compile(r"episode_(\d+)\.npz$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-training", required=True, help="Raw CALVIN training directory")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-b-episodes", type=int, default=100)
    parser.add_argument("--max-abc-episodes-per-env", type=int, default=100)
    parser.add_argument("--required-envs", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def env_from_text(text: object) -> str | None:
    value = str(text).lower()
    patterns = {
        "A": ("scene_a", "env_a", "calvin_scene_a", "environment_a"),
        "B": ("scene_b", "env_b", "calvin_scene_b", "environment_b"),
        "C": ("scene_c", "env_c", "calvin_scene_c", "environment_c"),
        "D": ("scene_d", "env_d", "calvin_scene_d", "environment_d"),
    }
    for env, tokens in patterns.items():
        if any(token in value for token in tokens):
            return env
    match = re.search(r"(?:^|[^a-z])([abcd])(?:[^a-z]|$)", value)
    return match.group(1).upper() if match else None


def as_intervals(value: object) -> list[tuple[int, int]]:
    if isinstance(value, dict):
        for key in ("intervals", "indices", "indx", "frames", "ranges"):
            if key in value:
                return as_intervals(value[key])
        if {"start", "end"} <= set(value):
            return [(int(value["start"]), int(value["end"]))]
        return []

    arr = np.asarray(value)
    if arr.dtype == object and arr.shape == ():
        return as_intervals(arr.item())
    if arr.ndim == 1 and arr.size == 2 and np.issubdtype(arr.dtype, np.number):
        return [(int(arr[0]), int(arr[1]))]
    if arr.ndim == 2 and arr.shape[1] == 2 and np.issubdtype(arr.dtype, np.number):
        return [(int(row[0]), int(row[1])) for row in arr]
    if isinstance(value, (list, tuple)):
        intervals = []
        for item in value:
            intervals.extend(as_intervals(item))
        return intervals
    return []


def load_scene_intervals(scene_info_path: Path) -> list[tuple[int, int, str]]:
    scene_info = np.load(scene_info_path, allow_pickle=True)
    if isinstance(scene_info, np.ndarray) and scene_info.shape == ():
        scene_info = scene_info.item()

    intervals: list[tuple[int, int, str]] = []
    if isinstance(scene_info, dict):
        for key, value in scene_info.items():
            env = env_from_text(key)
            if env is None:
                env = env_from_text(value)
            if env is None:
                continue
            for start, end in as_intervals(value):
                if end < start:
                    start, end = end, start
                intervals.append((start, end, env))

    if not intervals:
        raise ValueError(
            f"Could not parse environment intervals from {scene_info_path}. "
            f"Loaded object type: {type(scene_info)!r}"
        )

    return sorted(intervals)


def env_for_frame(frame_idx: int, intervals: list[tuple[int, int, str]]) -> str | None:
    for start, end, env in intervals:
        if start <= frame_idx <= end:
            return env
    return None


def load_annotation_intervals(training_dir: Path) -> list[tuple[int, int, str]]:
    ann_path = training_dir / "lang_annotations" / "auto_lang_ann.npy"
    annotations = np.load(ann_path, allow_pickle=True).item()
    info = annotations.get("info", {})
    language = annotations.get("language", {})
    indices = info.get("indx") or info.get("indices")
    if indices is None:
        raise KeyError(f"{ann_path} does not contain info['indx'] or info['indices']")

    anns = language.get("ann") or language.get("anns") or []
    tasks = language.get("task") or []
    intervals = []
    for i, pair in enumerate(indices):
        text = None
        if i < len(anns):
            ann = anns[i]
            text = ann[0] if isinstance(ann, (list, tuple, np.ndarray)) else ann
        if text is None and i < len(tasks):
            text = tasks[i]
        intervals.append((int(pair[0]), int(pair[1]), str(text or "calvin task")))
    return intervals


def copy_metadata(src: Path, dst_training: Path) -> None:
    for name in ("scene_info.npy", "ep_lens.npy", "ep_start_end_ids.npy"):
        source = src / name
        if source.exists():
            shutil.copy2(source, dst_training / name)
    ann_src = src / "lang_annotations"
    if ann_src.exists():
        shutil.copytree(ann_src, dst_training / "lang_annotations", dirs_exist_ok=True)


def copy_selected_frames(src: Path, dst_training: Path, intervals: list[tuple[int, int, str]]) -> int:
    needed = set()
    for start, end, _ in intervals:
        needed.update(range(start, end + 1))

    copied = 0
    for frame_idx in sorted(needed):
        source = src / f"episode_{frame_idx:07d}.npz"
        if not source.exists():
            continue
        shutil.copy2(source, dst_training / source.name)
        copied += 1
    return copied


def existing_frame_indices(training_dir: Path) -> set[int]:
    indices = set()
    for path in training_dir.glob("episode_*.npz"):
        match = EP_RE.match(path.name)
        if match is not None:
            indices.add(int(match.group(1)))
    return indices


def count_existing_frames(start: int, end: int, existing: set[int]) -> int:
    return sum(1 for frame_idx in range(start, end + 1) if frame_idx in existing)


def prepare_output(root: Path, overwrite: bool) -> None:
    if root.exists() and overwrite:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    source = Path(args.source_training).expanduser()
    out_root = Path(args.output_root).expanduser()

    scene_intervals = load_scene_intervals(source / "scene_info.npy")
    ann_intervals = load_annotation_intervals(source)
    existing = existing_frame_indices(source)
    if not existing:
        raise FileNotFoundError(f"No episode_*.npz files found in {source}")

    env_counts = Counter(env for _, _, env in scene_intervals)
    ann_by_env: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    unknown = 0
    outside_current_shard = 0
    for start, end, task in ann_intervals:
        if count_existing_frames(start, end, existing) < 2:
            outside_current_shard += 1
            continue
        env = env_for_frame((start + end) // 2, scene_intervals)
        if env is None:
            unknown += 1
            continue
        ann_by_env[env].append((start, end, task))

    print("Scene frame intervals:", dict(env_counts))
    print("Language episodes:", {env: len(items) for env, items in sorted(ann_by_env.items())})
    if unknown:
        print(f"Language episodes without env match: {unknown}")
    if outside_current_shard:
        print(f"Language episodes outside current shard: {outside_current_shard}")

    required = set(args.required_envs)
    missing = [env for env in required if len(ann_by_env.get(env, [])) == 0]
    if missing:
        raise RuntimeError(f"Missing required environments in source split: {missing}")

    prepare_output(out_root, args.overwrite)

    b_intervals = ann_by_env.get("B", [])[: args.max_b_episodes]
    abc_intervals = []
    for env in ("A", "B", "C"):
        abc_intervals.extend(ann_by_env[env][: args.max_abc_episodes_per_env])

    outputs = {}
    for env in ("A", "B", "C"):
        intervals = ann_by_env.get(env, [])[: args.max_abc_episodes_per_env]
        if intervals:
            outputs[f"env_{env}"] = intervals
    if b_intervals:
        outputs["env_B"] = b_intervals
    if abc_intervals:
        outputs["env_ABC"] = sorted(abc_intervals)
    for name, intervals in outputs.items():
        dst_training = out_root / name / "training"
        dst_training.mkdir(parents=True, exist_ok=True)
        copy_metadata(source, dst_training)
        copied = copy_selected_frames(source, dst_training, intervals)
        print(f"{name}: selected_language_episodes={len(intervals)} copied_frames={copied} path={dst_training}")
        if copied == 0:
            raise RuntimeError(f"No frames copied for {name}")


if __name__ == "__main__":
    main()
