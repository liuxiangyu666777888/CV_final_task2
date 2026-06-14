#!/usr/bin/env python3
"""Convert annotated CALVIN frame windows into a LeRobotDataset."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


try:
    from lerobot.datasets import LeRobotDataset
except ImportError:  # older checkouts
    from lerobot.datasets.lerobot_dataset import LeRobotDataset


EP_RE = re.compile(r"episode_(\d+)\.npz$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True, help="Items like B=/path/to/training")
    parser.add_argument("--repo-id", required=True, help="LeRobot repo id, e.g. local/calvin_b")
    parser.add_argument("--root", required=True, help="Output local LeRobotDataset root")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--state-key", default="robot_obs")
    parser.add_argument("--action-key", default="rel_actions")
    parser.add_argument(
        "--camera-map",
        nargs="+",
        default=["rgb_static=observation.images.static", "rgb_gripper=observation.images.gripper"],
    )
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("H", "W"), default=[200, 200])
    parser.add_argument("--use-videos", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes-per-env", type=int, default=None)
    parser.add_argument("--unannotated-window", type=int, default=64)
    return parser.parse_args()


def parse_key_value(items: list[str]) -> dict[str, str]:
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected key=value item, got {item!r}")
        key, value = item.split("=", 1)
        result[key] = value
    return result


def episode_index(path: Path) -> int | None:
    match = EP_RE.match(path.name)
    return int(match.group(1)) if match else None


def build_frame_index(split_dir: Path) -> dict[int, Path]:
    frames = {}
    for path in split_dir.glob("episode_*.npz"):
        idx = episode_index(path)
        if idx is not None:
            frames[idx] = path
    if not frames:
        raise FileNotFoundError(f"No episode_*.npz files found in {split_dir}")
    return frames


def load_annotations(split_dir: Path, frame_indices: list[int], window: int) -> list[tuple[int, int, str]]:
    ann_path = split_dir / "lang_annotations" / "auto_lang_ann.npy"
    if not ann_path.exists():
        intervals = []
        for start in range(min(frame_indices), max(frame_indices) + 1, window):
            end = min(start + window - 1, max(frame_indices))
            intervals.append((start, end, "calvin unannotated play window"))
        return intervals

    annotations = np.load(ann_path, allow_pickle=True).item()
    info = annotations.get("info", {})
    language = annotations.get("language", {})
    indices = info.get("indx") or info.get("indices")
    if indices is None:
        raise KeyError(f"{ann_path} does not contain info['indx']")

    anns = language.get("ann") or language.get("anns") or []
    tasks = language.get("task") or []
    intervals = []
    for i, pair in enumerate(indices):
        start, end = int(pair[0]), int(pair[1])
        text = None
        if i < len(anns):
            ann = anns[i]
            text = ann[0] if isinstance(ann, (list, tuple, np.ndarray)) else ann
        if text is None and i < len(tasks):
            text = tasks[i]
        intervals.append((start, end, str(text or "calvin task")))
    return intervals


def normalize_image(array: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    img = np.asarray(array)
    if img.ndim == 3 and img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
        img = np.moveaxis(img, 0, -1)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0.0, 1.0) * 255.0 if img.max() <= 1.5 else np.clip(img, 0, 255)
        img = img.astype(np.uint8)

    h, w = size_hw
    if img.shape[0] != h or img.shape[1] != w:
        img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    return np.ascontiguousarray(img)


def infer_features(sample_path: Path, args: argparse.Namespace, camera_map: dict[str, str]) -> dict:
    sample = np.load(sample_path, allow_pickle=True)
    state = np.asarray(sample[args.state_key], dtype=np.float32).reshape(-1)
    action = np.asarray(sample[args.action_key], dtype=np.float32).reshape(-1)
    h, w = args.image_size

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (int(state.shape[0]),),
            "names": ["state"],
        },
        "action": {
            "dtype": "float32",
            "shape": (int(action.shape[0]),),
            "names": ["action"],
        },
    }
    for _, out_key in camera_map.items():
        features[out_key] = {
            "dtype": "image",
            "shape": (h, w, 3),
            "names": ["height", "width", "channel"],
        }
    return features


def make_frame(
    npz_path: Path,
    task: str,
    env_name: str,
    args: argparse.Namespace,
    camera_map: dict[str, str],
) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    frame = {
        "observation.state": np.asarray(data[args.state_key], dtype=np.float32).reshape(-1),
        "action": np.asarray(data[args.action_key], dtype=np.float32).reshape(-1),
        "task": f"{env_name}: {task}",
    }
    for in_key, out_key in camera_map.items():
        if in_key not in data:
            raise KeyError(f"{npz_path} is missing camera key {in_key!r}")
        frame[out_key] = normalize_image(data[in_key], tuple(args.image_size))
    return frame


def main() -> None:
    args = parse_args()
    sources = {env: Path(path).expanduser() for env, path in parse_key_value(args.sources).items()}
    camera_map = parse_key_value(args.camera_map)
    root = Path(args.root).expanduser()

    if root.exists() and args.overwrite:
        shutil.rmtree(root)
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} already exists. Pass --overwrite to replace it.")

    first_split = next(iter(sources.values()))
    first_index = build_frame_index(first_split)
    first_sample = first_index[min(first_index)]
    features = infer_features(first_sample, args, camera_map)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=root,
        fps=args.fps,
        features=features,
        robot_type="calvin_franka",
        use_videos=args.use_videos,
        image_writer_processes=4,
        image_writer_threads=8,
    )

    total_saved = 0
    try:
        for env_name, split_dir in sources.items():
            frame_index = build_frame_index(split_dir)
            intervals = load_annotations(split_dir, sorted(frame_index), args.unannotated_window)
            if args.max_episodes_per_env is not None:
                intervals = intervals[: args.max_episodes_per_env]

            pbar = tqdm(intervals, desc=f"convert {env_name}")
            for start, end, task in pbar:
                used = 0
                for frame_idx in range(start, end + 1):
                    npz_path = frame_index.get(frame_idx)
                    if npz_path is None:
                        continue
                    dataset.add_frame(make_frame(npz_path, task, env_name, args, camera_map))
                    used += 1
                if used > 1:
                    dataset.save_episode()
                    total_saved += 1
                    pbar.set_postfix(saved=total_saved)
                else:
                    dataset.clear_episode_buffer()
    finally:
        dataset.finalize()

    print(f"Saved {total_saved} LeRobot episodes to {root}")


if __name__ == "__main__":
    main()
