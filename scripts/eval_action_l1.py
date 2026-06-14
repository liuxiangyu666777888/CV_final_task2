#!/usr/bin/env python3
"""Offline zero-shot CALVIN action metrics on a LeRobotDataset.

This evaluator reports Action L1 plus additional proxy metrics such as MSE,
RMSE, L2, first-step L1, translation/rotation/gripper L1, and per-dimension
Action L1. It does not run CALVIN simulator rollouts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


try:
    from lerobot.datasets import LeRobotDataset
except ImportError:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

try:
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
except ImportError as exc:
    raise ImportError("This evaluator requires a recent LeRobot checkout with ACTPolicy.") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video-backend", default="pyav")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after at least this many dataset frames. Useful for fixed sampled validation.",
    )
    return parser.parse_args()


def delta_timestamps_for_policy(policy: ACTPolicy, fps: int) -> dict[str, list[float]]:
    cfg = policy.config
    return {"action": [i / fps for i in cfg.action_delta_indices]}


def move_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    policy = ACTPolicy.from_pretrained(args.policy_path)
    policy.to(device)
    policy.eval()

    tmp_dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root, video_backend=args.video_backend)
    delta_timestamps = delta_timestamps_for_policy(policy, tmp_dataset.fps)
    dataset = LeRobotDataset(
        args.dataset_repo_id,
        root=args.dataset_root,
        delta_timestamps=delta_timestamps,
        video_backend=args.video_backend,
    )
    try:
        preprocessor, _ = make_pre_post_processors(policy.config, pretrained_path=args.policy_path)
    except Exception:
        preprocessor, _ = make_pre_post_processors(policy.config, dataset_stats=dataset.meta.stats)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    metric_sums = {
        "action_l1_sum": 0.0,
        "action_mse_sum": 0.0,
        "action_l2_sum": 0.0,
        "translation_l1_sum": 0.0,
        "rotation_l1_sum": 0.0,
        "gripper_l1_sum": 0.0,
        "first_step_l1_sum": 0.0,
    }
    per_dim_l1_sum = None
    per_dim_mse_sum = None
    valid_action_steps = 0.0
    valid_first_steps = 0.0
    total_frames = 0
    policy.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="eval action l1")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            batch = move_to_device(batch, device)
            batch = preprocessor(batch)
            actions_hat = policy.predict_action_chunk(batch)
            action = batch["action"]
            valid_step_mask = ~batch["action_is_pad"]
            valid = valid_step_mask.unsqueeze(-1)
            abs_err = torch.abs(action - actions_hat) * valid
            sq_err = (action - actions_hat).pow(2) * valid
            action_dim = int(action.shape[-1])

            valid_steps = float(valid_step_mask.sum().item())
            valid_action_steps += valid_steps
            metric_sums["action_l1_sum"] += float(abs_err.sum().item())
            metric_sums["action_mse_sum"] += float(sq_err.sum().item())
            metric_sums["action_l2_sum"] += float(
                (torch.linalg.vector_norm((action - actions_hat) * valid, ord=2, dim=-1) * valid_step_mask).sum().item()
            )

            metric_sums["translation_l1_sum"] += float(abs_err[..., :3].sum().item())
            if action_dim >= 6:
                metric_sums["rotation_l1_sum"] += float(abs_err[..., 3:6].sum().item())
            if action_dim >= 7:
                metric_sums["gripper_l1_sum"] += float(abs_err[..., 6:7].sum().item())

            first_valid = valid_step_mask[:, 0]
            if bool(first_valid.any().item()):
                first_abs = torch.abs(action[:, 0] - actions_hat[:, 0]) * first_valid.unsqueeze(-1)
                metric_sums["first_step_l1_sum"] += float(first_abs.sum().item())
                valid_first_steps += float(first_valid.sum().item())

            dim_l1 = abs_err.sum(dim=(0, 1)).detach().cpu().numpy()
            dim_mse = sq_err.sum(dim=(0, 1)).detach().cpu().numpy()
            if per_dim_l1_sum is None:
                per_dim_l1_sum = dim_l1
                per_dim_mse_sum = dim_mse
            else:
                per_dim_l1_sum += dim_l1
                per_dim_mse_sum += dim_mse
            batch_size = int(batch["action"].shape[0])
            total_frames += batch_size
            if args.max_frames is not None and total_frames >= args.max_frames:
                break

    denom = max(valid_action_steps, 1.0)
    action_dim = int(policy.config.output_features["action"].shape[0])
    mean_l1 = float(metric_sums["action_l1_sum"] / (denom * action_dim))
    mean_mse = float(metric_sums["action_mse_sum"] / (denom * action_dim))
    mean_rmse = float(np.sqrt(mean_mse))
    mean_l2 = float(metric_sums["action_l2_sum"] / denom)
    per_dim_l1 = (per_dim_l1_sum / denom).tolist() if per_dim_l1_sum is not None else []
    per_dim_mse = (per_dim_mse_sum / denom).tolist() if per_dim_mse_sum is not None else []
    result = {
        "policy_path": args.policy_path,
        "dataset_repo_id": args.dataset_repo_id,
        "dataset_root": args.dataset_root,
        "num_frames": total_frames,
        "num_valid_action_steps": int(valid_action_steps),
        "mean_action_l1": mean_l1,
        "mean_action_mse": mean_mse,
        "mean_action_rmse": mean_rmse,
        "mean_action_l2": mean_l2,
        "mean_first_step_action_l1": float(
            metric_sums["first_step_l1_sum"] / max(valid_first_steps, 1.0) / action_dim
        ),
        "mean_translation_l1": float(metric_sums["translation_l1_sum"] / (denom * min(action_dim, 3))),
        "mean_rotation_l1": float(
            metric_sums["rotation_l1_sum"] / (denom * 3) if action_dim >= 6 else 0.0
        ),
        "mean_gripper_l1": float(metric_sums["gripper_l1_sum"] / denom if action_dim >= 7 else 0.0),
        "per_dim_action_l1": per_dim_l1,
        "per_dim_action_mse": per_dim_mse,
        "batch_size": args.batch_size,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
