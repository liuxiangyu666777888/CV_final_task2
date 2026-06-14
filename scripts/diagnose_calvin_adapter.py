#!/usr/bin/env python3
"""Diagnose CALVIN simulator action semantics and LeRobot ACT action scale."""

from __future__ import annotations

import argparse
import json
import sys
import types
from collections import defaultdict
from contextlib import contextmanager
from math import pi
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
CALVIN_ROOT = REPO_ROOT / "external" / "calvin"
for path in [CALVIN_ROOT / "calvin_env", CALVIN_ROOT / "calvin_models"]:
    sys.path.insert(0, str(path))

from calvin_env.envs.play_table_env import get_env  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402


@contextmanager
def temp_seed(seed: int):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


fake_eval_utils = types.ModuleType("calvin_agent.evaluation.utils")
fake_eval_utils.temp_seed = temp_seed
sys.modules.setdefault("calvin_agent.evaluation.utils", fake_eval_utils)
from calvin_agent.evaluation.multistep_sequences import get_sequences  # noqa: E402


def _fnv1_32(value) -> int:
    data = str(value).encode("utf-8")
    h = 0x811C9DC5
    for byte in data:
        h = (h * 0x01000193) & 0xFFFFFFFF
        h ^= byte
    return h


def get_env_state_for_initial_condition(initial_condition):
    robot_obs = np.array(
        [
            0.02586889,
            -0.2313129,
            0.5712808,
            3.09045411,
            -0.02908596,
            1.50013585,
            0.07999963,
            -1.21779124,
            1.03987629,
            2.11978254,
            -2.34205014,
            -0.87015899,
            1.64119093,
            0.55344928,
            1.0,
        ],
        dtype=np.float64,
    )
    block_rot_z_range = (pi / 2 - pi / 8, pi / 2 + pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01])
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01])
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01]),
    ]
    with temp_seed(_fnv1_32(initial_condition.values())):
        np.random.shuffle(block_table)
        scene_obs = np.zeros(24)
        if initial_condition["slider"] == "left":
            scene_obs[0] = 0.28
        if initial_condition["drawer"] == "open":
            scene_obs[1] = 0.22
        if initial_condition["lightbulb"] == 1:
            scene_obs[3] = 0.088
        scene_obs[4] = initial_condition["lightbulb"]
        scene_obs[5] = initial_condition["led"]
        scene_obs[6:9] = (
            block_slider_right
            if initial_condition["red_block"] == "slider_right"
            else block_slider_left
            if initial_condition["red_block"] == "slider_left"
            else block_table[0]
        )
        scene_obs[11] = np.random.uniform(*block_rot_z_range)
        scene_obs[12:15] = (
            block_slider_right
            if initial_condition["blue_block"] == "slider_right"
            else block_slider_left
            if initial_condition["blue_block"] == "slider_left"
            else block_table[1]
            if initial_condition["red_block"] == "table"
            else block_table[0]
        )
        scene_obs[17] = np.random.uniform(*block_rot_z_range)
        scene_obs[18:21] = (
            block_slider_right
            if initial_condition["pink_block"] == "slider_right"
            else block_slider_left
            if initial_condition["pink_block"] == "slider_left"
            else block_table[1]
        )
        scene_obs[23] = np.random.uniform(*block_rot_z_range)
    return robot_obs, scene_obs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--dataset-path", default="data/calvin_sim/task_D_D")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-policy-steps", type=int, default=64)
    parser.add_argument("--action-repeat", type=int, default=10)
    parser.add_argument("--sequence-index", type=int, default=0)
    parser.add_argument("--task-map-json", default=None, help="Enable canonical task one-hot appended to robot_obs.")
    parser.add_argument("--base-state-dim", type=int, default=15)
    return parser.parse_args()


class ACTAdapter:
    def __init__(self, policy_path: str, device: torch.device, task_map_json: str | None = None, base_state_dim: int = 15):
        self.device = device
        self.policy = ACTPolicy.from_pretrained(policy_path)
        self.policy.to(device)
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=policy_path,
        )
        self.task_map = None
        self.base_state_dim = int(base_state_dim)
        if task_map_json is not None:
            task_map_path = Path(task_map_json)
            if not task_map_path.is_absolute():
                task_map_path = REPO_ROOT / task_map_path
            self.task_map = json.loads(task_map_path.read_text(encoding="utf-8"))
        self.policy.reset()

    def reset(self) -> None:
        self.policy.reset()

    def image_to_tensor(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
        return tensor.float().permute(2, 0, 1).unsqueeze(0) / 255.0

    def state_from_obs(self, obs: dict, goal: str | None) -> np.ndarray:
        state = np.asarray(obs["robot_obs"], dtype=np.float32)
        if self.task_map is None:
            return state
        onehot = np.zeros(len(self.task_map), dtype=np.float32)
        if goal is not None and goal in self.task_map:
            onehot[int(self.task_map[goal])] = 1.0
        elif goal is not None:
            raise KeyError(f"Task {goal!r} is not in task map")
        return np.concatenate([state[: self.base_state_dim], onehot]).astype(np.float32)

    def batch_from_obs(self, obs: dict, goal: str | None) -> dict[str, torch.Tensor]:
        batch = {
            "observation.images.top": self.image_to_tensor(obs["rgb_obs"]["rgb_static"]),
            "observation.images.wrist": self.image_to_tensor(obs["rgb_obs"]["rgb_gripper"]),
            "observation.state": torch.as_tensor(self.state_from_obs(obs, goal), dtype=torch.float32, device=self.device).unsqueeze(0),
        }
        return self.preprocessor(batch)

    @torch.no_grad()
    def select_action_raw_and_post(self, obs: dict, goal: str | None) -> tuple[np.ndarray, np.ndarray]:
        batch = self.batch_from_obs(obs, goal)
        raw = self.policy.select_action(batch)
        raw_tensor = raw["action"] if isinstance(raw, dict) else raw
        post = self.postprocessor(raw)
        post_tensor = post["action"] if isinstance(post, dict) else post
        return (
            raw_tensor.squeeze(0).detach().cpu().numpy().astype(float),
            post_tensor.squeeze(0).detach().cpu().numpy().astype(float),
        )


def summarize_actions(actions: list[np.ndarray]) -> dict:
    arr = np.asarray(actions, dtype=float)
    return {
        "count": int(arr.shape[0]),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "abs_mean": np.abs(arr).mean(axis=0).tolist(),
        "frac_abs_gt_1": (np.abs(arr) > 1.0).mean(axis=0).tolist(),
        "gripper_positive_rate": float((arr[:, 6] >= 0).mean()) if arr.shape[1] >= 7 else None,
    }


def reset_to_sequence(env, sequence_index: int):
    initial_state, eval_sequence = get_sequences(sequence_index + 1)[sequence_index]
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    obs = env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    return obs, initial_state, eval_sequence


def action_response_probe(env, sequence_index: int, action_repeat: int) -> list[dict]:
    probes = []
    labels = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
    for dim, label in enumerate(labels):
        for sign in (-1.0, 1.0):
            obs, _, _ = reset_to_sequence(env, sequence_index)
            before = obs["robot_obs"].astype(float)
            action = np.zeros(7, dtype=np.float32)
            action[dim] = sign
            if dim != 6:
                action[6] = 1.0
            for _ in range(action_repeat):
                obs, _, _, _ = env.step(action)
            after = obs["robot_obs"].astype(float)
            delta = after - before
            probes.append(
                {
                    "dim": int(dim),
                    "label": label,
                    "sign": float(sign),
                    "action": action.astype(float).tolist(),
                    "tcp_delta_xyz": delta[:3].tolist(),
                    "tcp_delta_rpy": delta[3:6].tolist(),
                    "gripper_width_delta": float(delta[6]),
                    "gripper_action_after": float(after[14]),
                }
            )
    return probes


def policy_rollout_probe(env, adapter: ACTAdapter, sequence_index: int, num_steps: int) -> dict:
    obs, initial_state, eval_sequence = reset_to_sequence(env, sequence_index)
    goal = eval_sequence[0] if eval_sequence else None
    adapter.reset()
    raw_actions = []
    post_actions = []
    clipped_actions = []
    state_deltas = []
    for _ in range(num_steps):
        before = obs["robot_obs"].astype(float)
        raw, post = adapter.select_action_raw_and_post(obs, goal)
        clipped = post.copy()
        clipped[:6] = np.clip(clipped[:6], -1.0, 1.0)
        clipped[6] = 1.0 if clipped[6] >= 0 else -1.0
        obs, _, _, _ = env.step(clipped.astype(np.float32))
        after = obs["robot_obs"].astype(float)
        raw_actions.append(raw)
        post_actions.append(post)
        clipped_actions.append(clipped)
        state_deltas.append(after[:7] - before[:7])
    return {
        "initial_state": initial_state,
        "eval_sequence": list(eval_sequence),
        "goal": goal,
        "raw_action_summary": summarize_actions(raw_actions),
        "post_action_summary": summarize_actions(post_actions),
        "clipped_action_summary": summarize_actions(clipped_actions),
        "state_delta_summary": {
            key: value
            for key, value in summarize_actions([np.pad(delta, (0, 0)) for delta in state_deltas]).items()
            if key != "gripper_positive_rate"
        },
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    env = get_env(Path(args.dataset_path) / "validation", show_gui=False)
    adapter = ACTAdapter(args.policy_path, device, args.task_map_json, args.base_state_dim)
    try:
        response = action_response_probe(env, args.sequence_index, args.action_repeat)
        policy = policy_rollout_probe(env, adapter, args.sequence_index, args.num_policy_steps)
    finally:
        try:
            env.close()
            env.cid = -1
            env.ownsPhysicsClient = False
        except Exception:
            pass

    grouped = defaultdict(list)
    for item in response:
        grouped[item["label"]].append(item)
    output = {
        "policy_path": args.policy_path,
        "dataset_path": args.dataset_path,
        "sequence_index": args.sequence_index,
        "action_repeat": args.action_repeat,
        "num_policy_steps": args.num_policy_steps,
        "unit_action_response": response,
        "policy_rollout_probe": policy,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Unit action response:")
    for label, items in grouped.items():
        for item in items:
            print(
                f"{label:>7} {item['sign']:+.0f} "
                f"dxyz={np.round(item['tcp_delta_xyz'], 4).tolist()} "
                f"drpy={np.round(item['tcp_delta_rpy'], 4).tolist()} "
                f"dgrip={item['gripper_width_delta']:.4f} grip_action={item['gripper_action_after']:.1f}"
            )
    print("\nPolicy postprocessed action summary:")
    print(json.dumps(policy["post_action_summary"], indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
