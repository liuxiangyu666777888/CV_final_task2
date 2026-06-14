#!/usr/bin/env python3
"""Small wrapper around the official lerobot-train ACT CLI."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path


METRIC_RE = re.compile(
    r"step:(?P<raw_step>\S+)\s+"
    r"smpl:(?P<samples>\S+)\s+"
    r"ep:(?P<episode>\S+)\s+"
    r"epch:(?P<epoch>\S+)\s+"
    r"loss:(?P<loss>\S+)\s+"
    r"grdn:(?P<grad_norm>\S+)\s+"
    r"lr:(?P<lr>\S+)\s+"
    r"updt_s:(?P<update_s>\S+)\s+"
    r"data_s:(?P<data_s>\S+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video-backend", default="pyav")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--save-freq", type=int, default=20_000)
    parser.add_argument("--log-freq", type=int, default=200)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--n-action-steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="hw3_lerobot_act")
    parser.add_argument("--swanlab", action="store_true", help="Reserved for report logging; LeRobot CLI uses wandb directly.")
    parser.add_argument("--log-file", default=None, help="Path for tee'd lerobot-train stdout/stderr")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args passed to lerobot-train")
    return parser.parse_args()


def parse_number(value: str) -> float:
    if value.endswith("K"):
        return float(value[:-1]) * 1_000
    if value.endswith("M"):
        return float(value[:-1]) * 1_000_000
    return float(value)


def write_metrics_csv(log_path: Path, csv_path: Path, log_freq: int) -> None:
    rows = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = METRIC_RE.search(line)
        if match is None:
            continue
        row = match.groupdict()
        row_index = len(rows) + 1
        row["step"] = row_index * log_freq
        for key in ("samples", "episode", "epoch", "loss", "grad_norm", "lr", "update_s", "data_s"):
            row[key] = parse_number(row[key])
        rows.append(row)

    if not rows:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["step", "raw_step", "samples", "episode", "epoch", "loss", "grad_norm", "lr", "update_s", "data_s"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_and_tee(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()

        returncode = process.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "lerobot-train",
        f"--dataset.repo_id={args.dataset_repo_id}",
        f"--dataset.root={args.dataset_root}",
        f"--dataset.video_backend={args.video_backend}",
        "--policy.type=act",
        f"--policy.device={args.device}",
        f"--policy.chunk_size={args.chunk_size}",
        f"--policy.n_action_steps={args.n_action_steps}",
        f"--policy.optimizer_lr={args.lr}",
        f"--policy.optimizer_lr_backbone={args.lr}",
        f"--policy.optimizer_weight_decay={args.weight_decay}",
        "--policy.push_to_hub=false",
        f"--output_dir={args.output_dir}",
        f"--job_name={args.job_name}",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--num_workers={args.num_workers}",
        f"--save_freq={args.save_freq}",
        f"--log_freq={args.log_freq}",
        f"--wandb.enable={str(args.wandb).lower()}",
        f"--wandb.project={args.wandb_project}",
    ]
    if args.extra:
        cmd.extend(args.extra)

    print("Running:")
    print(" ".join(cmd))
    final_log_path = Path(args.log_file) if args.log_file else output_dir / "train.log"
    if args.log_file:
        log_path = final_log_path
    else:
        log_path = output_dir.parent / f"{output_dir.name}.train.log.tmp"

    run_and_tee(cmd, log_path)

    if log_path != final_log_path:
        final_log_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(log_path), final_log_path)

    write_metrics_csv(final_log_path, output_dir / "train_metrics.csv", args.log_freq)


if __name__ == "__main__":
    main()
