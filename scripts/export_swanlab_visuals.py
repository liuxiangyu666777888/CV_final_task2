#!/usr/bin/env python3
"""Export task-2 curves and record them to SwanLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import swanlab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", nargs="+", required=True, help="Items like 'B only=path/to/train_metrics.csv'")
    parser.add_argument("--eval-json", nargs="+", required=True, help="Items like 'B only:1000=path/to/eval.json'")
    parser.add_argument("--output-dir", default="outputs/report")
    parser.add_argument("--project", default="hw3_lerobot_act")
    parser.add_argument("--experiment-name", default="task2_swanlab_visuals")
    parser.add_argument("--eval-dataset", default="local/calvin_d_small")
    parser.add_argument("--mode", choices=["local", "offline", "disabled"], default="offline")
    return parser.parse_args()


def split_item(item: str, sep: str = "=") -> tuple[str, str]:
    if sep not in item:
        raise ValueError(f"Expected KEY{sep}VALUE item, got {item!r}")
    key, value = item.split(sep, 1)
    return key.strip(), value.strip()


def load_train_rows(items: list[str]) -> pd.DataFrame:
    frames = []
    for item in items:
        label, path = split_item(item)
        df = pd.read_csv(path)
        if "step" not in df or "loss" not in df:
            raise ValueError(f"{path} must contain 'step' and 'loss' columns")
        df = df[["step", "loss"]].copy()
        df["model"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_eval_rows(items: list[str]) -> pd.DataFrame:
    rows = []
    for item in items:
        key, path = split_item(item)
        if ":" not in key:
            raise ValueError(f"Eval item key must look like 'MODEL:STEP', got {key!r}")
        model, step_text = key.rsplit(":", 1)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.append(
            {
                "model": model.strip(),
                "step": int(step_text),
                "mean_action_l1": float(data["mean_action_l1"]),
                "num_frames": int(data["num_frames"]),
                "policy_path": data["policy_path"],
            }
        )
    return pd.DataFrame(rows)


def plot_loss(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    for model, group in df.sort_values("step").groupby("model"):
        plt.plot(group["step"], group["loss"], marker="o", linewidth=1.8, label=model)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("ACT Training Loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_eval(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    for model, group in df.sort_values("step").groupby("model"):
        plt.plot(group["step"], group["mean_action_l1"], marker="o", linewidth=1.8, label=model)
    plt.xlabel("Checkpoint step")
    plt.ylabel("Action L1 on unseen D")
    plt.title("Validation Metric Curve")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def log_to_swanlab(args: argparse.Namespace, train_df: pd.DataFrame, eval_df: pd.DataFrame, loss_png: Path, eval_png: Path) -> None:
    run = swanlab.init(
        project=args.project,
        experiment_name=args.experiment_name,
        logdir=str(Path(args.output_dir) / "swanlab"),
        mode=args.mode,
        config={
            "task": "HW3 Task 2 ACT CALVIN",
            "train_models": sorted(train_df["model"].unique().tolist()),
            "eval_dataset": args.eval_dataset,
        },
    )

    for _, row in train_df.sort_values(["step", "model"]).iterrows():
        swanlab.log({f"train/loss/{row['model']}": float(row["loss"])}, step=int(row["step"]))
    for _, row in eval_df.sort_values(["step", "model"]).iterrows():
        swanlab.log({f"validation/action_l1/{row['model']}": float(row["mean_action_l1"])}, step=int(row["step"]))

    swanlab.log(
        {
            "charts/train_loss_curve": swanlab.Image(str(loss_png)),
            "charts/validation_action_l1_curve": swanlab.Image(str(eval_png)),
        }
    )
    run.finish()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_train_rows(args.train_csv)
    eval_df = load_eval_rows(args.eval_json)

    train_df.to_csv(out_dir / "task2_train_loss_curve.csv", index=False)
    eval_df.to_csv(out_dir / "task2_validation_action_l1_curve.csv", index=False)

    loss_png = out_dir / "task2_train_loss_curve.png"
    eval_png = out_dir / "task2_validation_action_l1_curve.png"
    plot_loss(train_df, loss_png)
    plot_eval(eval_df, eval_png)
    log_to_swanlab(args, train_df, eval_df, loss_png, eval_png)

    print(f"Saved {loss_png}")
    print(f"Saved {eval_png}")
    print(f"SwanLab logdir: {out_dir / 'swanlab'}")


if __name__ == "__main__":
    main()
