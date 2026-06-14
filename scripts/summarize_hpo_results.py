#!/usr/bin/env python3
"""Summarize ACT hyperparameter search runs and export SwanLab visualizations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import swanlab


TRIAL_RE = re.compile(r"bs(?P<batch_size>\d+)_lr(?P<lr>.+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hpo-root", default="outputs/train/hpo_b_val")
    parser.add_argument("--eval-dir", default="outputs/eval/hpo_b_val")
    parser.add_argument("--output-dir", default="outputs/report/hpo_b_val")
    parser.add_argument("--project", default="hw3_lerobot_act")
    parser.add_argument("--experiment-name", default="hpo_b_val_act")
    parser.add_argument("--mode", choices=["local", "offline", "disabled"], default="offline")
    return parser.parse_args()


def trial_config(name: str) -> tuple[int, float]:
    match = TRIAL_RE.search(name)
    if match is None:
        raise ValueError(f"Cannot parse trial directory name: {name}")
    return int(match.group("batch_size")), float(match.group("lr"))


def load_train_rows(hpo_root: Path) -> pd.DataFrame:
    rows = []
    for csv_path in sorted(hpo_root.glob("bs*_lr*/train_metrics.csv")):
        trial = csv_path.parent.name
        batch_size, lr = trial_config(trial)
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            rows.append(
                {
                    "trial": trial,
                    "batch_size": batch_size,
                    "learning_rate": lr,
                    "step": int(row["step"]),
                    "train_loss": float(row["loss"]),
                }
            )
    return pd.DataFrame(rows)


def load_eval_rows(eval_dir: Path) -> pd.DataFrame:
    rows = []
    for json_path in sorted(eval_dir.glob("bs*_lr*_step*.json")):
        stem = json_path.stem
        trial, step_text = stem.rsplit("_step", 1)
        batch_size, lr = trial_config(trial)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "trial": trial,
                "batch_size": batch_size,
                "learning_rate": lr,
                "step": int(step_text),
                "val_action_l1": float(data["mean_action_l1"]),
                "num_frames": int(data["num_frames"]),
                "policy_path": data["policy_path"],
            }
        )
    return pd.DataFrame(rows)


def plot_train_loss(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for trial, group in df.sort_values("step").groupby("trial"):
        label = f"bs={group['batch_size'].iloc[0]}, lr={group['learning_rate'].iloc[0]:.0e}"
        plt.plot(group["step"], group["train_loss"], linewidth=1.5, label=label)
    plt.xlabel("Training step")
    plt.ylabel("Training loss")
    plt.title("HPO Training Loss")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_val_l1(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for trial, group in df.sort_values("step").groupby("trial"):
        label = f"bs={group['batch_size'].iloc[0]}, lr={group['learning_rate'].iloc[0]:.0e}"
        plt.plot(group["step"], group["val_action_l1"], marker="o", linewidth=1.5, label=label)
    plt.xlabel("Checkpoint step")
    plt.ylabel("B-val Action L1")
    plt.title("HPO Validation Action L1")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def write_markdown(eval_df: pd.DataFrame, train_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    final_train = (
        train_df.sort_values("step")
        .groupby("trial", as_index=False)
        .tail(1)[["trial", "train_loss"]]
        .rename(columns={"train_loss": "final_train_loss"})
    )
    summary = eval_df.merge(final_train, on="trial", how="left").sort_values(
        ["val_action_l1", "step", "batch_size", "learning_rate"]
    )
    best = summary.iloc[0]
    table_columns = [
        "trial",
        "batch_size",
        "learning_rate",
        "step",
        "val_action_l1",
        "num_frames",
        "final_train_loss",
    ]
    table = summary[table_columns].copy()
    table["learning_rate"] = table["learning_rate"].map(lambda value: f"{value:.0e}")
    table["val_action_l1"] = table["val_action_l1"].map(lambda value: f"{value:.6f}")
    table["final_train_loss"] = table["final_train_loss"].map(lambda value: f"{value:.3f}")
    markdown_rows = [
        "| " + " | ".join(table_columns) + " |",
        "| " + " | ".join(["---"] * len(table_columns)) + " |",
    ]
    for _, row in table.iterrows():
        markdown_rows.append("| " + " | ".join(str(row[col]) for col in table_columns) + " |")

    lines = [
        "# ACT 超参数搜索结果",
        "",
        "搜索空间：`batch_size ∈ {2,4,8}`，`learning_rate ∈ {3e-6,1e-5,3e-5}`；每个 trial 保存 1000 与 2000 step checkpoint。",
        "",
        f"选择准则：B-val sampled Action L1 最低。最佳组合为 `batch_size={int(best['batch_size'])}`、"
        f"`learning_rate={best['learning_rate']:.0e}`、`step={int(best['step'])}`，"
        f"B-val Action L1={best['val_action_l1']:.6f}。",
        "",
        *markdown_rows,
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return summary


def log_swanlab(args: argparse.Namespace, train_df: pd.DataFrame, eval_df: pd.DataFrame, loss_png: Path, val_png: Path) -> None:
    run = swanlab.init(
        project=args.project,
        experiment_name=args.experiment_name,
        logdir=str(Path(args.output_dir) / "swanlab"),
        mode=args.mode,
        config={
            "task": "HW3 Task 2 ACT hyperparameter search",
            "metric": "B-val sampled Action L1",
            "batch_sizes": sorted(train_df["batch_size"].unique().tolist()),
            "learning_rates": sorted(train_df["learning_rate"].unique().tolist()),
        },
    )
    for _, row in train_df.sort_values(["step", "trial"]).iterrows():
        swanlab.log({f"hpo/train_loss/{row['trial']}": float(row["train_loss"])}, step=int(row["step"]))
    for _, row in eval_df.sort_values(["step", "trial"]).iterrows():
        swanlab.log({f"hpo/val_action_l1/{row['trial']}": float(row["val_action_l1"])}, step=int(row["step"]))
    swanlab.log(
        {
            "charts/hpo_train_loss": swanlab.Image(str(loss_png)),
            "charts/hpo_val_action_l1": swanlab.Image(str(val_png)),
        }
    )
    run.finish()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df = load_train_rows(Path(args.hpo_root))
    eval_df = load_eval_rows(Path(args.eval_dir))
    if train_df.empty or eval_df.empty:
        raise RuntimeError("No HPO train/eval rows found")

    train_csv = out_dir / "hpo_train_loss.csv"
    eval_csv = out_dir / "hpo_val_action_l1.csv"
    summary_csv = out_dir / "hpo_summary.csv"
    train_df.to_csv(train_csv, index=False)
    eval_df.to_csv(eval_csv, index=False)

    loss_png = out_dir / "hpo_train_loss.png"
    val_png = out_dir / "hpo_val_action_l1.png"
    plot_train_loss(train_df, loss_png)
    plot_val_l1(eval_df, val_png)
    summary = write_markdown(eval_df, train_df, out_dir / "hpo_summary.md")
    summary.to_csv(summary_csv, index=False)
    log_swanlab(args, train_df, eval_df, loss_png, val_png)

    best = summary.iloc[0]
    print(
        "best: "
        f"batch_size={int(best['batch_size'])} "
        f"learning_rate={best['learning_rate']:.0e} "
        f"step={int(best['step'])} "
        f"val_action_l1={best['val_action_l1']:.6f}"
    )
    print(f"Saved {summary_csv}")
    print(f"Saved {loss_png}")
    print(f"Saved {val_png}")


if __name__ == "__main__":
    main()
