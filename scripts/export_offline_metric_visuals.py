#!/usr/bin/env python3
"""Export offline CALVIN proxy metric tables/plots and log them to SwanLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import swanlab


METRICS = [
    "mean_action_l1",
    "mean_action_mse",
    "mean_action_rmse",
    "mean_action_l2",
    "mean_first_step_action_l1",
    "mean_translation_l1",
    "mean_rotation_l1",
    "mean_gripper_l1",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", nargs="+", required=True, help="Items like 'B-only:1000=path.json'")
    parser.add_argument("--output-dir", default="outputs/report/offline_metrics")
    parser.add_argument("--project", default="hw3_lerobot_act")
    parser.add_argument("--experiment-name", default="task2_offline_metrics")
    parser.add_argument("--mode", choices=["local", "offline", "disabled"], default="offline")
    return parser.parse_args()


def split_item(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise ValueError(f"Expected KEY=VALUE, got {item!r}")
    key, value = item.split("=", 1)
    return key.strip(), value.strip()


def load_rows(items: list[str]) -> pd.DataFrame:
    rows = []
    per_dim_rows = []
    for item in items:
        key, path = split_item(item)
        if ":" not in key:
            raise ValueError(f"Expected key MODEL:STEP, got {key!r}")
        model, step_text = key.rsplit(":", 1)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        row = {
            "model": model,
            "step": int(step_text),
            "num_frames": int(data["num_frames"]),
            "num_valid_action_steps": int(data.get("num_valid_action_steps", 0)),
            "policy_path": data["policy_path"],
        }
        for metric in METRICS:
            row[metric] = float(data[metric])
        rows.append(row)
        for idx, value in enumerate(data.get("per_dim_action_l1", [])):
            per_dim_rows.append({"model": model, "step": int(step_text), "dim": idx, "action_l1": float(value)})
    df = pd.DataFrame(rows)
    per_dim_df = pd.DataFrame(per_dim_rows)
    return df, per_dim_df


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy()]
    widths = [
        max(len(header), *(len(row[i]) for row in rows)) if rows else len(header)
        for i, header in enumerate(headers)
    ]

    def fmt(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(values)) + " |"

    lines = [fmt(headers), "| " + " | ".join("-" * width for width in widths) + " |"]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines) + "\n"


def plot_metric_curves(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    plot_metrics = [
        ("mean_action_l1", "Action L1"),
        ("mean_action_mse", "Action MSE"),
        ("mean_action_rmse", "Action RMSE"),
        ("mean_action_l2", "Action L2"),
    ]
    for ax, (metric, title) in zip(axes.flatten(), plot_metrics, strict=True):
        for model, group in df.sort_values("step").groupby("model"):
            ax.plot(group["step"], group[metric], marker="o", linewidth=1.8, label=model)
        ax.set_title(title)
        ax.set_xlabel("Checkpoint step")
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("Offline D-sampled Metric Curves")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_grouped_metrics(df: pd.DataFrame, output_path: Path) -> None:
    final_df = df[df["step"] == df["step"].max()].copy()
    labels = ["translation", "rotation", "gripper", "first-step"]
    metrics = [
        "mean_translation_l1",
        "mean_rotation_l1",
        "mean_gripper_l1",
        "mean_first_step_action_l1",
    ]
    x = range(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 4.5))
    for offset, (model, group) in zip([-width / 2, width / 2], final_df.groupby("model"), strict=False):
        values = [float(group.iloc[0][metric]) for metric in metrics]
        plt.bar([i + offset for i in x], values, width=width, label=model)
    plt.xticks(list(x), labels)
    plt.ylabel("L1 error")
    plt.title("2k Offline Error by Action Group")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_per_dim(per_dim_df: pd.DataFrame, output_path: Path) -> None:
    final_df = per_dim_df[per_dim_df["step"] == per_dim_df["step"].max()]
    plt.figure(figsize=(8, 4.5))
    width = 0.35
    dims = sorted(final_df["dim"].unique().tolist())
    for offset, (model, group) in zip([-width / 2, width / 2], final_df.groupby("model"), strict=False):
        group = group.sort_values("dim")
        plt.bar([i + offset for i in dims], group["action_l1"], width=width, label=model)
    plt.xticks(dims, [f"a{i}" for i in dims])
    plt.ylabel("Action L1")
    plt.xlabel("Action dimension")
    plt.title("2k Per-dimension Action L1 on D sampled")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def log_swanlab(args: argparse.Namespace, df: pd.DataFrame, pngs: list[Path]) -> None:
    run = swanlab.init(
        project=args.project,
        experiment_name=args.experiment_name,
        logdir=str(Path(args.output_dir) / "swanlab"),
        mode=args.mode,
        config={"metrics": METRICS, "eval_subset": "D sampled 100 batches"},
    )
    for _, row in df.sort_values(["step", "model"]).iterrows():
        payload = {f"offline/{metric}/{row['model']}": float(row[metric]) for metric in METRICS}
        swanlab.log(payload, step=int(row["step"]))
    swanlab.log({f"charts/{png.stem}": swanlab.Image(str(png)) for png in pngs})
    run.finish()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, per_dim_df = load_rows(args.eval_json)

    df.to_csv(out_dir / "offline_metrics.csv", index=False)
    per_dim_df.to_csv(out_dir / "offline_per_dim_action_l1.csv", index=False)
    compact_cols = ["model", "step", "num_frames", *METRICS]
    compact = df[compact_cols].copy()
    for metric in METRICS:
        compact[metric] = compact[metric].map(lambda value: f"{value:.6f}")
    (out_dir / "offline_metrics.md").write_text(dataframe_to_markdown(compact), encoding="utf-8")

    curve_png = out_dir / "offline_metric_curves.png"
    grouped_png = out_dir / "offline_action_group_l1_2k.png"
    per_dim_png = out_dir / "offline_per_dim_action_l1_2k.png"
    plot_metric_curves(df, curve_png)
    plot_grouped_metrics(df, grouped_png)
    plot_per_dim(per_dim_df, per_dim_png)
    log_swanlab(args, df, [curve_png, grouped_png, per_dim_png])
    print(compact.to_string(index=False))
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
