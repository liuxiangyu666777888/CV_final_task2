#!/usr/bin/env python3
"""Create compact tables and plots for the report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy()]
    widths = [
        max(len(header), *(len(row[i]) for row in rows)) if rows else len(header)
        for i, header in enumerate(headers)
    ]

    def fmt_row(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(values)) + " |"

    lines = [
        fmt_row(headers),
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in args.eval_json:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        label = "ABC mixed" if "abc" in data["policy_path"].lower() else "B only"
        rows.append(
            {
                "model": label,
                "policy_path": data["policy_path"],
                "eval_dataset": data["dataset_repo_id"],
                "num_frames": data["num_frames"],
                "mean_action_l1": data["mean_action_l1"],
            }
        )

    model_order = {"B only": 0, "ABC mixed": 1}
    df = pd.DataFrame(rows).sort_values("model", key=lambda col: col.map(model_order))
    df.to_csv(out_dir / "zero_shot_d_action_l1.csv", index=False)
    (out_dir / "zero_shot_d_action_l1.md").write_text(dataframe_to_markdown(df), encoding="utf-8")

    plt.figure(figsize=(6, 4))
    plt.bar(df["model"], df["mean_action_l1"], color=["#2f6f9f", "#c84c31"][: len(df)])
    plt.ylabel("Action L1 on unseen D")
    plt.xlabel("Training data")
    plt.title("Zero-shot CALVIN D")
    plt.tight_layout()
    plt.savefig(out_dir / "zero_shot_d_action_l1.png", dpi=200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
