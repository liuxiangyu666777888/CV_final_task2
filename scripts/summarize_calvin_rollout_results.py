#!/usr/bin/env python3
"""Summarize CALVIN simulator rollout JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", nargs="+", required=True, help="Items like B-only=path.json")
    parser.add_argument("--output-dir", default="outputs/report/calvin_rollout")
    return parser.parse_args()


def split_item(item: str) -> tuple[str, Path]:
    if "=" not in item:
        raise ValueError(f"Expected MODEL=path.json, got {item!r}")
    model, path = item.split("=", 1)
    return model, Path(path)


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


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in args.result:
        model, path = split_item(item)
        data = json.loads(path.read_text(encoding="utf-8"))
        row = {
            "model": model,
            "num_sequences": int(data["num_sequences"]),
            "ep_len": int(data["ep_len"]),
            "avg_seq_len": float(data["avg_seq_len"]),
        }
        for key, value in data["chain_success_rate"].items():
            row[f"chain_sr_{key}_of_5"] = float(value)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "calvin_rollout_summary.csv", index=False)

    compact = df.copy()
    for col in compact.columns:
        if col.startswith("chain_sr") or col == "avg_seq_len":
            compact[col] = compact[col].map(lambda value: f"{value:.4f}")
    (out_dir / "calvin_rollout_summary.md").write_text(dataframe_to_markdown(compact), encoding="utf-8")

    plot_df = df.set_index("model")[["avg_seq_len", "chain_sr_1_of_5"]]
    ax = plot_df.plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_title("Sampled CALVIN-D Simulator Rollout")
    ax.set_ylabel("Metric value")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "calvin_rollout_summary.png", dpi=200)
    plt.close()

    print(compact.to_string(index=False))
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
