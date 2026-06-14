#!/usr/bin/env python3
"""Create a minimal CALVIN simulator config directory for official rollout eval.

The official CALVIN evaluator only needs ``<dataset_path>/validation/.hydra/
merged_config.yaml`` to instantiate the simulator for long-horizon rollout.
This script composes that config from the checked-out CALVIN env package, so no
official CALVIN frame dataset is required. The trained ACT policies still use
the assignment-provided ``xiaoma26/calvin-lerobot`` LeRobot dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import hydra
from omegaconf import OmegaConf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calvin-root", default="external/calvin")
    parser.add_argument("--output-root", default="data/calvin_sim/task_D_D")
    parser.add_argument("--scene", default="calvin_scene_D_eval")
    parser.add_argument("--cameras", default="static_and_gripper")
    parser.add_argument("--use-egl", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path.cwd()
    calvin_root = (repo_root / args.calvin_root).resolve()
    conf_dir = calvin_root / "calvin_env" / "conf"
    data_path = calvin_root / "calvin_env" / "data"
    output_dir = (repo_root / args.output_root / "validation" / ".hydra").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with hydra.initialize_config_dir(config_dir=str(conf_dir), job_name="task2_calvin_sim_config"):
        cfg = hydra.compose(
            config_name="config_data_collection",
            overrides=[
                "use_vr=false",
                "record=false",
                f"cameras={args.cameras}",
                f"scene={args.scene}",
            ],
        )

    cfg.data_path = str(data_path)
    cfg.save_dir = str((repo_root / "outputs/calvin_sim").resolve())
    cfg.env.use_egl = bool(args.use_egl)
    cfg.env.show_gui = False
    cfg.env.use_scene_info = True

    out_file = output_dir / "merged_config.yaml"
    OmegaConf.save(cfg, out_file)
    print(out_file)


if __name__ == "__main__":
    main()
