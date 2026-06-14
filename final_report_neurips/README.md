# Final Task 2 NeurIPS-Style LaTeX Report

This directory contains the final English report for Final Task 2 in a NeurIPS-style LaTeX format. The report summarizes the LeRobot ACT experiments on CALVIN, including B-only training, ABC mixed training, zero-shot evaluation on D, task-conditioned augmentation, sampled simulator rollout, checkpoint sweep, and gripper diagnostics.

Main files:

- `main.tex`: final report source.
- `main.pdf`: compiled report.
- `references.bib`: bibliography.
- `figures/`: copied figures from `outputs/report/...`.
- `neurips_2024.sty`: lightweight NeurIPS-style course-report formatting package used for local compilation.

Build:

```bash
latexmk -pdf -interaction=nonstopmode main.tex
```

Main output:

```text
main.pdf
```

Primary result sources:

- `../report.md`
- `../todo.md`
- `../outputs/report/offline_metrics_d_uniform200_taskcond/`
- `../outputs/report/calvin_rollout_taskcond_20seq_ep360/`
- `../outputs/report/calvin_rollout_abc_taskcond_7k_20_vs_100seq_ep360/`
