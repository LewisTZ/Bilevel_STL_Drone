# Ablation figures <-> raw data <-> code

`ablation_script.py` (one PDF per panel):

| Figure (`<task>/`) | Raw data (`../../data/ablation/<task>/`) | Function |
|---|---|---|
| `success_rate_bars.pdf` | `stage<s>/<method>/seed<N>_metrics.json` (success) | `plot_success` |
| `rho_strip.pdf` | same (rho) | `plot_rho` |
| `completion_time_strip.pdf` | same (t_end, successful runs only) | `plot_time` |
| `min_clearance_strip.pdf` | same (min_clear) | `plot_clearance` |
| `traj_stage<s>_3d.pdf` / `traj_stage<s>_xy.pdf` | `stage<s>/<method>/seed<N>_trajectory.csv` + `_metrics.json` + `stage<s>/scene.yaml` | `plot_traj3d` / `plot_trajxy` |
| `traj_all_stage<s>_<method>.pdf` | `stage<s>/<method>/seed<N>_trajectory.csv` (all seeds) | `plot_trajall` |

`plot_script.py --figs ablation`: `stage<s>_<method>_robustness.pdf`, `stage<s>_<method>_goal_distance.pdf`,
`ablation_success_rate.pdf`, `ablation_table.pdf`, `ablation_summary.csv`.
