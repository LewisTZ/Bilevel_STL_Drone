# Figures ↔ raw data ↔ code (plot_script.py)

| Figure (`<task>/`) | Raw data (`../data/<task>/`) | Function |
|---|---|---|
| `seed<N>_robustness.pdf` | `seed<N>_robustness.csv` (t_s, rho_safety_m) | `plot_robustness` |
| `seed<N>_goal_distance.pdf` | `seed<N>_goal_distance.csv` (t_s, d_Gi_m) + `seed<N>_time_allocation.csv` + `scene.yaml` (colors) | `plot_goal_distance` |
| `seed<N>_realtime.pdf` | `seed<N>_realtime.csv` (t_s, cycle_ms; warmup=1 not drawn) | `plot_realtime` |
| `seed<N>_traj3d.pdf` | `seed<N>_trajectory.csv` + `scene.yaml` + `seed<N>_metrics.json` (rho) | `plot_traj3d` |
| `train_<name>.pdf` | `training_curves.csv` (iter, stage, return, success, goals, safe, entropy, loss_critic) | `plot_train` |
| `../ablation/<task>/stage<s>_<method>_robustness.pdf` / `_goal_distance.pdf` | `../data/ablation/<task>/stage<s>/<method>/seed<N>_*.csv` (all seeds) | `plot_ablation_robustness` / `plot_ablation_distance` |
| `../ablation/<task>/ablation_success_rate.pdf` / `ablation_table.pdf` / `ablation_summary.csv` | `../data/ablation/<task>/stage<s>/<method>/seed<N>_metrics.json` + `ablation.json` (configuration names) | `plot_ablation_success` / `plot_ablation_table` |

Usage: see the top of plot_script.py.
