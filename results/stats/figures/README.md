# Figures <-> raw data <-> code (20_task_statistic.py)

| Figure | Raw data (`../data/<task>/`) | Function |
|---|---|---|
| `success_rate.pdf` | `seed<N>_metrics.json` (success) | `plot_success` |
| `<task>/robustness_per_seed.pdf` | `seed<N>_metrics.json` (rho, success) | `plot_robustness` |
| `<task>/control_cycle_max.pdf` | `seed<N>_metrics.json` (control_cycle.total.max) / `seed<N>_realtime.csv` | `plot_cycle` |
| `<task>/time_allocation_table.pdf` | `seed<N>_time_allocation.csv` (critic_t_s, actual_arrival_s) | `plot_time_table` |
| `stats_summary.csv` / `<task>/per_seed.csv` | same as above | `summary_row` / `write_per_seed` |

Usage: see the top of 20_task_statistic.py.
