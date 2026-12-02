"""
Multi-seed statistics of the simulation (all six tasks). Simulation calls record_sim_videos.py; raw data are written to
results/stats/data/<task>/, figures to results/stats/figures/.

Statistics and figures:
  success_rate.pdf                    success rate (rho > 0) of each task
  <task>/robustness_per_seed.pdf      STL robustness rho of each seed (minimum over the trajectory) + mean of successful seeds
  <task>/control_cycle_max.pdf        maximum control cycle of each seed, 20 ms budget
  <task>/time_allocation_table.pdf    per seed and sub-task: time t_k selected by the high level / actual arrival
  stats_summary.csv, <task>/per_seed.csv   the numbers above

Usage:
  python 20_task_statistic.py                              # all tasks, seeds 0-19 (seeds with data are skipped), then plot
  python 20_task_statistic.py --plot-only                  # no simulation, plot the existing data
  python 20_task_statistic.py --tasks Maze RandA           # only these tasks
  python 20_task_statistic.py --seeds 0-49                 # 50 seeds
  python 20_task_statistic.py --tasks GF --rerun           # simulate again even if data exist
  python 20_task_statistic.py --run Until=my_until         # model directory (same as record_sim_videos.py)
Style: constants of plot_script.py; each figure has its own plot_ function.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import plot_script as P                                   # noqa: E402

TASKS = ["FG", "Circle", "GF", "Until", "RandA", "Maze"]
ALIASES = {"FG_example": "FG", "Circle_example": "Circle", "GF_example": "GF", "Until_example": "Until", "RandA_example": "RandA", "Maze_example": "Maze"}
TASK_LABEL = {}                              # task names shown in the figures
OUT = os.path.join(SRC, "results", "stats")
C_OK = "#2a78d6"


def parse_seeds(spec):
    seeds = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return seeds


def load_stats(ddir, seeds):
    runs = []
    for s in seeds:
        f = os.path.join(ddir, "seed%d_metrics.json" % s)
        if os.path.isfile(f):
            runs.append(json.load(open(f)))
    return runs


def _seed_axis(ax, runs):
    x = np.arange(len(runs))
    ax.set_xticks(x)
    ax.set_xticklabels([str(m["seed"]) for m in runs])
    ax.set_xlim(-0.7, len(runs) - 0.3)
    ax.set_xlabel("Seed")
    ax.grid(axis="x", visible=False)
    return x


def _num(v, f="%.3f"):
    return "" if v is None else f % v


def plot_success(plt, stats, path):
    # figure: success_rate.pdf -- success rate (rho > 0) of each task, labeled successes/total above the bars
    fig, ax = P.new_fig(plt)
    names = list(stats)
    x = np.arange(len(names))
    n_ok = [sum(bool(m["success"]) for m in stats[t]) for t in names]
    n = [len(stats[t]) for t in names]
    rate = [100.0 * a / b for a, b in zip(n_ok, n)]
    ax.bar(x, rate, width=0.5, color=C_OK)
    for xi, r, a, b in zip(x, rate, n_ok, n):
        ax.text(xi, r + 2, "%d/%d" % (a, b), ha="center", va="bottom", fontsize=P.FONT - 1, color=P.INK)
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABEL.get(t, t) for t in names])
    ax.set_xlim(-0.6, max(len(names), 4) - 0.4)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Task")
    ax.set_ylabel("Success rate (%)")
    P.save(plt, fig, path)


def plot_robustness(plt, runs, path):
    # figure: <task>/robustness_per_seed.pdf -- STL robustness rho of each seed (blue = success, red = failure), dashed = mean of successful seeds
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = P.new_fig(plt)
    x = _seed_axis(ax, runs)
    rho = np.array([np.nan if m["rho"] is None else m["rho"] for m in runs], float)
    ok = np.array([bool(m["success"]) for m in runs])
    ax.bar(x, np.nan_to_num(rho), width=0.6, color=np.where(ok, C_OK, P.C_BAD))
    ax.axhline(0, color=P.INK2, lw=0.8)
    handles = [Patch(color=C_OK, label="successful (%d/%d)" % (ok.sum(), len(ok)))]
    if (~ok).any():
        handles.append(Patch(color=P.C_BAD, label="failed (%d)" % (~ok).sum()))
    if ok.any():
        mean = float(np.nanmean(rho[ok]))
        ax.axhline(mean, color=P.INK, ls="--", lw=1.0)
        handles.append(Line2D([], [], color=P.INK, ls="--", lw=1.0, label="mean of successful = %.3f m" % mean))
    lo, hi = min(0.0, np.nanmin(rho)), max(0.0, np.nanmax(rho))
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.35 * (hi - lo))
    ax.set_ylabel(r"Robustness $\rho$ (m)")
    ax.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=True, framealpha=0.9, edgecolor=P.GRID)
    P.save(plt, fig, path)


def plot_cycle(plt, runs, path):
    # figure: <task>/control_cycle_max.pdf -- maximum control cycle (RL + MPPI) of each seed (step 0 warm-up excluded), red dashed = 20 ms
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = P.new_fig(plt)
    x = _seed_axis(ax, runs)
    mx = np.array([m["control_cycle"]["total"]["max"] for m in runs], float)
    ax.bar(x, mx, width=0.6, color=np.where(mx > P.CYCLE_BUDGET_MS, P.C_BAD, P.C_CYCLE))
    ax.axhline(P.CYCLE_BUDGET_MS, color=P.C_BAD, ls="--", lw=1.0)
    ax.set_ylim(0, max(P.CYCLE_BUDGET_MS * 1.3, float(mx.max()) * 1.1))
    ax.set_ylabel("Max control cycle (ms)")
    ax.legend(handles=[Patch(color=P.C_CYCLE, label="max per seed (largest %.2f ms)" % mx.max()),
                       Line2D([], [], color=P.C_BAD, ls="--", lw=1.0, label="20 ms budget (50 Hz)")],
              loc="upper right", ncol=2, frameon=True, framealpha=0.9, edgecolor=P.GRID)
    P.save(plt, fig, path)


def plot_time_table(plt, runs, path):
    # figure: <task>/time_allocation_table.pdf -- per seed and sub-task: t_k selected by the high level / actual arrival (s), failed seeds in red
    goals = [a["goal"] for a in runs[0]["time_allocation"]]
    f = lambda v: "-" if v is None else "%.2f" % v
    header = ["Seed"] + ["%s\n$t_k$ / arrival (s)" % g for g in goals]
    body = [[str(m["seed"])] + ["%s / %s" % (f(a["critic_t"]), f(a["actual_start"])) for a in m["time_allocation"]]
            for m in runs]
    W = P.FIGSIZE[0]
    H = P.TABLE_ROW_IN * (len(body) + 2) + 0.25
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([P.AX_RECT[0], 0.2 / H, P.AX_RECT[2], 1 - 0.25 / H])
    ax.axis("off")
    rest = (1.0 - 0.08) / len(goals)
    tb = ax.table(cellText=body, colLabels=header, loc="upper center", cellLoc="center", bbox=[0, 0, 1, 1],
                  colWidths=[0.08] + [rest] * len(goals))
    tb.auto_set_font_size(False)
    tb.set_fontsize(P.FONT - (2.5 if len(goals) > 4 else 1.5))
    for (i, j), cell in tb.get_celld().items():
        cell.set_height((2.0 if i == 0 else 1.0) / (len(body) + 2))
        cell.set_edgecolor(P.GRID)
        cell.set_linewidth(0.6)
        bad = i > 0 and not runs[i - 1]["success"]
        cell.set_text_props(color=P.C_BAD if bad else P.INK, fontweight="bold" if i == 0 or j == 0 else "normal")
        if i == 0:
            cell.set_facecolor("#f1f0ec")
    fig.text(P.AX_RECT[0], 0.03 / H, "$t_k$: selected by the high-level Critic + MCMC; arrival: first entry into the "
             "region (start of dwell); red rows: failed seeds", fontsize=P.FONT - 2, color=P.INK2, va="bottom")
    P.save(plt, fig, path)


def summary_row(task, runs):
    rho = np.array([np.nan if m["rho"] is None else m["rho"] for m in runs], float)
    ok = np.array([bool(m["success"]) for m in runs])
    mx = np.array([m["control_cycle"]["total"]["max"] for m in runs], float)
    return {"task": task, "runs": len(runs), "success": int(ok.sum()), "success_rate": 100.0 * ok.mean(),
            "rho_min": float(np.nanmin(rho)), "rho_mean_successful": float(rho[ok].mean()) if ok.any() else None,
            "rho_std_successful": float(rho[ok].std()) if ok.any() else None,
            "cycle_max_ms": float(mx.max()), "cycle_max_mean_ms": float(mx.mean()),
            "seeds_over_20ms": int((mx > P.CYCLE_BUDGET_MS).sum())}


def write_per_seed(runs, path):
    goals = [a["goal"] for a in runs[0]["time_allocation"]]
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "success", "rho_m", "cycle_max_ms"] + [h % g for g in goals for h in ("%s_t_k_s", "%s_arrival_s")])
        for m in runs:
            w.writerow([m["seed"], int(m["success"]), _num(m["rho"], "%.4f"), "%.3f" % m["control_cycle"]["total"]["max"]]
                       + [_num(v) for a in m["time_allocation"] for v in (a["critic_t"], a["actual_start"])])


README = """# Figures <-> raw data <-> code (20_task_statistic.py)

| Figure | Raw data (`../data/<task>/`) | Function |
|---|---|---|
| `success_rate.pdf` | `seed<N>_metrics.json` (success) | `plot_success` |
| `<task>/robustness_per_seed.pdf` | `seed<N>_metrics.json` (rho, success) | `plot_robustness` |
| `<task>/control_cycle_max.pdf` | `seed<N>_metrics.json` (control_cycle.total.max) / `seed<N>_realtime.csv` | `plot_cycle` |
| `<task>/time_allocation_table.pdf` | `seed<N>_time_allocation.csv` (critic_t_s, actual_arrival_s) | `plot_time_table` |
| `stats_summary.csv` / `<task>/per_seed.csv` | same as above | `summary_row` / `write_per_seed` |

Usage: see the top of 20_task_statistic.py.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--seeds", default="0-19", help="e.g. 0-19 (default), 0-49, 0,3,5")
    ap.add_argument("--plot-only", action="store_true", help="no simulation, only plot")
    ap.add_argument("--rerun", action="store_true", help="simulate again also seeds that already have data")
    ap.add_argument("--run", action="append", default=[], metavar="TASK=RUN", help="model directory, same as record_sim_videos.py")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    args.tasks = [ALIASES.get(t, t) for t in args.tasks]
    seeds = parse_seeds(args.seeds)
    data, figs = os.path.join(args.out, "data"), os.path.join(args.out, "figures")

    if not args.plot_only:
        for task in args.tasks:
            todo = seeds if args.rerun else [s for s in seeds if not os.path.isfile(
                os.path.join(data, task, "seed%d_metrics.json" % s))]
            if not todo:
                print("%s: seeds %s already have data, simulation skipped" % (task, args.seeds))
                continue
            cmd = [sys.executable, os.path.join(SRC, "record_sim_videos.py"), "--tasks", task, "--no-plot",
                   "--seeds", ",".join(map(str, todo)), "--out-dir", args.out]
            for r in args.run:
                cmd += ["--run", r]
            subprocess.call(cmd)

    plt = P.setup_mpl()
    stats = {t: load_stats(os.path.join(data, t), seeds) for t in args.tasks}
    stats = {t: r for t, r in stats.items() if r}
    if not stats:
        print("no data: %s" % data)
        return
    os.makedirs(figs, exist_ok=True)
    plot_success(plt, stats, os.path.join(figs, "success_rate.pdf"))
    rows = []
    for task, runs in stats.items():
        tdir = os.path.join(figs, task)
        os.makedirs(tdir, exist_ok=True)
        plot_robustness(plt, runs, os.path.join(tdir, "robustness_per_seed.pdf"))
        plot_cycle(plt, runs, os.path.join(tdir, "control_cycle_max.pdf"))
        plot_time_table(plt, runs, os.path.join(tdir, "time_allocation_table.pdf"))
        write_per_seed(runs, os.path.join(tdir, "per_seed.csv"))
        rows.append(summary_row(task, runs))
        r = rows[-1]
        print("%-7s success %d/%d  rho min %.3f  mean of successful %s  max control cycle %.2f ms -> %s" % (
            task, r["success"], r["runs"], r["rho_min"], _num(r["rho_mean_successful"]), r["cycle_max_ms"], tdir))
    with open(os.path.join(figs, "stats_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(figs, "README.md"), "w") as f:
        f.write(README)
    shutil.copy(os.path.abspath(__file__), os.path.join(figs, os.path.basename(__file__)))


if __name__ == "__main__":
    main()
