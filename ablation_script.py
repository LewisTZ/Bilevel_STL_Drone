"""
Ablation result figures (one PDF per panel) from the data of record_sim_videos.py --ablation (results/data/ablation/<task>/).
Tasks: RandA, Maze. No simulation needed.
Methods: rl = high-level planner only, mppi = low-level controller only, full = full framework.

Figures (--figs) -> results/figures/ablation/<task>/:
  success     success_rate_bars.pdf             success rate of each configuration x method (bars)
  rho         rho_strip.pdf                     STL robustness rho, one dot per run, bar = median
  time        completion_time_strip.pdf         time at which all sub-tasks are completed (successful runs only)
  clearance   min_clearance_strip.pdf           minimum distance to obstacles of each run
  traj3d      traj_stage<s>_3d.pdf              3D paths of the three methods from the same start
                                                (start = seed with the median rho of the full framework)
  trajxy      traj_stage<s>_xy.pdf              same, top view (moving obstacles / moving goal at the times the
                                                full framework completes its sub-tasks)
  trajall     traj_all_stage<s>_<method>.pdf    all seeds of one configuration and method (top view)

Usage:
  python ablation_script.py                                        # both tasks, all figures
  python ablation_script.py --tasks RandA                          # RandA only
  python ablation_script.py --tasks Maze --figs rho time
  python ablation_script.py --figs traj3d trajxy --stages 3        # path comparison of configuration 3 only
Style: constants below (curve figures follow plot_script.py); each figure has its own plot_ function.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import plot_script as P                                   # noqa: E402

TASKS = ["RandA", "Maze"]
FIGS = ["success", "rho", "time", "clearance", "traj3d", "trajxy", "trajall"]
DATA = os.path.join(SRC, "results", "data", "ablation")
OUT = os.path.join(SRC, "results", "figures", "ablation")
MODES = ["rl", "mppi", "full"]
MODE_NAMES = {"rl": "High-level planner only", "mppi": "Low-level controller only", "full": "Full framework"}
MODE_COLORS = {"rl": "#2a78d6", "mppi": "#eb6834", "full": "#1baf7a"}
DYN_COLOR = "#6250d6"                     # moving obstacles
XY_SIZE = (4.6, 5.3)                      # top-view canvas (inches)
XY_RECT = (0.14, 0.24, 0.80, 0.70)
TRAJ3D_SIZE = (6.0, 5.4)


# ---------------- read data (in the subprocess of the task) ----------------
def load_runs(task, adir, sc, stage, Scene_mod):
    """All runs of one configuration: metrics + path (cut at t_end, 10 Hz) + completion / dwell-start times of the sub-tasks + initial phases of the moving obstacles"""
    rows = []
    for mode in MODES:
        d = os.path.join(adir, "stage%d" % stage, mode)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d), key=lambda x: int(x[4:].split("_")[0]) if x.startswith("seed") else -1):
            if not f.endswith("_metrics.json"):
                continue
            m = json.load(open(os.path.join(d, f)))
            tr = P._read_csv(os.path.join(d, f.replace("_metrics.json", "_trajectory.csv")))
            t = P._f(tr["t_s"])
            X = np.stack([P._f(tr["x_m"]), P._f(tr["y_m"]), P._f(tr["z_m"])], axis=1)
            keep = t <= m["t_end"] + 1e-9
            rows.append({"stage": stage, "mode": mode, "seed": m["seed"], "success": bool(m["success"]),
                         "rho": m["rho"], "t_end": m["t_end"], "min_clear": m["min_clear"],
                         "done": [a["eval_done"] for a in m["time_allocation"]],
                         "dwell_start": [a["eval_start"] for a in m["time_allocation"]],
                         "dyn_s0": dyn_phase(sc, m["seed"], Scene_mod), "traj": X[keep][::5]})
    return rows


def dyn_phase(sc, seed, S):
    """Initial phases of the moving obstacles, same random-number order as in rlmppi.simulate(seed) (3 for the start perturbation, then n_dyn phases)"""
    if not getattr(sc, "n_dyn", 0):
        return None
    rng = np.random.default_rng(seed)
    rng.uniform(-1, 1, 3)
    return S.dyn_init_phase(rng.uniform(0.0, 1.0, sc.n_dyn), sc)


def representative(rows, stage):
    """Seed with the median rho among successful runs of the full framework (among seeds that have results of all three methods)"""
    have = [{r["seed"] for r in rows if r["stage"] == stage and r["mode"] == m} for m in MODES]
    common = sorted(set.intersection(*have))
    ok = sorted([r for r in rows if r["stage"] == stage and r["mode"] == "full" and r["success"]
                 and r["seed"] in common], key=lambda r: r["rho"])
    return ok[len(ok) // 2]["seed"] if ok else (common[0] if common else None)


def stage_tick(stage, label):
    return "Stage %d\n%s" % (stage, label)


# ---------------- summary figures ----------------
def _group_x(i, j, w):
    return i - 0.4 + w * (j + 0.5)


def _legend_above(ax, handles):
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False,
              columnspacing=1.2, handletextpad=0.5)


def plot_success(plt, rows, stages, labels, path):
    # figure: success_rate_bars.pdf -- success rate of each configuration x method, labeled successes/total above the bars
    from matplotlib.patches import Patch
    fig, ax = P.new_fig(plt)
    w = 0.8 / len(MODES)
    for i, s in enumerate(stages):
        for j, m in enumerate(MODES):
            mr = [r for r in rows if r["stage"] == s and r["mode"] == m]
            if not mr:
                continue
            n = sum(r["success"] for r in mr)
            x0 = _group_x(i, j, w)
            ax.bar(x0, 100.0 * n / len(mr), width=w, color=MODE_COLORS[m], edgecolor="white", linewidth=1.5, zorder=2)
            ax.text(x0, 100.0 * n / len(mr) + 2, "%d/%d" % (n, len(mr)), ha="center", va="bottom", color=P.INK,
                    fontsize=P.FONT - 2)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(range(len(stages)), [stage_tick(s, labels[s]) for s in stages])
    ax.set_xlim(-0.5, len(stages) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Success rate (%)")
    _legend_above(ax, [Patch(color=MODE_COLORS[m], label=MODE_NAMES[m]) for m in MODES])
    P.save(plt, fig, path)


def _strip(plt, rows, stages, labels, key, ylabel, path, only_ok=False, ref=None, ref_text="", spec="%.3f"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = P.new_fig(plt)
    rng = np.random.default_rng(0)
    w = 0.8 / len(MODES)
    for i, s in enumerate(stages):
        for j, m in enumerate(MODES):
            v = np.array([r[key] for r in rows if r["stage"] == s and r["mode"] == m and (r["success"] or not only_ok)
                          and r[key] is not None], float)
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            x0 = _group_x(i, j, w)
            ax.scatter(x0 + rng.uniform(-0.3, 0.3, v.size) * w, v, s=9, color=MODE_COLORS[m], alpha=0.65,
                       linewidths=0, zorder=3)
            med = float(np.median(v))
            ax.hlines(med, x0 - 0.4 * w, x0 + 0.4 * w, color=P.INK, linewidth=1.6, zorder=4)
            ax.annotate(spec % med, (x0, med), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        color=P.INK, fontsize=P.FONT - 2.5, zorder=5)
    if ref is not None:
        ax.axhline(ref, color=P.C_BAD, ls="--", lw=1.0, zorder=1)
    ax.set_xticks(range(len(stages)), [stage_tick(s, labels[s]) for s in stages])
    ax.set_xlim(-0.5, len(stages) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    handles = [Patch(color=MODE_COLORS[m], label=MODE_NAMES[m]) for m in MODES]
    handles.append(Line2D([], [], color=P.INK, lw=1.6, label="median"))
    if ref is not None:
        handles.append(Line2D([], [], color=P.C_BAD, ls="--", lw=1.0, label=ref_text))
    _legend_above(ax, handles)
    P.save(plt, fig, path)


def plot_rho(plt, rows, stages, labels, path):
    # figure: rho_strip.pdf -- STL robustness rho (all runs, one dot each, bar = median), red dashed rho = 0
    _strip(plt, rows, stages, labels, "rho", r"STL robustness $\rho$ (m)", path, ref=0.0, ref_text=r"$\rho = 0$")


def plot_time(plt, rows, stages, labels, path):
    # figure: completion_time_strip.pdf -- time at which all sub-tasks are completed (successful runs only)
    _strip(plt, rows, stages, labels, "t_end", "Completion time (s)", path, only_ok=True, spec="%.1f")


def plot_clearance(plt, rows, stages, labels, radius, path):
    # figure: min_clearance_strip.pdf -- minimum distance to obstacles (incl. moving obstacles) of each run, red dashed = robot radius
    _strip(plt, rows, stages, labels, "min_clear", "Min. distance to obstacles (m)", path, ref=radius,
           ref_text="robot radius %.1f m" % radius)


# ---------------- path figures ----------------
def draw_room_xy(ax, sc, s, rp, moving_goal):
    """Scene of the top view: full-height pillars filled, partial-height ones as dashed outlines, boxes, area swept by moving obstacles, goals"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    full = (s["cyl"][:, 3] <= sc.lo[2] + 1e-3) & (s["cyl"][:, 4] >= sc.hi[2] - 1e-3)
    for c, f in zip(s["cyl"], full):
        ax.add_patch(Circle(c[:2], c[2], facecolor="#c3c2b7" if f else "none", edgecolor="#898781",
                            ls="-" if f else ":", lw=0.8, zorder=1))
    for b in s["box"]:
        ax.add_patch(plt.Rectangle(b[:2] - b[3:5], 2 * b[3], 2 * b[4], facecolor="#c3c2b7", edgecolor="#898781",
                                   lw=0.8, zorder=1))
    for j in range(getattr(sc, "n_dyn", 0)):
        ax.fill(*rp.dyn_footprint_xy(s, j), color=DYN_COLOR, alpha=0.12, lw=0, zorder=1)
        ax.plot(s["dyn"][j][[0, 2]], s["dyn"][j][[1, 3]], color=DYN_COLOR, ls=":", lw=1, zorder=1)
    for k in range(sc.n_goals):
        c = rp.goal_color(s, k)
        if moving_goal(k):
            ax.plot(*rp.orbit_xy(s, k), color=c, ls="--", lw=1.2, zorder=4)
            g = s["goals"][k]
        elif hasattr(rp, "goal_center_at"):
            ax.plot(*rp.goal_outline_xy(s, k, t=0.0), color=c, lw=1.5, zorder=4)
            g = rp.goal_center_at(s, k, 0.0)
        else:
            ax.plot(*rp.goal_outline_xy(s, k), color=c, lw=1.5, zorder=4)
            g = s["goals"][k]
        ax.text(g[0], g[1] + 0.45, sc.goal_names[k], color=c, fontsize=P.FONT, ha="center", fontweight="bold",
                zorder=6)
    ax.set_xlim(sc.lo[0], sc.hi[0])
    ax.set_ylim(sc.lo[1], sc.hi[1])
    ax.set_aspect("equal")
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def xy_fig(plt):
    fig = plt.figure(figsize=XY_SIZE)
    return fig, fig.add_axes(XY_RECT)


def plot_traj3d(plt, sc, s, rp, rep, instants_goal, path):
    # figure: traj_stage<s>_3d.pdf -- 3D paths of the three methods from the same start (moving goal drawn when the full framework starts its dwell)
    from matplotlib.lines import Line2D
    with plt.rc_context({"axes.grid": True, "axes.spines.top": True, "axes.spines.right": True}):
        fig = plt.figure(figsize=TRAJ3D_SIZE)
        ax = fig.add_subplot(111, projection="3d")
    if "moving" in rp.draw_scene.__code__.co_varnames:
        rp.draw_scene(ax, s, moving="dynamic")
    else:
        rp.draw_scene(ax, s)
    for k, tk in instants_goal:
        rp.draw_goal_ball(ax, s, k, rp.goal_center_at(s, k, tk), s["lo"][2])
    for m in MODES:
        Pm = rep[m]["traj"]
        ax.plot(Pm[:, 0], Pm[:, 1], Pm[:, 2], color=MODE_COLORS[m], lw=1.6)
    rp.finish(ax, s, "", 28, -60)
    fig.legend(handles=[Line2D([], [], color=MODE_COLORS[m], lw=2, label=MODE_NAMES[m]) for m in MODES],
               loc="lower center", ncol=3, frameon=False, fontsize=P.FONT - 1)
    fig.savefig(path)
    plt.close(fig)


def plot_trajxy(plt, sc, s, rp, S, rep, instants_goal, moving_goal, path):
    # figure: traj_stage<s>_xy.pdf -- top view of the same; moving obstacles / moving goal drawn when the full framework completes (starts the dwell of) a sub-task, time labeled
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch
    fig, ax = xy_fig(plt)
    draw_room_xy(ax, sc, s, rp, moving_goal)
    ref = rep["full"]
    extra = []
    if getattr(sc, "n_dyn", 0):
        placed = []
        for tk in [v for v in ref["done"] if v is not None]:
            for cx, cy, r, *_ in S.dyn_cylinders(tk, ref["dyn_s0"], sc):
                ax.add_patch(Circle((cx, cy), r, facecolor=DYN_COLOR, edgecolor=DYN_COLOR, alpha=0.35, lw=1, zorder=2))
                lx, ly = cx + r + 0.08, cy
                while any(abs(lx - px) < 0.6 and abs(ly - py) < 0.28 for px, py in placed):
                    ly += 0.28
                placed.append((lx, ly))
                ax.text(lx, ly, "%.0f s" % tk, color=DYN_COLOR, fontsize=P.FONT - 2.5, va="center", zorder=6)
        extra = [Patch(color=DYN_COLOR, alpha=0.4, label="moving obstacle when the full framework completes a sub-task"),
                 Patch(color=DYN_COLOR, alpha=0.15, label="area swept by moving obstacles")]
    for k, tk in instants_goal:
        if moving_goal(k):
            c = rp.goal_color(s, k)
            ax.plot(*rp.goal_outline_xy(s, k, t=tk), color=c, lw=1.5, zorder=4)
            g = rp.goal_center_at(s, k, tk)
            ax.text(g[0] + s["goal_r"][k] + 0.08, g[1], "%.0f s" % tk, color=c, fontsize=P.FONT - 2.5, va="center",
                    zorder=6)
            extra = [Line2D([], [], color=P.INK2, lw=1.5, label="moving goal when the full framework starts its dwell"),
                     Line2D([], [], color=P.INK2, lw=1.2, ls="--", label="orbit of the moving goal center")]
    handles = []
    for m in MODES:
        r = rep[m]
        Pm = r["traj"]
        ax.plot(Pm[:, 0], Pm[:, 1], color=MODE_COLORS[m], lw=1.4, zorder=3)
        ax.plot(*Pm[-1, :2], "o", ms=4.5, color=MODE_COLORS[m], mec="white", mew=0.8, zorder=5)
        handles.append(Line2D([], [], color=MODE_COLORS[m], lw=2, label="%s: %s, ρ = %.3f" % (
            MODE_NAMES[m], "success" if r["success"] else "failure", r["rho"])))
    handles += extra + [Line2D([], [], color=P.INK2, marker="o", ls="", ms=4.5, label="end point")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.14, -0.1), frameon=False,
              fontsize=P.FONT - 2, handlelength=1.6)
    fig.savefig(path)
    plt.close(fig)


def plot_trajall(plt, sc, s, rp, runs, mode, moving_goal, path):
    # figure: traj_all_stage<s>_<method>.pdf -- paths of all seeds of one configuration and method (top view); success = method color solid, failure = gray dashed
    from matplotlib.lines import Line2D
    fig, ax = xy_fig(plt)
    draw_room_xy(ax, sc, s, rp, moving_goal)
    for r in runs:
        Pm = r["traj"]
        ax.plot(Pm[:, 0], Pm[:, 1], color=MODE_COLORS[mode] if r["success"] else P.INK2,
                ls="-" if r["success"] else "--", lw=0.7, alpha=0.55 if r["success"] else 0.7, zorder=3)
    n_ok = sum(r["success"] for r in runs)
    ax.legend(handles=[Line2D([], [], color=MODE_COLORS[mode], lw=1.5,
                              label="%s: successful (%d/%d)" % (MODE_NAMES[mode], n_ok, len(runs))),
                       Line2D([], [], color=P.INK2, lw=1.5, ls="--", label="failed (%d)" % (len(runs) - n_ok))],
              loc="upper left", bbox_to_anchor=(-0.14, -0.1), frameon=False, fontsize=P.FONT - 2)
    fig.savefig(path)
    plt.close(fig)


# ---------------- main ----------------
README = """# Ablation figures <-> raw data <-> code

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
"""


def worker(args, task):
    bdir = os.path.join(SRC, task + "_example")
    sys.path[:0] = [bdir, os.path.join(SRC, task + "_example", "scripts")]
    os.chdir(bdir)
    import common.scene as S
    import room_plot3d as rp
    adir = os.path.join(args.data, task)
    odir = os.path.join(args.out, task)
    os.makedirs(odir, exist_ok=True)
    meta = json.load(open(os.path.join(adir, "ablation.json")))
    labels = {int(k): v for k, v in meta["stages"].items()}
    stages = sorted(labels)
    scenes, rows = {}, []
    for st in stages:
        sc = scenes[st] = S.Scene(os.path.join(adir, "stage%d" % st, "scene.yaml"))
        rows += load_runs(task, adir, sc, st, S)
    figs = set(args.figs)
    plt = P.setup_mpl()
    if "success" in figs:
        plot_success(plt, rows, stages, labels, os.path.join(odir, "success_rate_bars.pdf"))
    if "rho" in figs:
        plot_rho(plt, rows, stages, labels, os.path.join(odir, "rho_strip.pdf"))
    if "time" in figs:
        plot_time(plt, rows, stages, labels, os.path.join(odir, "completion_time_strip.pdf"))
    if "clearance" in figs:
        plot_clearance(plt, rows, stages, labels, float(scenes[stages[-1]].robot_radius),
                       os.path.join(odir, "min_clearance_strip.pdf"))
    for st in [s for s in stages if args.stages is None or s in args.stages]:
        sc = scenes[st]
        s = rp.arrays_from_scene(sc)
        orbit = s.get("goal_orbit")
        moving_goal = lambda k: orbit is not None and orbit[k][0] > 0 and orbit[k][1] != 0
        sr = [r for r in rows if r["stage"] == st]
        seed = representative(rows, st)
        if seed is not None:
            rep = {m: next(r for r in sr if r["mode"] == m and r["seed"] == seed) for m in MODES}
            inst = [(k, rep["full"]["dwell_start"][k]) for k in range(sc.n_goals)
                    if orbit is not None and orbit[k][0] > 0 and rep["full"]["dwell_start"][k] is not None]
            if "traj3d" in figs:
                plot_traj3d(plt, sc, s, rp, rep, inst, os.path.join(odir, "traj_stage%d_3d.pdf" % st))
            if "trajxy" in figs:
                plot_trajxy(plt, sc, s, rp, S, rep, inst, moving_goal, os.path.join(odir, "traj_stage%d_xy.pdf" % st))
            print("%s stage %d (%s): representative seed %d" % (task, st, labels[st], seed))
        if "trajall" in figs:
            for m in MODES:
                runs = [r for r in sr if r["mode"] == m]
                if runs:
                    plot_trajall(plt, sc, s, rp, runs, m, moving_goal,
                                 os.path.join(odir, "traj_all_stage%d_%s.pdf" % (st, m)))
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(README)
    print("%s: %d runs → %s" % (task, len(rows), odir))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--figs", nargs="+", default=FIGS, choices=FIGS)
    ap.add_argument("--stages", type=int, nargs="+", default=None, help="draw the path figures only for these configurations (default: all)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)   # internal: one subprocess per task (each has its own common package)
    args = ap.parse_args()
    args.data, args.out = os.path.abspath(args.data), os.path.abspath(args.out)
    if args.worker:
        return worker(args, args.worker)
    for task in args.tasks:
        if not os.path.isfile(os.path.join(args.data, task, "ablation.json")):
            print("skipping %s: %s not found" % (task, os.path.join(args.data, task, "ablation.json")))
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", task, "--data", args.data, "--out", args.out,
               "--figs"] + args.figs
        if args.stages:
            cmd += ["--stages"] + [str(s) for s in args.stages]
        subprocess.call(cmd)


if __name__ == "__main__":
    main()
