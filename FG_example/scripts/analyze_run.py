#!/usr/bin/env python3
"""
Robustness and real-time analysis of a run log (reads the npz saved by ros2/bilevel_mavros_node.py; needs neither ROS nor JAX, the system python3 is enough)
  Robustness over time: safety robustness ρ_safe(t) = distance to obstacles / walls / floor / ceiling − robot_radius (and its minimum up to t),
                robustness of the current goal ρ_goal(t) = −goal_sdf (positive inside the goal), plus the until margin when there are until-goals;
                the overall STL robustness ρ and its sub-formulas are computed by common/evaluation.py of this task
  Real-time performance over time: time of each control cycle ctrl.step (and its MPPI part), actual control period (interval between two main-loop iterations), compared with the DT_MPPI budget
  Time allocation: arrival time t_vars_s selected by the high level (Critic + MCMC) for each goal at task start, compared with the actual arrival (completion time − dwell)
Usage (in the task folder):
  python3 scripts/analyze_run.py                    # analyze the latest run in results/ros2/
  python3 scripts/analyze_run.py <npz> [<npz> ...]  # analyze the given files
  python3 scripts/analyze_run.py --all [<dir>]      # analyze all npz files in the directory (default results/ros2/) and print a summary table
  --source true|est  position source: simulation ground truth x_true (default, when available) or the MAVROS estimate x
  --scene <yaml>     scene file (default: scene_file recorded in the npz, otherwise models/<model name>/scene.yaml)
Output: *_analysis.png (curves), *_timeseries.csv (per-cycle data), *_time_allocation.csv (time allocation) next to the npz,
      and a summary in the terminal
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

PKG_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TASK = os.path.basename(PKG_DIR)
sys.path.insert(0, PKG_DIR)
from common.config import Cfg  # noqa: E402
from common.evaluation import evaluate_run  # noqa: E402
from common.scene import Scene, goal_sdf, static_sdf  # noqa: E402

BUDGET_MS = Cfg.DT_MPPI * 1000


def text(d, key, default=""):
    return str(d[key]) if key in d.files else default


def find_scene(d, override):
    if override:
        return override
    cands = [text(d, "scene_file")]
    if "model_dir" in d.files:
        model = os.path.basename(text(d, "model_dir").rstrip("/"))
        cands.append(os.path.join(PKG_DIR, "models", model, "scene.yaml"))
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise SystemExit("scene file not found (tried %s), use --scene" % cands)


def run_time(path):
    """Start time of the run: run_YYYYMMDD_HHMMSS from the file name, otherwise the file modification time"""
    m = re.search(r"(\d{8}_\d{6})", os.path.basename(path))
    return time.mktime(time.strptime(m.group(1), "%Y%m%d_%H%M%S")) if m else os.path.getmtime(path)


def stats(v, limit):
    """limit: report the fraction above it. Compute times use the budget itself; the control period jitters around the budget anyway, so budget +10%"""
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {"median": np.median(v), "p95": np.percentile(v, 95), "p99": np.percentile(v, 99), "max": v.max(),
            "limit": limit, "over": 100.0 * np.mean(v > limit)}


def fmt(s):
    return "—" if s is None else "median %.1f / p95 %.1f / p99 %.1f / max %.1f ms, above %.0f ms: %.1f%%" % (
        s["median"], s["p95"], s["p99"], s["max"], s["limit"], s["over"])


def analyze(path, source, scene_override):
    d = np.load(path, allow_pickle=True)
    scene_file = find_scene(d, scene_override)
    sc = Scene(scene_file)
    t = d["t"]
    use_true = source == "true" and "x_true" in d.files and np.isfinite(d["x_true"][:, 0]).all()
    X = d["x_true"] if use_true else d["x"]
    P, V = X[:, :3], X[:, 3:6]
    G = sc.n_goals

    rho_safe = static_sdf(P, sc, np) - sc.robot_radius
    run_min = np.minimum.accumulate(rho_safe)
    k = np.clip(d["goal"].astype(int), 0, G - 1)
    rho_goal = np.empty(len(t))
    for kk in np.unique(k):
        m = k == kk
        rho_goal[m] = -goal_sdf(P[m], int(kk), t[m], sc, np)
    until = {}
    for j in sc.until_idx:
        margin = goal_sdf(P, int(j), t, sc, np).astype(float)
        margin[d["goal"] >= j] = np.nan                     # the until constraint no longer applies once Gj is due
        until[sc.goal_names[j]] = margin

    lat, mppi, per = d["latency_ms"], d["mppi_ms"], d["period_ms"]
    s_lat, s_mppi, s_per = stats(lat, BUDGET_MS), stats(mppi, BUDGET_MS), stats(per, 1.1 * BUDGET_MS)
    done = d["done_times"] if "done_times" in d.files else np.full(G, np.nan)

    try:
        with open(scene_file) as f:
            timeout = float(yaml.safe_load(f)["task"]["timeout"])
        ev = evaluate_run(t, P, V, sc, timeout, sc.horizon)
    except Exception as e:                                  # very short logs (aborted right at the start) may not be computable
        ev = None
        print("  overall evaluation failed: %s" % e)

    base = os.path.splitext(path)[0]
    with open(base + "_timeseries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "rho_safe_m", "rho_safe_min_so_far_m", "goal_index", "goal_name", "rho_goal_m"]
                   + ["until_margin_%s_m" % n for n in until] + ["ctrl_step_ms", "mppi_ms", "period_ms"])
        for i in range(len(t)):
            w.writerow(["%.3f" % t[i], "%.4f" % rho_safe[i], "%.4f" % run_min[i], int(d["goal"][i]),
                        sc.goal_names[k[i]], "%.4f" % rho_goal[i]] + ["%.4f" % until[n][i] for n in until]
                       + ["%.2f" % lat[i], "%.2f" % mppi[i], "%.2f" % per[i]])

    planned = d["t_vars_s"].astype(float) if "t_vars_s" in d.files else None
    arrived = done - sc.goal_dwell                          # actual arrival = dwell start = completion − dwell
    if planned is not None:
        with open(base + "_time_allocation.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["goal", "planned_arrival_s", "actual_arrival_s", "delta_s", "planned_gap_from_prev_s",
                        "dwell_s", "done_s"])
            for i in range(G):
                gap = planned[i] - planned[i - 1] if i else planned[i]
                w.writerow([sc.goal_names[i], "%.3f" % planned[i], "%.3f" % arrived[i],
                            "%.3f" % (arrived[i] - planned[i]), "%.3f" % gap, "%.2f" % sc.goal_dwell[i], "%.3f" % done[i]])

    plot(base + "_analysis.png", path, sc, t, rho_safe, run_min, k, rho_goal, until, done, lat, mppi, per, d, ev,
         "sim truth" if use_true else "MAVROS estimate", planned)

    abort = text(d, "abort_reason")
    n_done = int(np.sum(np.isfinite(done)))
    print("== %s  task %s  model %s  mode %s" % (os.path.basename(path), TASK,
                                         os.path.basename(text(d, "model_dir").rstrip("/")), text(d, "ctrl_mode", "full")))
    print("  scene %s; position source: %s" % (scene_file, "simulation ground truth" if use_true else "MAVROS estimate"))
    if not scene_override and os.path.getmtime(scene_file) > run_time(path) + 60:
        print("  ⚠ the scene file was modified after this run, the geometry may differ; use --scene to give the scene of that time")
    print("  duration %.1f s, completed %d/%d goals%s%s" % (
        t[-1], n_done, G, " (" + ", ".join("%s %.1f s" % (sc.goal_names[i], done[i]) for i in range(G)
                                          if np.isfinite(done[i])) + ")" if n_done else "",
        "; abort reason: " + abort if abort else ""))
    if ev is not None:
        parts = ", ".join("%s %.3f" % (n, v) for n, v in ev["rho_parts"].items())
        rho = ("%.3f" % ev["rho"]) if np.isfinite(ev["rho"]) else "not computable (the trajectory does not cover all time windows, usually an early abort)"
        print("  robustness: overall ρ = %s (%s); sub-formulas: %s" % (rho, "SUCCESS" if ev["success"] else "FAILED", parts))
    i = int(np.argmin(rho_safe))
    print("  minimum safety robustness %.3f m (t = %.1f s)" % (rho_safe[i], t[i]))
    if planned is not None:
        how = "fixed times (MPPI-only mode, not selected by the critic)" if text(d, "ctrl_mode", "full") == "mppi" else "selected by Critic + MCMC"
        print("  time allocation (%s), in s:" % how)
        print("    %-7s %8s %8s %8s %10s" % ("goal", "planned", "actual", "delta", "plan_gap"))
        for i in range(G):
            act = ("%8.2f %+8.2f" % (arrived[i], arrived[i] - planned[i])) if np.isfinite(arrived[i]) \
                else "%8s %8s" % ("-", "-")
            print("    %-7s %8.2f %s %10.2f" % (sc.goal_names[i], planned[i], act,
                                              planned[i] - planned[i - 1] if i else planned[i]))
        print("    (planned = planned arrival, actual = actual arrival = completion − dwell, delta = actual − planned, plan_gap = planned spacing to the previous goal)")
    print("  real-time: ctrl.step %s" % fmt(s_lat))
    print("          of which MPPI %s" % fmt(s_mppi))
    print("          control period %s" % fmt(s_per))
    print("  output: %s_analysis.png, %s_timeseries.csv%s" % (base, base,
                                                         ", %s_time_allocation.csv" % base if planned is not None else ""))
    return {"file": os.path.basename(path), "dur": t[-1], "done": "%d/%d" % (n_done, G),
            "rho": np.nan if ev is None else ev["rho"], "safe_min": rho_safe.min(), "lat": s_lat, "per": s_per,
            "abort": abort}


def plot(png, path, sc, t, rho_safe, run_min, k, rho_goal, until, done, lat, mppi, per, d, ev, src, planned):
    rows = 4 + (1 if until else 0)
    fig, ax = plt.subplots(rows, 1, figsize=(11, 2.2 * rows + 0.6), sharex=True)
    rho_txt = "" if ev is None else "  |  rho = %.3f (%s)" % (ev["rho"], "success" if ev["success"] else "fail")
    fig.suptitle("%s / %s / %s  |  position: %s%s" % (
        TASK, os.path.basename(text(d, "model_dir").rstrip("/")), os.path.basename(path), src, rho_txt), fontsize=10)

    a = ax[0]
    a.plot(t, rho_safe, lw=1, color="tab:blue", label="rho_safe(t)")
    a.plot(t, run_min, lw=1, ls="--", color="tab:gray", label="min so far")
    a.fill_between(t, rho_safe, 0, where=rho_safe < 0, color="tab:red", alpha=0.3)
    a.axhline(0, color="k", lw=0.8)
    a.set_ylabel("safety\nrobustness (m)")
    a.legend(loc="upper right", fontsize=8)

    a = ax[1]
    for kk in np.unique(k):
        y = np.where(k == kk, rho_goal, np.nan)
        a.plot(t, y, lw=1, color=plt.cm.tab10(int(kk) % 10), label=sc.goal_names[kk])
    for i, td in enumerate(done):
        if np.isfinite(td):
            a.axvline(td, color=plt.cm.tab10(i % 10), ls=":", lw=1)
            a.text(td, a.get_ylim()[1], " %s done" % sc.goal_names[i], fontsize=7, va="top")
    if planned is not None:
        for i, tp in enumerate(planned):
            a.plot(tp, 0.0, marker="v", ms=7, color=plt.cm.tab10(i % 10), ls="none",
                   label="planned arrival (critic)" if i == 0 else None)
    a.axhline(0, color="k", lw=0.8)
    a.set_ylabel("current-goal\nrobustness (m)")
    a.legend(loc="lower right", fontsize=7, ncol=min(len(np.unique(k)) + 1, 6))

    r = 2
    if until:
        a = ax[r]
        for n, m in until.items():
            a.plot(t, m, lw=1, label="outside %s" % n)
        a.axhline(0, color="k", lw=0.8)
        a.set_ylabel("until\nmargin (m)")
        a.legend(loc="upper right", fontsize=8)
        r += 1

    a = ax[r]
    a.plot(t, lat, lw=0.7, color="tab:purple", label="ctrl.step")
    a.plot(t, mppi, lw=0.7, color="tab:orange", alpha=0.8, label="MPPI part")
    a.axhline(BUDGET_MS, color="tab:red", ls="--", lw=1, label="budget %.0f ms" % BUDGET_MS)
    a.set_ylabel("compute per\ncycle (ms)")
    a.legend(loc="upper right", fontsize=8)

    a = ax[r + 1]
    a.plot(t, per, lw=0.7, color="tab:green", label="loop period")
    a.axhline(BUDGET_MS, color="tab:red", ls="--", lw=1, label="budget %.0f ms" % BUDGET_MS)
    a.set_ylabel("control\nperiod (ms)")
    a.set_xlabel("task time (s)")
    a.legend(loc="upper right", fontsize=8)

    abort = text(d, "abort_reason")
    if abort:
        for a in ax:
            a.axvline(t[-1], color="tab:red", lw=1.2)
        ax[0].text(t[-1], 0.03, "task stopped ", transform=ax[0].get_xaxis_transform(), color="tab:red", ha="right",
                   va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="robustness and real-time analysis of run logs")
    ap.add_argument("files", nargs="*", help="npz files; without arguments the latest run in results/ros2/ is analyzed")
    ap.add_argument("--all", nargs="?", const=os.path.join(PKG_DIR, "results", "ros2"), metavar="DIR",
                    help="analyze all npz files in the directory (default results/ros2/)")
    ap.add_argument("--source", choices=["true", "est"], default="true")
    ap.add_argument("--scene", default=None)
    args = ap.parse_args()

    if args.all:
        files = sorted(glob.glob(os.path.join(args.all, "*.npz")))
    elif args.files:
        files = args.files
    else:
        files = sorted(glob.glob(os.path.join(PKG_DIR, "results", "ros2", "*.npz")), key=os.path.getmtime)[-1:]
    if not files:
        raise SystemExit("no npz log found")

    rows = []
    for f in files:
        try:
            rows.append(analyze(f, args.source, args.scene))
        except SystemExit:
            raise
        except Exception as e:
            print("== %s: analysis failed: %s" % (os.path.basename(f), e))
    if len(rows) > 1:
        print("\nSummary (ctrl.step / control period columns are median/p99/max ms)")
        print("%-34s %7s %6s %8s %10s %20s %20s  %s" % ("file", "time s", "done", "ρ", "min safe m", "ctrl.step", "control period",
                                                         "abort reason"))
        for r in rows:
            f3 = lambda s: "—" if s is None else "%.1f/%.1f/%.1f" % (s["median"], s["p99"], s["max"])  # noqa: E731
            print("%-34s %7.1f %6s %8.3f %10.3f %20s %20s  %s" % (r["file"], r["dur"], r["done"], r["rho"],
                                                                 r["safe_min"], f3(r["lat"]), f3(r["per"]), r["abort"]))


if __name__ == "__main__":
    main()
