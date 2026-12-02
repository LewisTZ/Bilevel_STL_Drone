"""
Paper figures (PDF) from the raw data in results/data/, no simulation needed.

Tasks: FG, Circle, GF, Until, RandA, Maze
Figures (--figs):
  robustness      safety robustness over time                                    -> figures/<task>/seed<N>_robustness.pdf
  goal_distance   distance to each sub-task region + table of selected times     -> figures/<task>/seed<N>_goal_distance.pdf
  realtime        control cycle time (real-time performance)                     -> figures/<task>/seed<N>_realtime.pdf
  traj3d          3D flight path                                                 -> figures/<task>/seed<N>_traj3d.pdf
  train           six training curves (each can also be drawn alone)             -> figures/<task>/train_<name>.pdf
                  train_return  train_success  train_goals  train_safe  train_entropy  train_loss_critic
  ablation        ablation of RandA / Maze (data of record_sim_videos.py --ablation) -> figures/ablation/<task>/:
                  stage<s>_<method>_robustness.pdf / _goal_distance.pdf (all seeds), ablation_success_rate.pdf,
                  ablation_table.pdf, ablation_summary.csv; methods: rl = high level only, mppi = low level only,
                  full = full framework

Usage:
  python plot_script.py                                          # all tasks, all figures except ablation
  python plot_script.py --tasks Until                            # all figures of Until
  python plot_script.py --tasks Until --figs robustness          # only the robustness curve of Until
  python plot_script.py --tasks Circle GF --figs goal_distance realtime
  python plot_script.py --tasks FG --figs train                  # the six training curves of FG
  python plot_script.py --tasks FG --figs train_success          # only the training success rate
  python plot_script.py --tasks RandA Maze --figs ablation       # ablation figures
  python plot_script.py --data <data dir> --out <output dir>

Other seeds: export the data of that seed with record_sim_videos.py first, then select it with --seeds, e.g.
  python record_sim_videos.py --tasks Until --seed 3 --no-plot
  python plot_script.py --tasks Until --seeds 3 --figs robustness

Style: sizes, fonts and colors are the constants below; each figure has its own plot_ function.
"""
import argparse
import csv
import json
import os
import re
import shutil

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
TASKS = ["FG", "Circle", "GF", "Until", "RandA", "Maze"]
SEED_FIGS = ["robustness", "goal_distance", "realtime", "traj3d"]
TRAIN = {"return": "Episode return", "success": "STL success (%)", "goals": "Tasks completed (reach + dwell)",
         "safe": "Safe (%)", "entropy": "Entropy", "loss_critic": "Critic loss"}

FIGSIZE = (7.0, 2.6)                    # canvas of the curve figures (inches)
AX_RECT = (0.100, 0.165, 0.880, 0.715)  # axes [left, bottom, width, height], same for all curve figures so that time axes align
FONT = 9
CYCLE_BUDGET_MS = 20.0
TABLE_ROW_IN = 0.19                     # height of each row of the table below goal_distance (inches)
TABLE_GAP_IN = 0.10
TABLE_PAD_IN = 0.05

C_SAFE = "#262626"
C_CYCLE = "#2a78d6"
C_TRAIN = "#2a78d6"
C_BAD = "#d03b3b"
C_MOVING = "#8c564b"                    # area swept by moving obstacles in the 3D figure
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
GOAL_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:cyan", "tab:brown", "tab:olive"]   # same as the 3D figure


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1,
        "legend.fontsize": FONT - 1.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


# ---------------- reading data ----------------
def _read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [r[k] for r in rows] for k in rows[0]} if rows else {}


def _f(col):
    return np.array([float(v) if v != "" else np.nan for v in col], float)


def load_run(ddir, prefix):
    p = lambda s: os.path.join(ddir, "%s_%s" % (prefix, s))
    rob, rt = _read_csv(p("robustness.csv")), _read_csv(p("realtime.csv"))
    tr, al, gd = _read_csv(p("trajectory.csv")), _read_csv(p("time_allocation.csv")), _read_csv(p("goal_distance.csv"))
    metrics = json.load(open(p("metrics.json")))
    opt = lambda v: float(v) if v != "" else None
    alloc = [{"goal": g, "window": (float(a), float(b)), "critic_t": float(c), "arrival": opt(x), "done": opt(d)}
             for g, a, b, c, x, d in zip(al["goal"], al["window_start_s"], al["window_end_s"], al["critic_t_s"],
                                         al["actual_arrival_s"], al["dwell_done_s"])]
    return {"seed": metrics["seed"], "metrics": metrics, "alloc": alloc,
            "t": _f(rob["t_s"]), "rho_safety": _f(rob["rho_safety_m"]),
            "t_rt": _f(rt["t_s"]), "cycle_ms": _f(rt["cycle_ms"]), "warmup": _f(rt["warmup"]).astype(bool),
            "t_d": _f(gd["t_s"]), "dist": [(k[2:-2], _f(v)) for k, v in gd.items() if k.startswith("d_")],
            "P": np.stack([_f(tr["x_m"]), _f(tr["y_m"]), _f(tr["z_m"])], axis=1)}


def find_runs(ddir, seeds=None, dr=False):
    pat = re.compile(r"^seed(\d+)(_dr)?_robustness\.csv$")
    out = []
    for f in os.listdir(ddir):
        m = pat.match(f)
        if m and bool(m.group(2)) == dr and (seeds is None or int(m.group(1)) in seeds):
            out.append((int(m.group(1)), f[:-len("_robustness.csv")]))
    return [p for _, p in sorted(out)]


def parse_seeds(spec):
    if spec is None:
        return None
    seeds = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return set(seeds)


def region_colors(scene):
    return {"G%d" % (i + 1): ("tab:red" if (g.get("until", False) and i > 0) else GOAL_COLORS[i % len(GOAL_COLORS)])
            for i, g in enumerate(scene["goals"])}


def visit_region(name):
    return name.split(".")[0]                         # GF: G1.2 → G1


def new_fig(plt):
    fig = plt.figure(figsize=FIGSIZE)
    return fig, fig.add_axes(AX_RECT)


def save(plt, fig, path):
    fig.savefig(path)                                 # no cropping, so all figures keep the same proportions
    plt.close(fig)


# ---------------- figures ----------------
def plot_robustness(plt, r, xlim, path):
    # figure: seed<N>_robustness.pdf -- safety robustness (distance to obstacles / walls − vehicle radius) over time
    fig, ax = new_fig(plt)
    ax.plot(r["t"], r["rho_safety"], color=C_SAFE, lw=1.3)
    ax.axhline(0, color=C_BAD, ls="--", lw=1.0)
    lo, hi = min(0.0, np.nanmin(r["rho_safety"])), np.nanmax(r["rho_safety"])
    ax.set_ylim(lo - 0.05 * (hi - lo) - 0.02, hi + 0.08 * (hi - lo))
    ax.set_xlim(*xlim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Safety robustness (m)")
    save(plt, fig, path)


def plot_goal_distance(plt, r, xlim, colors, path):
    # figure: seed<N>_goal_distance.pdf -- top: signed distance to each sub-task region (colors as Gi in the 3D figure; ordinary sub-tasks only within their time window,
    #     GF over the whole run; dotted line = t_k selected by the high level, dot = actual arrival); bottom: table of the high-level selected times
    from matplotlib.lines import Line2D
    W, H0 = FIGSIZE
    left, bottom, axw, axh = AX_RECT[0] * W, AX_RECT[1] * H0, AX_RECT[2] * W, AX_RECT[3] * H0
    table_h = TABLE_ROW_IN * (len(r["alloc"]) + 2)
    H = TABLE_PAD_IN + table_h + TABLE_GAP_IN + H0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, (TABLE_PAD_IN + table_h + TABLE_GAP_IN + bottom) / H, axw / W, axh / H])
    ax_tab = fig.add_axes([left / W, TABLE_PAD_IN / H, axw / W, table_h / H])

    shown = []
    for name, d in r["dist"]:
        wins = [a["window"] for a in r["alloc"] if visit_region(a["goal"]) == name]
        if len(wins) == 1:
            d = np.where((r["t_d"] >= wins[0][0]) & (r["t_d"] <= wins[0][1]), d, np.nan)
        ax.plot(r["t_d"], d, color=colors[name], lw=1.3)
        shown.append(d)
    dist = dict(r["dist"])
    for a in r["alloc"]:
        c = colors[visit_region(a["goal"])]
        ax.axvline(a["critic_t"], color=c, ls=":", lw=1.0)
        ax.text(a["critic_t"], 1.01, a["goal"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=c, fontsize=FONT - 2)
        if a["arrival"] is not None:
            y = np.interp(a["arrival"], r["t_d"], dist[visit_region(a["goal"])])
            ax.plot([a["arrival"]], [y], "o", color=c, ms=4.5, mec="white", mew=0.7, zorder=5)
    ax.axhline(0, color=INK2, lw=0.8)
    vals = np.concatenate(shown)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.30 * (hi - lo))
    ax.set_xlim(*xlim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance to region (m)")
    handles = [Line2D([], [], color=colors[name], lw=1.3, label=name) for name, _ in r["dist"]]
    handles += [Line2D([], [], color=INK2, ls=":", lw=1.0, label=r"high-level selected $t_k$"),
                Line2D([], [], color=INK2, marker="o", ls="", ms=4.5, mec="white", label="actual arrival")]
    ax.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=True, framealpha=0.9, edgecolor=GRID,
              columnspacing=1.0, handletextpad=0.4, handlelength=1.6)

    fmt = lambda v, f="%.2f": "-" if v is None else f % v
    header = ["Sub-task", "Time\nwindow (s)", "High-level\nselected $t_k$ (s)", "Actual\narrival (s)",
              "Completed\n(s)", "Arrival $-$ $t_k$\n(s)"]
    rows = [[a["goal"], "[%g, %g]" % a["window"], fmt(a["critic_t"]), fmt(a["arrival"]), fmt(a["done"]),
             fmt(None if a["arrival"] is None else a["arrival"] - a["critic_t"], "%+.3f")] for a in r["alloc"]]
    ax_tab.axis("off")
    tb = ax_tab.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center", bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(FONT - 1.5)
    for (i, _), cell in tb.get_celld().items():
        cell.set_height((2.0 if i == 0 else 1.0) / (len(rows) + 2))
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_text_props(color=INK, fontweight="bold" if i == 0 else "normal")
        if i == 0:
            cell.set_facecolor("#f1f0ec")
    save(plt, fig, path)


def plot_realtime(plt, r, xlim, path):
    # figure: seed<N>_realtime.pdf -- time of each control cycle (RL + MPPI), red dashed line = 20 ms budget
    from matplotlib.lines import Line2D
    fig, ax = new_fig(plt)
    keep = ~r["warmup"]
    t, c = r["t_rt"][keep], r["cycle_ms"][keep]
    ax.plot(t, c, color=C_CYCLE, lw=0.8)
    over = c > CYCLE_BUDGET_MS
    if over.any():
        ax.plot(t[over], c[over], "o", color=C_BAD, ms=4, mec="white", mew=0.6, zorder=5)
    ax.axhline(CYCLE_BUDGET_MS, color=C_BAD, ls="--", lw=1.0)
    ax.set_ylim(0, max(CYCLE_BUDGET_MS * 1.25, float(c.max()) * 1.08))
    ax.set_xlim(*xlim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Control cycle (ms)")
    handles = [Line2D([], [], color=C_CYCLE, lw=1.0, label="RL + MPPI per cycle"),
               Line2D([], [], color=C_BAD, ls="--", lw=1.0, label="20 ms budget (50 Hz)")]
    if over.any():
        handles.append(Line2D([], [], color=C_BAD, marker="o", ls="", ms=4, mec="white", label="> 20 ms"))
    ax.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=True, framealpha=0.9, edgecolor=GRID)
    save(plt, fig, path)


def _box_faces(c, h):
    x0, x1, y0, y1, z0, z1 = c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1], c[2] - h[2], c[2] + h[2]
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    return [[v[i] for i in f] for f in [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                                        [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]]


def plot_traj3d(plt, scene, run, path):
    # figure: seed<N>_traj3d.pdf -- 3D flight trajectory (black) + floor projection (gray), scene, obstacles, goal regions Gi, as best_rollout
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    room = scene["room"]
    lo = np.array([room["x"][0], room["y"][0], room["z"][0]], float)
    hi = np.array([room["x"][1], room["y"][1], room["z"][1]], float)
    with plt.rc_context({"axes.grid": True, "axes.spines.top": True, "axes.spines.right": True}):
        fig = plt.figure(figsize=(6.0, 5.4))
        ax = fig.add_subplot(111, projection="3d")
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(corners[i] != corners[j]) == 1:
                ax.plot(*zip(corners[i], corners[j]), color="gray", lw=0.8, ls="--")
    th = np.linspace(0, 2 * np.pi, 30)
    for ob in scene["obstacles"]:
        if ob["type"] == "cylinder":
            T, Z = np.meshgrid(th, np.array(ob["z_range"], float))
            ax.plot_surface(ob["center"][0] + ob["radius"] * np.cos(T), ob["center"][1] + ob["radius"] * np.sin(T), Z,
                            color="dimgray", alpha=0.45, linewidth=0)
        else:
            ax.add_collection3d(Poly3DCollection(_box_faces(ob["center"], [v / 2.0 for v in ob["size"]]),
                                                 facecolor="dimgray", alpha=0.35))
    for ob in scene.get("moving_obstacles") or []:     # moving obstacles: area swept back and forth (light) + center line of the path (dashed)
        (x0, y0), (x1, y1) = ob["path"]
        r, (z0, z1) = ob["radius"], ob["z_range"]
        d = np.array([x1 - x0, y1 - y0], float)
        d /= max(np.linalg.norm(d), 1e-9)
        n = np.array([-d[1], d[0]]) * r
        a, b = np.array([x0, y0]) - d * r, np.array([x1, y1]) + d * r
        q = [a + n, b + n, b - n, a - n]
        v = [[*c, z0] for c in q] + [[*c, z1] for c in q]
        ax.add_collection3d(Poly3DCollection([[v[i] for i in f] for f in [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                                                                         [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]],
                                             facecolor=C_MOVING, edgecolor=C_MOVING, alpha=0.12, linewidth=0.5))
        zm = 0.5 * (max(z0, lo[2]) + min(z1, hi[2]))
        ax.plot([x0, x1], [y0, y1], [zm, zm], color=C_MOVING, ls="--", lw=1.5)
    colors = region_colors(scene)
    u, w = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, np.pi, 10))
    for i, g in enumerate(scene["goals"]):
        c, name = np.array(g["center"], float), "G%d" % (i + 1)
        col = colors[name]
        if "motion" in g:
            R, om = g["motion"]["radius"], g["motion"]["omega"]
            ax.plot(c[0] + R * np.cos(th * 4), c[1] + R * np.sin(th * 4), np.full(30, c[2]), color=col, ls="--", lw=1.5)
            ax.plot([c[0], c[0]], [c[1], c[1]], [lo[2], c[2]], color=col, ls=":", lw=1)
            ax.text(c[0], c[1], c[2] + g.get("radius", 0) + 0.12, "%s (z=%.1f, %.2f rad/s)" % (name, c[2], om),
                    color=col, fontsize=8, ha="center")
            continue
        if "size" in g:
            h = [v / 2.0 for v in g["size"]]
            ax.add_collection3d(Poly3DCollection(_box_faces(c, h), facecolor=col, edgecolor=col, alpha=0.25))
            top = h[2]
        else:
            r = g["radius"]
            ax.plot_surface(c[0] + r * np.cos(u) * np.sin(w), c[1] + r * np.sin(u) * np.sin(w), c[2] + r * np.cos(w),
                            color=col, alpha=0.5, linewidth=0)
            top = r
        ax.plot([c[0], c[0]], [c[1], c[1]], [lo[2], c[2]], color=col, ls=":", lw=1)
        ax.text(c[0], c[1], c[2] + top + 0.12, "%s (z=%.1f)" % (name, c[2]), color=col, fontsize=8, ha="center")
    st = scene["start"]
    ax.scatter(*st, marker="^", color="k", s=40)
    ax.text(st[0], st[1], st[2] + 0.15, "start", fontsize=8)
    P = run["P"]
    ax.plot(P[:, 0], P[:, 1], np.full(len(P), lo[2]), color="silver", lw=1)
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color="k", lw=2.0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.view_init(elev=28, azim=-60)
    rho = run["metrics"]["rho"]
    ax.set_title("robustness = %s" % ("nan" if rho is None else "%.3f" % rho), fontsize=FONT)
    fig.savefig(path)
    plt.close(fig)


def plot_train(plt, hist, key, path):
    # figure: train_<key>.pdf -- training curves (one each for return / success / goals / safe / entropy / loss_critic), x axis = iteration
    fig, ax = new_fig(plt)
    it, y = _f(hist["iter"]), _f(hist[key])
    ax.plot(it, y, color=C_TRAIN, lw=1.2)
    stage = _f(hist["stage"])
    for k in np.where(np.diff(stage) != 0)[0]:
        ax.axvline(it[k + 1], color=INK2, ls=":", lw=1.0)
    ax.set_xlim(it[0], it[-1])
    ax.set_xlabel("Iteration")
    ax.set_ylabel(TRAIN[key])
    save(plt, fig, path)


# ---------------- ablation ----------------
ABL_MODES = [("rl", "High-level planner only"), ("mppi", "Low-level controller only"), ("full", "Full framework")]
C_MODES = {"rl": "#2a78d6", "mppi": "#eb6834", "full": "#1baf7a"}
C_FAIL = "#d03b3b"


def _ok(r):
    return bool(r["metrics"]["success"])


def plot_ablation_robustness(plt, runs, xlim, path):
    # figure: ablation/<task>/stage<s>_<method>_robustness.pdf -- safety robustness of all seeds of one configuration and method (success solid, failure red dashed)
    from matplotlib.lines import Line2D
    fig, ax = new_fig(plt)
    for r in runs:
        ok = _ok(r)
        ax.plot(r["t"], r["rho_safety"], color=C_SAFE if ok else C_FAIL, ls="-" if ok else "--", lw=0.8,
                alpha=0.45 if ok else 0.7)
    ax.axhline(0, color=C_BAD, ls="--", lw=1.0)
    vals = np.concatenate([r["rho_safety"] for r in runs])
    lo, hi = min(0.0, np.nanmin(vals)), np.nanmax(vals)
    ax.set_ylim(lo - 0.05 * (hi - lo) - 0.02, hi + 0.08 * (hi - lo))
    ax.set_xlim(*xlim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Safety robustness (m)")
    n_ok = sum(_ok(r) for r in runs)
    ax.legend(handles=[Line2D([], [], color=C_SAFE, lw=1.0, label="successful runs (%d)" % n_ok),
                       Line2D([], [], color=C_FAIL, ls="--", lw=1.0, label="failed runs (%d)" % (len(runs) - n_ok))],
              loc="upper right", ncol=2, frameon=True, framealpha=0.9, edgecolor=GRID)
    save(plt, fig, path)


def plot_ablation_distance(plt, runs, xlim, colors, path):
    # figure: ablation/<task>/stage<s>_<method>_goal_distance.pdf -- distance to each sub-task region for all seeds of one configuration and method (colors as Gi in the 3D figure,
    #     only within each time window; success solid, failure dashed)
    from matplotlib.lines import Line2D
    fig, ax = new_fig(plt)
    shown = []
    for r in runs:
        ok = _ok(r)
        for name, d in r["dist"]:
            wins = [a["window"] for a in r["alloc"] if visit_region(a["goal"]) == name]
            if len(wins) == 1:
                d = np.where((r["t_d"] >= wins[0][0]) & (r["t_d"] <= wins[0][1]), d, np.nan)
            ax.plot(r["t_d"], d, color=colors[name], ls="-" if ok else "--", lw=0.8, alpha=0.45 if ok else 0.7)
            shown.append(d)
    ax.axhline(0, color=INK2, lw=0.8)
    vals = np.concatenate(shown)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.30 * (hi - lo))
    ax.set_xlim(*xlim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance to region (m)")
    n_ok = sum(_ok(r) for r in runs)
    handles = [Line2D([], [], color=colors[name], lw=1.3, label=name) for name, _ in runs[0]["dist"]]
    handles += [Line2D([], [], color=INK2, lw=1.0, label="successful (%d)" % n_ok),
                Line2D([], [], color=INK2, ls="--", lw=1.0, label="failed (%d)" % (len(runs) - n_ok))]
    ax.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=True, framealpha=0.9, edgecolor=GRID,
              columnspacing=1.0, handletextpad=0.4, handlelength=1.6)
    save(plt, fig, path)


def ablation_stats(results, labels):
    """Per method x configuration: runs, successes, success rate, mean / std of rho of successful runs, runs with collisions"""
    rows = []
    for mode, name in ABL_MODES:
        for st in sorted(labels, key=int):
            runs = results.get((st, mode), [])
            if not runs:
                continue
            rho = np.array([r["metrics"]["rho"] for r in runs if _ok(r)], float)
            rows.append({"method": name, "mode": mode, "stage": int(st), "config": labels[st], "runs": len(runs),
                         "success": sum(_ok(r) for r in runs), "success_rate": 100.0 * np.mean([_ok(r) for r in runs]),
                         "rho_mean": float(rho.mean()) if len(rho) else None,
                         "rho_std": float(rho.std()) if len(rho) else None,
                         "collision_runs": sum(r["metrics"]["collisions"] > 0 for r in runs)})
    return rows


def plot_ablation_success(plt, rows, labels, path):
    # figure: ablation/<task>/ablation_success_rate.pdf -- success rate of the three methods in each configuration
    fig, ax = new_fig(plt)
    st = sorted(labels, key=int)
    x = np.arange(len(st))
    for j, (mode, name) in enumerate(ABL_MODES):          # methods slightly offset with different markers, so equal success rates do not hide each other
        y = [next((r["success_rate"] for r in rows if r["mode"] == mode and r["stage"] == int(s)), np.nan) for s in st]
        ax.plot(x + (j - 1) * 0.04, y, "-" + "os^"[j], color=C_MODES[mode], lw=1.6, ms=6, mec="white", mew=1.0,
                label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[s] for s in st])
    ax.set_xlim(-0.3, len(st) - 0.7)
    ax.set_ylim(-5, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Success rate (%)")
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.9, edgecolor=GRID)
    save(plt, fig, path)


def plot_ablation_table(plt, rows, labels, n_seeds, path):
    # figure: ablation/<task>/ablation_table.pdf -- success rate, rho of successful runs (mean +- std), runs with collisions
    st = sorted(labels, key=int)
    header = ["Method", "Metric"] + [labels[s] for s in st]
    body = []
    for mode, name in ABL_MODES:
        get = lambda s: next((r for r in rows if r["mode"] == mode and r["stage"] == int(s)), None)
        body.append([name, "SR [%]"] + [("%.0f" % get(s)["success_rate"]) if get(s) else "-" for s in st])
        body.append(["", "ρ (successful)"] + [("%.3f ± %.3f" % (get(s)["rho_mean"], get(s)["rho_std"]))
                                               if get(s) and get(s)["rho_mean"] is not None else "..." for s in st])
        body.append(["", "collision runs"] + [("%d / %d" % (get(s)["collision_runs"], get(s)["runs"])) if get(s) else "-"
                                              for s in st])
    W = FIGSIZE[0]
    H = TABLE_ROW_IN * (len(body) + 1) + 0.15
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([AX_RECT[0], 0.03, AX_RECT[2], 0.94])
    ax.axis("off")
    rest = (1.0 - 0.27 - 0.17) / len(st)
    tb = ax.table(cellText=body, colLabels=header, loc="upper center", cellLoc="center", bbox=[0, 0, 1, 1],
                  colWidths=[0.27, 0.17] + [rest] * len(st))
    tb.auto_set_font_size(False)
    tb.set_fontsize(FONT - 1.5)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_text_props(color=INK, fontweight="bold" if i == 0 or j == 0 else "normal")
        if i == 0:
            cell.set_facecolor("#f1f0ec")
    fig.text(AX_RECT[0], 0.0, "%d seeds per method and configuration; ρ averaged over successful runs" % n_seeds,
             fontsize=FONT - 2, color=INK2, va="bottom")
    save(plt, fig, path)


def ablation_figures(plt, adir, odir, colors):
    """data/ablation/<task>/ -> figures/ablation/<task>/: curves of each configuration x method, success-rate curve, table (and ablation_summary.csv)"""
    meta = json.load(open(os.path.join(adir, "ablation.json")))
    labels = {str(k): v for k, v in meta["stages"].items()}
    os.makedirs(odir, exist_ok=True)
    results = {}
    for st in labels:
        for mode, _ in ABL_MODES:
            d = os.path.join(adir, "stage%s" % st, mode)
            if os.path.isdir(d):
                results[(st, mode)] = [load_run(d, p) for p in find_runs(d)]
    allruns = [r for v in results.values() for r in v]
    if not allruns:
        return 0
    xlim = (0.0, float(max(r["t"][-1] for r in allruns)))
    for (st, mode), runs in results.items():
        if runs:
            base = os.path.join(odir, "stage%s_%s" % (st, mode))
            plot_ablation_robustness(plt, runs, xlim, base + "_robustness.pdf")
            plot_ablation_distance(plt, runs, xlim, colors, base + "_goal_distance.pdf")
    rows = ablation_stats(results, labels)
    plot_ablation_success(plt, rows, labels, os.path.join(odir, "ablation_success_rate.pdf"))
    plot_ablation_table(plt, rows, labels, max(len(v) for v in results.values()), os.path.join(odir, "ablation_table.pdf"))
    with open(os.path.join(odir, "ablation_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(allruns)


# ---------------- main ----------------
README = """# Figures ↔ raw data ↔ code (plot_script.py)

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
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--seeds", default=None, help="e.g. 0, 3, 0-9; default: all seeds present in the data")
    ap.add_argument("--figs", nargs="+", default=SEED_FIGS + ["train"])
    ap.add_argument("--data", default=os.path.join(SRC, "results", "data"))
    ap.add_argument("--out", default=os.path.join(SRC, "results", "figures"))
    ap.add_argument("--dr", action="store_true", help="plot the runs with --dr (domain randomization)")
    args = ap.parse_args()
    figs = set(args.figs)
    if "train" in figs:
        figs |= {"train_" + k for k in TRAIN}
    plt = setup_mpl()
    import yaml
    for task in args.tasks:
        ddir, odir = os.path.join(args.data, task), os.path.join(args.out, task)
        adir = os.path.join(args.data, "ablation", task)
        if "ablation" in figs and os.path.isfile(os.path.join(adir, "ablation.json")):
            ascene = yaml.safe_load(open(os.path.join(adir, "stage1", "scene.yaml")))
            n = ablation_figures(plt, adir, os.path.join(args.out, "ablation", task), region_colors(ascene))
            print("%s: ablation, %d runs -> %s" % (task, n, os.path.join(args.out, "ablation", task)))
        if not os.path.isdir(ddir):
            print("skipping %s: %s not found" % (task, ddir))
            continue
        os.makedirs(odir, exist_ok=True)
        scene = yaml.safe_load(open(os.path.join(ddir, "scene.yaml")))
        colors = region_colors(scene)
        prefixes = find_runs(ddir, parse_seeds(args.seeds), args.dr)
        runs = [load_run(ddir, p) for p in prefixes]
        for p, r in zip(prefixes, runs):
            xlim = (0.0, float(max(r["t"][-1], r["t_rt"][-1])))
            if "robustness" in figs:
                plot_robustness(plt, r, xlim, os.path.join(odir, p + "_robustness.pdf"))
            if "goal_distance" in figs:
                plot_goal_distance(plt, r, xlim, colors, os.path.join(odir, p + "_goal_distance.pdf"))
            if "realtime" in figs:
                plot_realtime(plt, r, xlim, os.path.join(odir, p + "_realtime.pdf"))
            if "traj3d" in figs:
                plot_traj3d(plt, scene, r, os.path.join(odir, p + "_traj3d.pdf"))
        hpath = os.path.join(ddir, "training_curves.csv")
        if os.path.isfile(hpath):
            hist = _read_csv(hpath)
            for k in TRAIN:
                if "train_" + k in figs:
                    plot_train(plt, hist, k, os.path.join(odir, "train_%s.pdf" % k))
        print("%s: %d seed(s) → %s" % (task, len(runs), odir))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(README)
    shutil.copy(os.path.abspath(__file__), os.path.join(args.out, os.path.basename(__file__)))


if __name__ == "__main__":
    main()
