"""
Python simulation of the six tasks: raw data -> results/data/<task>/, then plot_script.py draws the figures.
Tasks (folders <task>_example/): FG, Circle, GF, Until (4 m x 3 m x 3 m room), RandA, Maze (10 m x 10 m x 10 m room)

Usage:
  python record_sim_videos.py                                   # all six tasks, seed 0: export data and plot (no video)
  python record_sim_videos.py --tasks Until --seeds 0-19        # Until, 20 seeds
  python record_sim_videos.py --tasks Circle --seed 3           # Circle, seed 3 only
  python record_sim_videos.py --tasks GF --seed 0 --video-seeds 1   # GF seed 0 with video (needs pyvista and ffmpeg)
  python record_sim_videos.py --tasks Maze --dr                 # with domain randomization of the simulated plant
  python record_sim_videos.py --run Until=my_until              # use models/my_until (default: the released model)
  python record_sim_videos.py --no-plot                         # export data only, no figures
  python record_sim_videos.py --ablation                        # ablation of RandA and Maze -> results/data/ablation/<task>/
The exported data contain only the seeds of this run; to redraw figures without simulating use plot_script.py.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
TASKS = ["FG", "Circle", "GF", "Until", "RandA", "Maze"]   # folders <task>_example/
ALIASES = {"FG_example": "FG", "Circle_example": "Circle", "GF_example": "GF", "Until_example": "Until", "RandA_example": "RandA", "Maze_example": "Maze"}
DEFAULT_RUNS = {"FG": "fg1", "Circle": "circle1", "GF": "gf1", "Until": "until1", "RandA": "randa1", "Maze": "maze1"}   # model used when --run is not given
ABL_TASKS = ["RandA", "Maze"]   # tasks with an ablation setup (curriculum configurations)
CYCLE_BUDGET_MS = 20.0                 # 50 Hz control cycle

# video colors
C_OBS = "#7d8590"
C_MOVING = "#8c564b"                   # moving obstacles
C_FLOOR = ("#d9dde3", "#c3c8d0")       # the two colors of the floor checkerboard
C_WALL = "#eef1f5"
C_REF = "#ff8c00"                      # RL reference
C_MPPI = "#22c55e"                     # MPPI optimal prediction
C_DONE_PATH = "#888888"                # trajectory after all goals are done


# ---------------------------------------------------------------------------------------------
# main process: start a subprocess for each task in turn, then summarize and draw figures
# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=TASKS, help="FG Circle GF Until RandA Maze (default: all)")
    ap.add_argument("--seeds", default="0", help="seeds, e.g. 0, 0-9, 0,3,5 (default 0)")
    ap.add_argument("--seed", type=int, default=None, help="run only this seed (same as --seeds N)")
    ap.add_argument("--video-seeds", type=int, default=0, help="record videos for the first N seeds (default 0 = none)")
    ap.add_argument("--no-plot", action="store_true", help="only export raw data, do not call plot_script.py")
    ap.add_argument("--ablation", action="store_true",
                    help="ablation: high-level RL only / low-level MPPI only / full framework x each curriculum stage x --ablation-seeds, data in data/ablation/<task>/")
    ap.add_argument("--ablation-seeds", default="1-20", help="seeds of the ablation (default 1-20)")
    ap.add_argument("--dr", action="store_true", help="domain randomization on the plant (as rlmppi.py --dr)")
    ap.add_argument("--run", action="append", default=[], metavar="TASK=RUN",
                    help="use the model in models/<RUN>/ for a task, can be repeated; default: the latest model directory under models/")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--speed", type=float, default=1.0, help="video playback speed, 1.0 = real time")
    ap.add_argument("--size", default="960x720", help="resolution WxH of each video view")
    ap.add_argument("--chase-back", type=float, default=0.10, help="distance of the chase camera behind the drone (m)")
    ap.add_argument("--chase-up", type=float, default=0.05, help="height of the chase camera above the drone (m), 0 = same height")
    ap.add_argument("--chase-fov", type=float, default=75.0, help="vertical field of view of the chase camera (deg)")
    ap.add_argument("--drone-size", type=float, default=0.035,
                    help="arm length of the drone model (center to rotor, m). The camera is only 0.1 m behind, a larger model would block the view")
    ap.add_argument("--chase-drone-opacity", type=float, default=0.45,
                    help="opacity of the drone model in the chase view (1 = opaque, 0 = hidden)")
    ap.add_argument("--out-dir", default=os.path.join(SRC, "results"))
    ap.add_argument("--max-frames", type=int, default=None, help="render only the first N video frames (for debugging)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)   # internal: the subprocess runs only this task
    args = ap.parse_args()

    runs = dict(r.split("=", 1) for r in args.run)
    if args.seed is not None:
        args.seeds = str(args.seed)
    args.tasks = [ALIASES.get(t, t) for t in args.tasks]
    runs = {ALIASES.get(k, k): v for k, v in runs.items()}
    if args.worker:
        return worker(args, args.worker, runs.get(args.worker))
    if args.ablation and not any(a.startswith("--tasks") for a in sys.argv[1:]):
        args.tasks = list(ABL_TASKS)

    os.makedirs(args.out_dir, exist_ok=True)
    status = []
    for task in args.tasks:
        if task not in TASKS:
            print("skipping %s: unknown task name (available: %s)" % (task, " ".join(TASKS)))
            status.append((task, "folder not found"))
            continue
        print("\n" + "#" * 70 + "\n#  %s\n" % task + "#" * 70, flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", task] + strip_tasks(sys.argv[1:])
        t0 = time.time()
        rc = subprocess.call(cmd)
        status.append((task, "done (%.0f s)" % (time.time() - t0) if rc == 0 else "failed (return code %d)" % rc))
    print("\n" + "=" * 70)
    for task, st in status:
        print("  %-12s %s" % (task, st))
    done = [t for t, st in status if st.startswith("done")]
    sfx = "_dr" if args.dr else ""
    write_overall_summary(args.out_dir, TASKS, sfx)          # summarize all tasks that have results in data/
    if not args.no_plot and done:
        cmd = [sys.executable, os.path.join(SRC, "plot_script.py"), "--data", os.path.join(args.out_dir, "data"),
               "--out", os.path.join(args.out_dir, "figures"), "--tasks"] + done
        if args.ablation:
            cmd += ["--figs", "ablation"]
        if args.dr:
            cmd.append("--dr")
        subprocess.call(cmd)
    print("output directory: %s" % os.path.abspath(args.out_dir))


def strip_tasks(argv):
    out, skip = [], False
    for a in argv:
        if a == "--tasks":
            skip = True
            continue
        if skip and not a.startswith("--"):
            continue
        skip = False
        if not a.startswith("--tasks="):
            out.append(a)
    return out


def parse_seeds(spec):
    """"0-9" / "0,3,5" / "7" / "0-4,10" → list"""
    seeds = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            seeds += list(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def pick_model_dir(models_root, run=None):
    """models/<run> if run is given; otherwise the latest subdirectory of models/ that contains policy.npz (models/ itself if none)"""
    if run:
        return os.path.join(models_root, run)
    cands = [os.path.join(models_root, d) for d in os.listdir(models_root)
             if os.path.isfile(os.path.join(models_root, d, "policy.npz"))]
    if not cands:
        return models_root
    return max(cands, key=lambda d: os.path.getmtime(os.path.join(d, "policy.npz")))


def clean(o):
    """Convert to JSON-serializable types (numpy → python, nan/inf → None)"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    return o


def fmt(v, f="%.3f", none="-"):
    return none if v is None or (isinstance(v, float) and not np.isfinite(v)) else f % v


def latency_stats(ms):
    """Statistics of control cycle times (ms)"""
    ms = np.asarray([v for v in ms if v is not None and np.isfinite(v)], float)
    if len(ms) == 0:
        return None
    return {"n": int(len(ms)), "mean": float(ms.mean()), "std": float(ms.std()), "p50": float(np.percentile(ms, 50)),
            "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99)), "max": float(ms.max()),
            "over_budget": int(np.sum(ms > CYCLE_BUDGET_MS)),
            "over_budget_ratio": float(np.mean(ms > CYCLE_BUDGET_MS))}


# ---------------------------------------------------------------------------------------------
# subprocess: several seeds of one task: simulation + raw data export (+ videos for the first seeds)
# ---------------------------------------------------------------------------------------------
def worker(args, task, run):
    bdir = os.path.join(SRC, task + "_example")
    sys.path.insert(0, bdir)
    sys.path.insert(0, os.path.join(SRC, task + "_example", "scripts"))
    os.chdir(bdir)
    import yaml
    import rlmppi                                   # noqa: E402  (this task folder's own version)
    from common.config import Cfg, MODEL_DIR, scene_for_model
    from common.controller import BilevelController
    from common.evaluation import evaluate_run

    # wrap the controller's step to record the high-level RL and low-level MPPI times of each control cycle (rlmppi.simulate only records the total)
    if not getattr(BilevelController.step, "_timed", False):
        orig_step = BilevelController.step

        def timed_step(self, x, t):
            out = orig_step(self, x, t)
            self.__dict__.setdefault("_timing", []).append((out.get("rl_ms"), out.get("mppi_ms")))
            return out
        timed_step._timed = True
        BilevelController.step = timed_step

    mdir = pick_model_dir(MODEL_DIR, run or DEFAULT_RUNS.get(task))
    scene_file = scene_for_model(mdir)
    timeout = float(yaml.safe_load(open(scene_file))["task"]["timeout"])
    seeds = parse_seeds(args.seeds)
    print("task %s  model %s  scene %s  seeds %s" % (task, os.path.abspath(mdir), scene_file, args.seeds), flush=True)

    tdir = os.path.join(args.out_dir, "data", task)
    os.makedirs(tdir, exist_ok=True)
    shutil.copy(scene_file, os.path.join(tdir, "scene.yaml"))     # for the 3D figure (the scene actually used by the model)
    export_training_curves(os.path.join(mdir, "history.json"), os.path.join(tdir, "training_curves.csv"))
    sfx = "_dr" if args.dr else ""
    # record one frame (RL reference, MPPI prediction) every frame_every control cycles; larger interval for faster playback
    frame_every = max(1, int(round(args.speed / (args.fps * Cfg.DT_MPPI))))
    fps = args.speed / (frame_every * Cfg.DT_MPPI)
    W, H = (int(v) for v in args.size.lower().split("x"))

    if args.ablation:
        if task not in ABL_TASKS:
            print("ablation is set up only for %s; skipping %s" % (", ".join(ABL_TASKS), task))
            return
        return run_ablation(args, task, mdir, rlmppi, Cfg, evaluate_run)
    records, lat_all = [], []
    for n, seed in enumerate(seeds):
        video = n < args.video_seeds
        t0 = time.time()
        ctrl, log = rlmppi.simulate(seed, dr=args.dr, frame_every=frame_every if video else None, model_dir=mdir,
                                    verbose=video)
        rec = make_record(task, seed, mdir, args.dr, ctrl, log, Cfg, evaluate_run, timeout)
        rec["success_rlmppi"] = bool(rlmppi.evaluate(ctrl, log))      # success check of this folder's rlmppi.py
        ts = time_series(ctrl, log, Cfg)
        export_raw(os.path.join(tdir, "seed%d%s" % (seed, sfx)), rec, ts, log, ctrl.scene)
        records.append(rec)
        lat_all.append(ts["cycle_ms"][1:])                            # without step 0 (warm-up)
        print_record(rec, n, len(seeds), time.time() - t0)
        if video:
            from common import sensors
            sens = sensors.from_log(log, Cfg.DT_MPPI)       # attitude (body tilts with the acceleration), for drawing the drone
            base = os.path.join(args.out_dir, "%s_seed%d%s" % (task, seed, sfx))
            render_video(task, ctrl, log, sens, Cfg, base, fps, W, H, args, rec["success_rlmppi"])

    summary = summarize(task, mdir, records)
    summary["control_cycle"]["pooled"] = latency_stats(np.concatenate(lat_all))   # all control cycles of all seeds
    summary["rho_per_seed"] = [r["rho"] for r in records]
    with open(os.path.join(tdir, "summary%s.json" % sfx), "w") as f:
        json.dump(clean(summary), f, indent=2, ensure_ascii=False)
    md = summary_markdown(summary, records)
    with open(os.path.join(tdir, "summary%s.md" % sfx), "w") as f:
        f.write(md)
    print("\n" + md)


def scene_api():
    """Interface differences of common/scene.py between tasks (Maze is the older version: goal_sdf without time, no goal_center, moving obstacles)"""
    import inspect
    import common.scene as S
    gs = S.goal_sdf
    goal_sdf = gs if "t" in inspect.signature(gs).parameters else (lambda p, k, t, sc, xp=np: gs(p, k, sc, xp))
    goal_center = getattr(S, "goal_center", None) or \
        (lambda k, t, sc, xp=np: np.asarray(sc.goals, float)[k] + 0.0 * np.asarray(t, float)[..., None])
    return goal_sdf, goal_center, S


def compat_scene(sc):
    """Default values for attributes missing in the older Scene (static goals, one dwell for all goals)"""
    n = sc.n_goals
    if not hasattr(sc, "goal_dwell"):
        sc.goal_dwell = np.full(n, float(getattr(sc, "dwell", 0.0)), np.float32)
    if not hasattr(sc, "goal_moving"):
        sc.goal_moving = np.zeros(n, bool)
    if not hasattr(sc, "goal_orbit"):
        sc.goal_orbit = np.zeros((n, 3), np.float32)
    return sc


def dyn_sdf_of(sc, log, P, t):
    """Distance to the moving obstacles (None without moving obstacles)"""
    _, _, S = scene_api()
    if getattr(sc, "n_dyn", 0) and hasattr(S, "dyn_sdf"):
        return np.asarray(S.dyn_sdf(P, t, np.asarray(log.get("dyn_s0"), float), sc, np), float)
    return None


ABL_MODES = ["rl", "mppi", "full"]          # high-level RL only / low-level MPPI only / full framework
ABL_POLICY = {"RandA": "policy.npz"}    # used for all stages; the other task uses the snapshot at the end of each stage, policy_stage<s>_*.npz


def stage_label(sc, s):
    """Configuration name: number of moving obstacles, or angular velocity of the moving goal"""
    if hasattr(sc, "n_dyn"):                           # scene with moving obstacles (possibly 0 in this stage)
        n = int(getattr(sc, "n_dyn_active", sc.n_dyn))
        return "%d moving obstacle%s" % (n, "" if n == 1 else "s")
    orb = np.asarray(getattr(sc, "goal_orbit", np.zeros((0, 3))))
    if len(orb) and (orb[:, 0] > 0).any():
        return "ω = %g rad/s" % float(orb[orb[:, 0] > 0][0, 1])
    return "stage %d" % s


def run_ablation(args, task, mdir, rlmppi, Cfg, evaluate_run):
    """
    Ablation (protocol of the STL-BiNPI paper, Sec. IV-D): each curriculum stage (configuration) x three methods x the same seeds;
    the funnel uses the straight-line distance to the goal region surface (euclid, Cfg.FUNNEL_NEAR = inf). Each run exports the same raw data as the main figures
    """
    import inspect
    import yaml
    import stages as B
    from common.scene import Scene
    Cfg.FUNNEL_NEAR = float("inf")                     # must be set before MPPI is first built (jit compilation)
    tdir = os.path.join(args.out_dir, "data", "ablation", task)
    tmp = os.path.join(tdir, "_models")
    seeds = parse_seeds(args.ablation_seeds)
    stages = list(range(1, len(Cfg.CURRICULUM) + 1))
    policy = ABL_POLICY.get(task, "")
    with_policy = "policy" in inspect.signature(B.prepare_stage).parameters
    meta = {"task": task, "model": os.path.basename(os.path.normpath(mdir)), "seeds": args.ablation_seeds,
            "modes": ABL_MODES, "funnel": "euclid", "policy": policy or "policy_stage<s>_*.npz", "stages": {}}
    for st in stages:
        out = B.prepare_stage(st - 1, mdir, tmp, policy) if with_policy else B.prepare_stage(st - 1, mdir, tmp)
        model_dir = out[0]
        scene_file = out[1] if with_policy else out[2]
        sc = Scene(scene_file)
        timeout = float(yaml.safe_load(open(scene_file))["task"]["timeout"])
        sdir = os.path.join(tdir, "stage%d" % st)
        os.makedirs(sdir, exist_ok=True)
        shutil.copy(scene_file, os.path.join(sdir, "scene.yaml"))
        meta["stages"][st] = stage_label(sc, st)
        for mode in ABL_MODES:
            d = os.path.join(sdir, mode)
            os.makedirs(d, exist_ok=True)
            todo = [x for x in seeds if not os.path.exists(os.path.join(d, "seed%d_metrics.json" % x))]
            print("\n==== %s stage %d (%s), %s: %d seeds, %d to run ====" % (task, st, meta["stages"][st], mode,
                                                                          len(seeds), len(todo)), flush=True)
            for n, seed in enumerate(todo):
                t0 = time.time()
                ctrl, log = rlmppi.simulate(seed=seed, verbose=False, model_dir=model_dir, scene_file=scene_file,
                                            mode=mode)
                rec = make_record(task, seed, model_dir, False, ctrl, log, Cfg, evaluate_run, timeout)
                rec.update(stage=st, mode=mode, config=meta["stages"][st])
                export_raw(os.path.join(d, "seed%d" % seed), rec, time_series(ctrl, log, Cfg), log, ctrl.scene)
                print("  [%d/%d] seed %d: %s  ρ=%s  completed %d/%d  min obstacle distance %.3f m  (%.0f s)" % (
                    n + 1, len(todo), seed, "SUCCESS" if rec["success"] else "FAILED", fmt(rec["rho"], "%.3f"),
                    rec["goals_reached"], rec["n_goals"], rec["min_clear"], time.time() - t0), flush=True)
    with open(os.path.join(tdir, "ablation.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    shutil.rmtree(tmp, ignore_errors=True)


def make_record(task, seed, mdir, dr, ctrl, log, Cfg, evaluate_run, timeout):
    """All metrics of one run"""
    sc = ctrl.scene
    t = log["t"] + Cfg.DT_MPPI                      # log["x"] is the state after this step
    X = log["x"]
    import inspect
    compat_scene(sc)
    if "dyn_s0" in inspect.signature(evaluate_run).parameters:     # older interface with moving obstacles
        ev = evaluate_run(t, X[:, :3], X[:, 3:6], sc, timeout, log.get("dyn_s0"), sc.horizon)
    else:
        ev = evaluate_run(t, X[:, :3], X[:, 3:6], sc, timeout, sc.horizon)

    # time allocation: t_k selected by Critic + MCMC (= planned dwell start / arrival time) vs. actual execution
    alloc = []
    for k in range(sc.n_goals):
        dw = float(sc.goal_dwell[k])
        done = ctrl.done_times[k]
        start = None if done is None else float(done) - dw
        tk = float(log["t_vars_s"][k])
        win = [float(v) for v in sc.windows[k]]
        alloc.append({
            "goal": sc.goal_names[k], "window": win, "dwell": dw,
            "critic_t": tk,                                   # time selected by Critic + MCMC
            "actual_start": start,                            # dwell start (arrival) time determined by the controller
            "actual_done": None if done is None else float(done),
            "deviation": None if start is None else start - tk,
            "in_window": None if start is None else bool(win[0] - 1e-6 <= start and done <= win[1] + 1e-6),
            "eval_start": ev["dwell_start"][k], "eval_done": ev["done"][k],   # determined from the trajectory (as the task manager)
        })

    timing = getattr(ctrl, "_timing", [])
    total = np.asarray(log["latency_ms"], float)
    rl_ms = [r for r, _ in timing]
    mppi_ms = [m for _, m in timing]
    rl_mask = np.array([r is not None for r in rl_ms])
    cycle = {
        "budget_ms": CYCLE_BUDGET_MS,
        "warmup_ms": float(total[0]),                                   # step 0 (JIT compilation / warm-up), not included in the statistics
        "total": latency_stats(total[1:]),
        "total_rl_cycles": latency_stats(total[1:][rl_mask[1:]]) if len(rl_mask) == len(total) else None,
        "rl": latency_stats(rl_ms[1:]),
        "mppi": latency_stats(mppi_ms[1:]),
        "critic_mcmc_ms": float(getattr(ctrl, "mcmc_ms", float("nan"))),   # once at task start
    }
    return {
        "task": task, "seed": seed, "model": os.path.basename(os.path.normpath(mdir)), "dr": dr,
        # success is uniformly STL ρ > 0 (the success of older evaluate_run versions such as Circle's is the task-manager logic and has no success_task_logic)
        "success": bool(ev["rho"] is not None and np.isfinite(ev["rho"]) and ev["rho"] > 0),
        "success_task_logic": bool(ev.get("success_task_logic", ev["success"])),
        "rho": ev["rho"], "rho_parts": ev["rho_parts"],
        "goals_reached": ev["goals_reached"], "n_goals": sc.n_goals,
        "time_allocation": alloc, "control_cycle": cycle,
        "collisions": ev["collisions"], "min_clear": ev["min_clear"], "robot_radius": float(sc.robot_radius),
        "out_of_room": ev["out_of_room"], "until_violations": ev["until_violations"],
        "t_end": ev["t_end"], "path_len": ev["path_len"], "max_speed": ev["max_speed"], "mean_speed": ev["mean_speed"],
    }


def time_series(ctrl, log, Cfg):
    """Quantities over time (one point per 50 Hz control cycle):"""
    goal_sdf, _, S = scene_api()
    static_sdf = S.static_sdf
    sc = ctrl.scene
    t = log["t"] + Cfg.DT_MPPI                       # log["x"] is the state after this step
    P = log["x"][:, :3]
    safety = np.asarray(static_sdf(P, sc, np), float)
    d_dyn = dyn_sdf_of(sc, log, P, t)
    if d_dyn is not None:                            # moving obstacles also count in the safety robustness (as in the STL evaluation of the task)
        safety = np.minimum(safety, d_dyn)
    safety = safety - float(sc.robot_radius)
    k = np.asarray(log["goal"]).astype(int)
    per_goal = np.stack([-np.asarray(goal_sdf(P, j, t, sc, np), float) for j in range(sc.n_goals)])
    goal = np.where(k < sc.n_goals, per_goal[np.minimum(k, sc.n_goals - 1), np.arange(len(t))], np.nan)
    timing = getattr(ctrl, "_timing", [(None, None)] * len(t))
    return {"t": t, "rho_safety": safety, "rho_goal": goal, "goal": k,
            "cycle_ms": np.asarray(log["latency_ms"], float),
            "rl_ms": np.array([np.nan if r is None else r for r, _ in timing], float),
            "mppi_ms": np.array([np.nan if m is None else m for _, m in timing], float)}


def export_training_curves(src, dst):
    """models/<model>/history.json → training_curves.csv (for the six training curves)"""
    if not os.path.isfile(src):
        return
    h = json.load(open(src))["history"]
    keys = ["iter", "stage", "return", "success", "goals", "safe", "entropy", "loss_actor", "loss_critic"]
    keys = [k for k in keys if k in h]
    with open(dst, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys)
        for row in zip(*[h[k] for k in keys]):
            w.writerow(row)


def goal_distances(sc, t, P):
    """Signed distance (m) to each sub-task region (goals in the yaml, per region; the visits of a GF goal are one region), positive outside,"""
    goal_sdf, _, _ = scene_api()
    region = np.asarray(getattr(sc, "goal_region", np.arange(sc.n_goals)))
    out = []
    for r in sorted(set(region.tolist())):
        k = int(np.where(region == r)[0][0])           # first visit of this region (same geometry)
        out.append(("G%d" % (r + 1), np.asarray(goal_sdf(P, k, t, sc, np), float)))
    return out


def write_goal_distance_csv(path, t, dists):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s"] + ["d_%s_m" % name for name, _ in dists])
        for i in range(len(t)):
            w.writerow(["%.2f" % t[i]] + ["%.4f" % d[i] for _, d in dists])


def _num(v, f="%.4f"):
    return "" if v is None or not np.isfinite(v) else f % v


def export_raw(name, rec, ts, log, sc):
    """Export the raw data for the figures (plot_script.py reads only these files)"""
    with open(name + "_metrics.json", "w") as f:
        json.dump(clean(rec), f, indent=2, ensure_ascii=False)
    names = list(sc.goal_names) + ["done"]
    n = len(ts["t"])
    with open(name + "_robustness.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "rho_safety_m", "rho_goal_m", "current_goal"])
        for i in range(n):
            w.writerow(["%.2f" % ts["t"][i], _num(ts["rho_safety"][i]), _num(ts["rho_goal"][i]), names[ts["goal"][i]]])
    with open(name + "_realtime.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "cycle_ms", "rl_ms", "mppi_ms", "warmup", "over_budget"])
        for i in range(n):
            w.writerow(["%.2f" % ts["t"][i], "%.3f" % ts["cycle_ms"][i], _num(ts["rl_ms"][i], "%.3f"),
                        _num(ts["mppi_ms"][i], "%.3f"), int(i == 0), int(ts["cycle_ms"][i] > CYCLE_BUDGET_MS)])
    with open(name + "_time_allocation.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["goal", "window_start_s", "window_end_s", "dwell_s", "critic_t_s", "actual_arrival_s",
                    "dwell_done_s", "deviation_s", "in_window"])
        for a in rec["time_allocation"]:
            w.writerow([a["goal"], "%g" % a["window"][0], "%g" % a["window"][1], "%g" % a["dwell"],
                        "%.3f" % a["critic_t"], _num(a["actual_start"], "%.3f"), _num(a["actual_done"], "%.3f"),
                        _num(a["deviation"], "%.3f"), "" if a["in_window"] is None else int(a["in_window"])])
    X = log["x"]
    write_goal_distance_csv(name + "_goal_distance.csv", ts["t"], goal_distances(sc, ts["t"], X[:, :3]))
    with open(name + "_trajectory.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps"])
        for i in range(n):
            w.writerow(["%.2f" % ts["t"][i]] + ["%.4f" % v for v in X[i, :6]])


def print_record(rec, n, total, el):
    c = rec["control_cycle"]["total"]
    alloc = "  ".join("%s %s→%s" % (a["goal"], fmt(a["critic_t"], "%.2f"), fmt(a["actual_start"], "%.2f"))
                      for a in rec["time_allocation"])
    print("  [%d/%d] seed %d: %s  ρ=%s  completed %d/%d  min obstacle distance %.3f m | time allocation (Critic→actual) %s | "
          "control cycle mean %.2f / p99 %.2f / max %.2f ms, >20ms %d steps | took %.0fs" % (
              n + 1, total, rec["seed"], "SUCCESS" if rec["success"] else "FAILED", fmt(rec["rho"], "%.3f"),
              rec["goals_reached"], rec["n_goals"], rec["min_clear"], alloc, c["mean"], c["p99"], c["max"],
              c["over_budget"], el), flush=True)


def summarize(task, mdir, records):
    rho = np.array([np.nan if r["rho"] is None else r["rho"] for r in records], float)
    fin = rho[np.isfinite(rho)]
    goals = [a["goal"] for a in records[0]["time_allocation"]]
    per_goal = {}
    for k, g in enumerate(goals):
        dev = np.array([r["time_allocation"][k]["deviation"] for r in records
                        if r["time_allocation"][k]["deviation"] is not None], float)
        tk = np.array([r["time_allocation"][k]["critic_t"] for r in records], float)
        per_goal[g] = {"critic_t_mean": float(tk.mean()), "critic_t_std": float(tk.std()),
                       "reached": int(len(dev)), "deviation_mean": float(dev.mean()) if len(dev) else None,
                       "abs_deviation_mean": float(np.abs(dev).mean()) if len(dev) else None,
                       "abs_deviation_max": float(np.abs(dev).max()) if len(dev) else None,
                       "in_window": int(sum(bool(r["time_allocation"][k]["in_window"]) for r in records))}
    parts = {}
    for key in records[0]["rho_parts"]:
        v = np.array([np.nan if r["rho_parts"].get(key) is None else r["rho_parts"][key] for r in records], float)
        v = v[np.isfinite(v)]
        parts[key] = {"mean": float(v.mean()) if len(v) else None, "min": float(v.min()) if len(v) else None}
    cyc = lambda key: [r["control_cycle"][key] for r in records if r["control_cycle"][key] is not None]
    tot = cyc("total")
    n_steps = sum(c["n"] for c in tot)
    return {
        "task": task, "model": os.path.basename(os.path.normpath(mdir)), "n_runs": len(records),
        "seeds": [r["seed"] for r in records],
        "success_rate": float(np.mean([r["success"] for r in records])),
        "success_task_logic_rate": float(np.mean([r["success_task_logic"] for r in records])),
        "rho": {"mean": float(fin.mean()) if len(fin) else None, "std": float(fin.std()) if len(fin) else None,
                "min": float(fin.min()) if len(fin) else None, "median": float(np.median(fin)) if len(fin) else None,
                "max": float(fin.max()) if len(fin) else None, "n_nan": int(np.sum(~np.isfinite(rho)))},
        "rho_parts": parts,
        "collision_runs": int(sum(r["collisions"] > 0 for r in records)),
        "min_clear": float(min(r["min_clear"] for r in records)),
        "time_allocation": per_goal,
        "control_cycle": {
            "steps": n_steps,
            "mean": float(sum(c["mean"] * c["n"] for c in tot) / max(n_steps, 1)),
            "p99_max_over_runs": float(max(c["p99"] for c in tot)),
            "max": float(max(c["max"] for c in tot)),
            "over_budget": int(sum(c["over_budget"] for c in tot)),
            "over_budget_ratio": float(sum(c["over_budget"] for c in tot) / max(n_steps, 1)),
            "rl_max": float(max([c["max"] for c in cyc("rl")] or [np.nan])),
            "mppi_max": float(max([c["max"] for c in cyc("mppi")] or [np.nan])),
            "warmup_ms_first_run": float(records[0]["control_cycle"]["warmup_ms"]),
            "critic_mcmc_ms_mean": float(np.nanmean([r["control_cycle"]["critic_mcmc_ms"] for r in records])),
            "critic_mcmc_ms_max": float(np.nanmax([r["control_cycle"]["critic_mcmc_ms"] for r in records])),
        },
    }


def summary_markdown(s, records):
    c = s["control_cycle"]
    L = ["# %s (model %s, %d seed(s))" % (s["task"], s["model"], s["n_runs"]), "",
         "## Robustness", "",
         "- success rate (STL ρ > 0): **%.1f%%** (%d/%d); by task-manager logic: %.1f%%" % (
             100 * s["success_rate"], round(s["success_rate"] * s["n_runs"]), s["n_runs"],
             100 * s["success_task_logic_rate"]),
         "- ρ: mean %s ± %s, median %s, min %s, max %s (nan %d times)" % (
             fmt(s["rho"]["mean"]), fmt(s["rho"]["std"]), fmt(s["rho"]["median"]), fmt(s["rho"]["min"]),
             fmt(s["rho"]["max"]), s["rho"]["n_nan"]),
         "- runs with collisions: %d; minimum obstacle distance over all runs %.3f m (robot_radius %.2f m)" % (
             s["collision_runs"], s["min_clear"], records[0]["robot_radius"]), "",
         "| sub-formula | mean ρ | min ρ |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (k, fmt(v["mean"]), fmt(v["min"])) for k, v in s["rho_parts"].items()]
    L += ["", "## Control cycle (budget %.0f ms, without step 0 (warm-up) of each run)" % CYCLE_BUDGET_MS, "",
          "- %d steps: mean %.2f ms, largest p99 over runs %.2f ms, max %.2f ms; above 20 ms: **%d steps (%.3f%%)**" % (
              c["steps"], c["mean"], c["p99_max_over_runs"], c["max"], c["over_budget"],
              100 * c["over_budget_ratio"]),
          "- maximum per part: high-level RL rollout %.2f ms, MPPI %.2f ms" % (c["rl_max"], c["mppi_max"]),
          "- Critic + MCMC time selection (once at task start, not inside the control cycle): mean %.1f ms, max %.1f ms" % (
              c["critic_mcmc_ms_mean"], c["critic_mcmc_ms_max"]),
          "- step 0 of the first run (incl. JIT compilation): %.0f ms" % c["warmup_ms_first_run"], "",
          "## Time allocation (Critic-selected times vs. actual dwell start / arrival times)", "",
          "| goal | Critic t_k mean ± std (s) | completed | in time window | mean deviation (s) | mean / max abs. deviation (s) |",
          "|---|---|---|---|---|---|"]
    for g, v in s["time_allocation"].items():
        L.append("| %s | %.2f ± %.2f | %d/%d | %d/%d | %s | %s / %s |" % (
            g, v["critic_t_mean"], v["critic_t_std"], v["reached"], s["n_runs"], v["in_window"], s["n_runs"],
            fmt(v["deviation_mean"], "%+.3f"), fmt(v["abs_deviation_mean"], "%.3f"),
            fmt(v["abs_deviation_max"], "%.3f")))
    goals = list(s["time_allocation"])
    L += ["", "## Runs", "",
          "| seed | result | ρ | min obstacle distance (m) | " + " | ".join("%s Critic→actual (s)" % g for g in goals) +
          " | cycle mean / max (ms) | >20ms |",
          "|---|---|---|---|" + "---|" * len(goals) + "---|---|"]
    for r in records:
        ct = r["control_cycle"]["total"]
        L.append("| %d | %s | %s | %.3f | %s | %.2f / %.2f | %d |" % (
            r["seed"], "SUCCESS" if r["success"] else "FAILED", fmt(r["rho"]), r["min_clear"],
            " | ".join("%s → %s" % (fmt(a["critic_t"], "%.2f"), fmt(a["actual_start"], "%.2f"))
                       for a in r["time_allocation"]), ct["mean"], ct["max"], ct["over_budget"]))
    return "\n".join(L) + "\n"


def write_overall_summary(out_dir, tasks, sfx=""):
    rows = []
    for task in tasks:
        p = os.path.join(out_dir, "data", task, "summary%s.json" % sfx)
        if os.path.isfile(p):
            rows.append(json.load(open(p)))
    if not rows:
        return
    head = ["task", "model", "runs", "success_rate", "rho_mean", "rho_std", "rho_min", "abs_dev_mean_s",
            "cycle_mean_ms", "cycle_p99_ms", "cycle_max_ms", "cycle_over_20ms", "critic_mcmc_ms"]
    table = []
    for s in rows:
        devs = [v["abs_deviation_mean"] for v in s["time_allocation"].values() if v["abs_deviation_mean"] is not None]
        c = s["control_cycle"]
        table.append([s["task"], s["model"], s["n_runs"], s["success_rate"], s["rho"]["mean"], s["rho"]["std"],
                      s["rho"]["min"], float(np.mean(devs)) if devs else None, c["mean"], c["pooled"]["p99"],
                      c["max"], c["over_budget"], c["critic_mcmc_ms_mean"]])
    with open(os.path.join(out_dir, "summary%s.csv" % sfx), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([[("" if v is None else v) for v in r] for r in table])
    L = ["| task | model | runs | success rate (ρ>0) | ρ mean ± std | ρ min | time allocation mean abs. deviation (s) | "
         "control cycle mean / p99 / max (ms) | >20ms steps | Critic+MCMC (ms) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        L.append("| %s | %s | %d | %.1f%% | %s ± %s | %s | %s | %.2f / %.2f / %.2f | %d | %.0f |" % (
            r[0], r[1], r[2], 100 * r[3], fmt(r[4]), fmt(r[5]), fmt(r[6]), fmt(r[7]), r[8], r[9], r[10], r[11],
            r[12]))
    md = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "summary%s.md" % sfx), "w") as f:
        f.write(md)
    print("\n" + md)


# ---------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------
def rgb(c):
    from matplotlib.colors import to_rgb
    return np.array(to_rgb(c))


def chase_directions(X, dt, tau=0.4, v_min=0.1, v_ref=0.4, max_pitch_deg=15.0):
    """Chase camera direction = smoothed velocity direction: first-order filter (time constant tau) whose update weight rises from 0 to 1 between speeds v_min and v_ref,"""
    V = X[:, 3:6]
    sp = np.linalg.norm(V, axis=1)
    moving = np.where(sp > v_min)[0]
    d = V[moving[0]] / sp[moving[0]] if len(moving) else np.array([1.0, 0.0, 0.0])
    k0 = 1.0 - np.exp(-dt / tau)
    out = np.zeros((len(X), 3))
    for i in range(len(X)):
        if sp[i] > v_min:
            w = k0 * min(1.0, (sp[i] - v_min) / (v_ref - v_min))
            d = d + w * (V[i] / sp[i] - d)
            d = d / max(np.linalg.norm(d), 1e-9)
        out[i] = d
    # limit the pitch so that the horizon stays stable and the up vector does not degenerate
    h = np.linalg.norm(out[:, :2], axis=1)
    pitch = np.clip(np.arctan2(out[:, 2], h), -np.radians(max_pitch_deg), np.radians(max_pitch_deg))
    yaw = np.arctan2(out[:, 1], out[:, 0])
    return np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], axis=1)


def global_camera(lo, hi, start, view_angle_deg, aspect):
    """The camera is placed outside the upper room corner closest to the start, moved back along "room center → that corner" until all 8 room corners are in view"""
    center = (lo + hi) / 2.0
    corner = np.array([lo[0] if start[0] < center[0] else hi[0],
                       lo[1] if start[1] < center[1] else hi[1],
                       hi[2]])
    focal = center.copy()
    focal[2] = lo[2] + 0.3 * (hi[2] - lo[2])         # look slightly low (the drone mostly flies in the lower half)
    d = corner - focal
    d[2] += 0.15 * (hi[2] - lo[2])                   # slightly raised for a top-down view
    d /= np.linalg.norm(d)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    tv = np.tan(np.radians(view_angle_deg) / 2) * 0.97
    th = tv * aspect
    fwd = -d
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    dist = np.linalg.norm(corner - focal)
    for _ in range(400):
        pos = focal + d * dist
        rel = corners - pos
        z = rel @ fwd
        if np.all(z > 0) and np.all(np.abs(rel @ right) / z <= th) and np.all(np.abs(rel @ up) / z <= tv):
            break
        dist += 0.05
    return focal + d * dist, focal


def drone_meshes(arm):
    """Quadrotor model in the body frame (x nose, z up): returns (body + arms + rear rotors, front rotors); front rotors red to mark the nose"""
    import pyvista as pv
    body = pv.Box((-0.35 * arm, 0.35 * arm, -0.25 * arm, 0.25 * arm, -0.12 * arm, 0.12 * arm))
    parts, front = [body], []
    for ang in (45, -45, 135, -135):
        a = np.radians(ang)
        c = np.array([np.cos(a), np.sin(a), 0.0]) * arm
        parts.append(pv.Cylinder(center=c / 2, direction=c, radius=0.06 * arm, height=arm, resolution=12))
        rotor = pv.Cylinder(center=c + [0, 0, 0.12 * arm], direction=(0, 0, 1), radius=0.55 * arm,
                            height=0.04 * arm, resolution=32)
        (front if abs(ang) == 45 else parts).append(rotor)
    merge = lambda L: L[0].merge(L[1:]) if len(L) > 1 else L[0]
    return merge(parts), merge(front)


def pose_matrix(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def build_static_scene(pl, sc, s, rp, chase):
    """Room (checkerboard floor, walls, ceiling, outline), obstacles, static goals. Returns {k: goal actor} (moving goals follow by translating the actor)"""
    import pyvista as pv
    lo, hi = np.asarray(sc.lo, float), np.asarray(sc.hi, float)
    size = hi - lo
    # floor: 0.25 m checkerboard (texture without interpolation for sharp edges)
    tile = 0.25
    nx, ny = max(1, int(round(size[0] / tile))), max(1, int(round(size[1] / tile)))
    img = np.zeros((ny, nx, 3), np.uint8)
    a, b = (rgb(c) * 255 for c in C_FLOOR)
    for iy in range(ny):
        for ix in range(nx):
            img[iy, ix] = a if (ix + iy) % 2 == 0 else b
    tex = pv.Texture(img)
    tex.interpolate = False
    floor = pv.Plane(center=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]), direction=(0, 0, 1),
                     i_size=size[0], j_size=size[1])
    pl.add_mesh(floor, texture=tex, ambient=0.35, culling="back")
    # four walls + ceiling: normals inwards with back-face culling -- seen through near walls from outside the room (global camera), visible from inside (chase camera)
    c = (lo + hi) / 2
    walls = [((lo[0], c[1], c[2]), (1, 0, 0), size[2], size[1]), ((hi[0], c[1], c[2]), (-1, 0, 0), size[2], size[1]),
             ((c[0], lo[1], c[2]), (0, 1, 0), size[0], size[2]), ((c[0], hi[1], c[2]), (0, -1, 0), size[0], size[2]),
             ((c[0], c[1], hi[2]), (0, 0, -1), size[0], size[1])]
    for center, normal, i_size, j_size in walls:
        pl.add_mesh(pv.Plane(center=center, direction=normal, i_size=i_size, j_size=j_size), color=C_WALL,
                    culling="back", ambient=0.3, opacity=1.0 if chase else 0.55)
    # room outline
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(corners[i] != corners[j]) == 1:
                pl.add_mesh(pv.Line(corners[i], corners[j]), color="#9aa3ad", line_width=1.5)
    # obstacles
    for cx, cy, cz, hx, hy, hz in np.asarray(sc.box, float):
        pl.add_mesh(pv.Box((cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz)), color=C_OBS,
                    smooth_shading=False, specular=0.2)
    for cx, cy, r, z0, z1 in np.asarray(sc.cyl, float):
        pl.add_mesh(pv.Cylinder(center=(cx, cy, (z0 + z1) / 2), direction=(0, 0, 1), radius=r, height=z1 - z0,
                                resolution=48), color=C_OBS, smooth_shading=True, specular=0.2)
    # goal regions (semi-transparent). Visits of a GF goal are one region, drawn only once
    goal_actors = {}
    first = s.get("goal_first", np.ones(sc.n_goals, bool))
    for k in range(sc.n_goals):
        if not first[k]:
            continue
        col = rp.goal_color(s, k)
        if sc.goal_is_box[k]:
            h = np.asarray(sc.goal_half[k], float)
            mesh = pv.Box((-h[0], h[0], -h[1], h[1], -h[2], h[2]))
        else:
            mesh = pv.Sphere(radius=float(sc.goal_r[k]), theta_resolution=40, phi_resolution=40)
        act = pl.add_mesh(mesh, color=col, opacity=0.35, smooth_shading=True, specular=0.3)
        act.SetPosition(*np.asarray(sc.goals[k], float))
        goal_actors[k] = act
        if sc.goal_moving[k]:          # moving goal: thin orbit line
            R = float(sc.goal_orbit[k, 0])
            th = np.linspace(0, 2 * np.pi, 120)
            g = np.asarray(sc.goals[k], float)
            P = np.stack([g[0] + R * np.cos(th), g[1] + R * np.sin(th), np.full_like(th, g[2])], 1)
            pl.add_mesh(pv.lines_from_points(P, close=True), color=col, line_width=1.5, opacity=0.6)
    # start
    st = np.asarray(sc.start, float)
    pl.add_mesh(pv.Cone(center=(st[0], st[1], lo[2] + 0.06), direction=(0, 0, -1), height=0.12, radius=0.05),
                color="black")
    return goal_actors


def polyline(P, colors=None):
    import pyvista as pv
    P = np.asarray(P, float)
    if len(P) < 2:                     # a line needs at least two points
        P = np.vstack([P, P + 1e-6]) if len(P) else np.zeros((2, 3))
        if colors is not None:
            colors = np.repeat(np.asarray(colors)[:1], 2, axis=0)
    m = pv.lines_from_points(P)
    if colors is not None:
        m.point_data["rgb"] = (np.asarray(colors) * 255).astype(np.uint8)
    return m


def render_video(task, ctrl, log, sens, Cfg, base, fps, W, H, args, success):
    import pyvista as pv
    import room_plot3d as rp
    _, goal_center, S = scene_api()
    compat_scene(ctrl.scene)

    sc = ctrl.scene
    s = rp.arrays_from_scene(sc)
    X, t, frames = log["x"], log["t"], log["frames"]
    done_times = list(log["done_times"])
    n_goals = sc.n_goals
    first = s.get("goal_first", np.ones(n_goals, bool))
    labels = s.get("goal_label", list(sc.goal_names))
    region = np.asarray(s.get("goal_cidx", np.arange(n_goals)))
    goal_rgb = np.array([rgb(rp.goal_color(s, k)) for k in range(n_goals)] + [rgb(C_DONE_PATH)])
    path_rgb = goal_rgb[np.minimum(log["goal"].astype(int), n_goals)]      # trajectory colored by the current goal
    dirs = chase_directions(X, Cfg.DT_MPPI)
    lo, hi = np.asarray(sc.lo, float), np.asarray(sc.hi, float)

    pv.global_theme.allow_empty_mesh = True
    plotters = {}
    for name in ("global", "chase"):
        pl = pv.Plotter(off_screen=True, window_size=(W, H), lighting="light_kit")
        pl.set_background("white", top="#dfe7f1")
        pl.enable_anti_aliasing("ssaa" if name == "global" else "fxaa")
        pl.enable_depth_peeling(number_of_peels=6)
        plotters[name] = (pl, build_static_scene(pl, sc, s, rp, chase=(name == "chase")))

    # global camera (fixed)
    pg = plotters["global"][0]
    pg.camera.view_angle = 40.0
    gpos, gfocal = global_camera(lo, hi, np.asarray(sc.start, float), 40.0, W / H)
    pg.camera.position, pg.camera.focal_point, pg.camera.up = gpos, gfocal, (0, 0, 1)
    pg.camera.clipping_range = (0.05, 50.0)
    # legend (colored text, bottom left)
    for j, (txt, col) in enumerate([("── flown path (colored by current goal)", "#333333"),
                                     ("── RL reference (3 s)", C_REF), ("── MPPI optimal", C_MPPI)]):
        pg.add_text(txt, position=(0.015, 0.015 + 0.04 * (2 - j)), viewport=True, font_size=10, color=col,
                    font="courier")
    pc = plotters["chase"][0]
    pc.camera.view_angle = args.chase_fov

    # drone model (one per view), moved by the attitude matrix
    body, front = drone_meshes(args.drone_size)
    # moving obstacles (Maze): one set of cylinders per view, shifted to their current positions every frame
    dyn_actors = []
    if getattr(sc, "n_dyn", 0) and hasattr(S, "dyn_cylinders"):
        dyn_s0 = np.asarray(log.get("dyn_s0"), float)
        active = np.asarray(getattr(sc, "dyn_active", np.ones(sc.n_dyn, bool)), bool)
        cyl0 = S.dyn_cylinders(0.0, dyn_s0, sc)
        for pl, _ in plotters.values():
            for m in np.where(active)[0]:
                _, _, r_m, z0, z1 = cyl0[m]
                dyn_actors.append((m, pl.add_mesh(pv.Cylinder(center=(0, 0, (z0 + z1) / 2), direction=(0, 0, 1), radius=r_m,
                                                              height=z1 - z0, resolution=48),
                                                  color=C_MOVING, smooth_shading=True, specular=0.2)))
    drone_actors, marker_actors = [], []
    for name, (pl, _) in plotters.items():
        # the chase camera is only ~0.1 m from the body, so the drone is semi-transparent to keep the view ahead clear
        op = 1.0 if name == "global" else args.chase_drone_opacity
        drone_actors.append(pl.add_mesh(body, color="#2b2f36", smooth_shading=True, specular=0.4, opacity=op))
        drone_actors.append(pl.add_mesh(front, color="#e11d48", smooth_shading=True, specular=0.4, opacity=op))
        if name == "global":        # the drone is tiny in the global view; add a semi-transparent safety-radius sphere to see its position
            marker_actors.append(pl.add_mesh(pv.Sphere(radius=float(sc.robot_radius)), color="#e11d48",
                                             opacity=0.18))
    region_visits = {int(r): [j for j in range(n_goals) if region[j] == r] for r in np.unique(region)}

    def region_done(k, ti):
        """All visits of the region of goal k are completed"""
        return all(done_times[j] is not None and ti >= done_times[j] for j in region_visits[int(region[k])])

    # goal labels (redrawn every frame for moving goals)
    def goal_label_pts(ti):
        pts, txt = [], []
        for k in range(n_goals):
            if not first[k]:
                continue
            g = goal_center(k, ti, sc) if sc.goal_moving[k] else np.asarray(sc.goals[k], float)
            top = float(sc.goal_half[k][2]) if sc.goal_is_box[k] else float(sc.goal_r[k])
            visits = region_visits[int(region[k])]
            ndone = sum(done_times[j] is not None and ti >= done_times[j] for j in visits)
            mark = (" (%d/%d done)" % (ndone, len(visits)) if len(visits) > 1 else " (done)") if ndone else ""
            pts.append(np.asarray(g, float) + [0, 0, top + 0.08])
            txt.append(labels[k] + mark)
        return np.array(pts), txt

    def update_labels(pl, ti, size, always_visible):
        pts, txt = goal_label_pts(ti)
        pl.add_point_labels(pts, txt, name="goal_labels", font_size=size, text_color="black", shape_opacity=0.6,
                            shape_color="white", show_points=False, always_visible=always_visible, margin=2)

    writers = {k: open_ffmpeg("%s_%s.mp4" % (base, k), w, H, fps)
               for k, w in (("global", W), ("chase", W), ("both", 2 * W))}

    t_start = time.time()
    status_end = "SUCCESS" if success else "FAILED"
    if args.max_frames:
        frames = frames[:args.max_frames]
    for n, f in enumerate(frames):
        i = f["i"]
        ti = t[i]
        p = X[i, :3]
        M = pose_matrix(sens["R"][i], p)
        for a in drone_actors:
            a.user_matrix = M
        for a in marker_actors:
            a.SetPosition(*p)
        if dyn_actors:
            cyl = S.dyn_cylinders(ti, dyn_s0, sc)
            for m, a in dyn_actors:
                a.SetPosition(cyl[m, 0], cyl[m, 1], 0.0)
        k_cur = int(log["goal"][i])
        goal_txt = ("-> %s" % sc.goal_names[k_cur]) if k_cur < n_goals else "ALL GOALS DONE"
        speed = np.linalg.norm(X[i, 3:6])
        d = dirs[i]
        cam = p - args.chase_back * d + [0, 0, args.chase_up]       # chase camera position
        for name, (pl, gacts) in plotters.items():
            for k, act in gacts.items():
                g = goal_center(k, ti, sc) if sc.goal_moving[k] else np.asarray(sc.goals[k], float)
                act.SetPosition(*g)
                op = 0.6 if region_done(k, ti) else 0.35          # darker once completed
                if name == "chase":
                    # fade a goal out as the chase camera approaches its surface and hide it inside the region; otherwise the whole view takes the goal's color
                    if sc.goal_is_box[k]:
                        sd = np.max(np.abs(cam - g) - np.asarray(sc.goal_half[k], float))
                    else:
                        sd = np.linalg.norm(cam - g) - float(sc.goal_r[k])
                    op *= float(np.clip(sd / 0.5, 0.0, 1.0))
                act.SetVisibility(op > 0.02)
                act.GetProperty().SetOpacity(op)
            pl.add_mesh(polyline(X[:i + 1, :3], path_rgb[:i + 1]), scalars="rgb", rgb=True, name="path",
                        line_width=4 if name == "global" else 3, render_lines_as_tubes=True, show_scalar_bar=False)
            pl.add_mesh(polyline(f["ref"]), color=C_REF, line_width=3, render_lines_as_tubes=True, name="ref")
            pl.add_mesh(polyline(f["mppi"]), color=C_MPPI, line_width=3, render_lines_as_tubes=True, name="mppi")
            # labels in the global view are always shown (otherwise hidden by the depth of the semi-transparent walls); in the chase view hidden behind obstacles
            update_labels(pl, ti, 16 if name == "global" else 18, always_visible=(name == "global"))
            end_txt = ("   [%s]" % status_end) if n == len(frames) - 1 or ti >= sc.horizon else ""
            hud = "%s - %s view\nt = %5.2f s   %s   speed %.2f m/s   z %.2f m%s" % (
                task, "Global" if name == "global" else "Chase (%.2f m behind)" % args.chase_back,
                ti, goal_txt, speed, p[2], end_txt)
            pl.add_text(hud, position="upper_left", font_size=11, color="black", name="hud", font="courier")

        pc.camera.position = cam
        pc.camera.focal_point = p + 2.0 * d + [0, 0, args.chase_up]
        pc.camera.up = (0, 0, 1)
        pc.camera.clipping_range = (0.005, 30.0)

        imgs = {}
        for name, (pl, _) in plotters.items():
            pl.render()
            imgs[name] = np.ascontiguousarray(pl.screenshot(return_img=True)[:, :, :3])
        imgs["both"] = np.concatenate([imgs["global"], imgs["chase"]], axis=1)
        for k, w in writers.items():
            w.stdin.write(imgs[k].tobytes())
        progress(n, len(frames), t_start)

    sys.stdout.write("\n")
    for k, w in writers.items():
        w.stdin.close()
        w.wait()
        print("  saved %s_%s.mp4" % (base, k))
    for pl, _ in plotters.values():
        pl.close()
    print("%s: %d frames, %.1f fps, video length %.1f s (%s), rendering took %.0f s" % (
        task, len(frames), fps, len(frames) / fps, status_end, time.time() - t_start))


def open_ffmpeg(path, w, h, fps):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
           "-r", "%.6f" % fps, "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def progress(n, total, t0):
    done = (n + 1) / total
    el = time.time() - t0
    bar = "█" * int(30 * done) + "░" * (30 - int(30 * done))
    sys.stdout.write("\r  rendering |%s| %3d%%  %d/%d frames  elapsed %3.0fs  remaining %3.0fs" % (
        bar, 100 * done, n + 1, total, el, el / done - el))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
