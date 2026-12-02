"""
Bi-level control, Python simulation (cf. STL-BiNPI maze_example/rlmppi.py)
Simulates the quadrotor as an ideal 3D double integrator (50 Hz) to check whether RL reference + MPPI tracking completes the task, and plots:
  - 3D trajectory (two views, including the RL reference trajectories)
  - policy network output (3D acceleration mean) over time
  - CBF h(x,t), distance to the current goal, speed
The whole run can also be saved as a video (--video): 3D scene + RL reference + MPPI prediction/samples + policy output over time
Usage: python rlmppi.py [--seed 0] [--dr] [--no-plot] [--video] [--video-speed 1.0]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common.config import Cfg, MODEL_DIR, run_dir, scene_for_model  # noqa: E402
from common.controller import BilevelController  # noqa: E402
from common.scene import goal_center, obstacle_sdf, until_violated  # noqa: E402
from common.task_spec import gf_gap_violations  # noqa: E402


VIDEO_N_SAMPLES = 24   # number of MPPI sample trajectories shown in the video


def simulate(seed=0, duration=None, verbose=True, dr=False, model_dir=None, frame_every=None, scene_file=None,
             mode="full"):
    """
    dr=False: ideal double integrator (same as the MPPI internal model)
    dr=True : plant with domain randomization (same ranges as training): first-order acceleration lag, constant bias, noise,
              and observation noise on the position/velocity seen by the controller -- to test robustness to model errors
    frame_every: record one video frame (RL reference, MPPI optimal trajectory and some samples) every this many control cycles; None = no recording
    model_dir: model directory (default models/); scene_file: scene (default: scene.yaml saved in the model directory during training)
    mode: controller mode (ablation): full = bi-level, rl = high-level RL only, mppi = low-level MPPI only (see "ablation" in Cfg)
    """
    from common.scene import Scene
    model_dir = model_dir or MODEL_DIR
    ctrl = BilevelController(Scene(scene_file or scene_for_model(model_dir)), model_dir=model_dir, seed=seed,
                             mode=mode)
    sc = ctrl.scene
    rng = np.random.default_rng(seed)
    tau = rng.uniform(*Cfg.DR_ACC_LAG) if dr else 0.0
    bias = rng.uniform(-Cfg.DR_ACC_BIAS, Cfg.DR_ACC_BIAS, 3) if dr else np.zeros(3)
    a_act = np.zeros(3)
    if sc.start_range is not None:   # start_range set in the yaml: random start in the range from the seed (as in training)
        x = np.concatenate([sc.sample_start(rng), np.zeros(3)])
    else:
        x = np.concatenate([sc.start + rng.uniform(-1, 1, 3) * [Cfg.START_NOISE, Cfg.START_NOISE, 0.05], np.zeros(3)])
    # heading: facing -x at takeoff (random within ±YAW_START_TOL), no yaw control, constant throughout
    # (separate random generator, so the later noise sequence of rng is unchanged and results with the same seed stay comparable)
    yaw0 = Cfg.YAW_START + np.random.default_rng([seed, 1]).uniform(-Cfg.YAW_START_TOL, Cfg.YAW_START_TOL)
    yaw = (yaw0 + np.pi) % (2 * np.pi) - np.pi
    duration = duration or sc.horizon + 2.0

    t_vars_s = ctrl.start(x)
    if verbose:
        print("start:", np.round(x[:3], 2).tolist())
        print("arrival times selected by the RL (s):", np.round(t_vars_s, 2).tolist())
    log = {k: [] for k in ["t", "x", "yaw", "policy_action", "acc", "h", "goal", "min_obs", "out_of_room",
                           "until_viol"]}
    refs = []
    frames = []
    lat = []
    for i in range(int(duration / Cfg.DT_MPPI)):
        t = i * Cfg.DT_MPPI
        t0 = time.perf_counter()
        x_obs = x.copy()
        if dr:
            x_obs[:3] += rng.normal(size=3) * Cfg.DR_POS_NOISE
            x_obs[3:] += rng.normal(size=3) * Cfg.DR_VEL_NOISE
        out = ctrl.step(x_obs, t)
        lat.append(time.perf_counter() - t0)
        if i % int(Cfg.DT_RL / Cfg.DT_MPPI) == 0:
            refs.append(out["rl_ref"][:, :3].copy())
        if frame_every and i % frame_every == 0:
            frames.append({"i": i,
                           "ref": out["rl_ref"][:, :3].astype(np.float32),
                           "mppi": out["mppi_traj"][:, :3].astype(np.float32),
                           "samples": out["mppi_samples"][1:VIDEO_N_SAMPLES + 1].astype(np.float32)})
        a = out["acc"]
        if dr:   # the actual acceleration follows the command with a first-order lag, plus bias and noise
            a_act = a_act + (1 - np.exp(-Cfg.DT_MPPI / tau)) * (a - a_act)
            a_plant = a_act + bias + rng.normal(size=3) * Cfg.DR_ACC_NOISE
        else:    # ideal double integrator
            a_plant = a
        v_new = x[3:] + a_plant * Cfg.DT_MPPI
        v_new *= min(1.0, Cfg.V_MAX / max(np.linalg.norm(v_new), 1e-6))
        x = np.concatenate([x[:3] + 0.5 * (x[3:] + v_new) * Cfg.DT_MPPI, v_new])
        for k, v in [("t", t), ("x", x.copy()), ("yaw", yaw),
                     ("policy_action", out["policy_action"].copy()),
                     ("acc", a.copy()), ("h", out["h"]), ("goal", out["goal"]),
                     ("min_obs", float(obstacle_sdf(x[:3], sc, np))),
                     ("out_of_room", bool(np.any(x[:3] < sc.lo) or np.any(x[:3] > sc.hi))),
                     ("until_viol", bool(until_violated(x[:3], ctrl.k, sc, np)))]:
            log[k].append(v)
    log = {k: np.array(v) for k, v in log.items()}
    log["refs"] = refs
    log["frames"] = frames
    log["t_vars_s"] = t_vars_s
    log["done_times"] = ctrl.done_times
    log["latency_ms"] = np.array(lat) * 1000
    log["dr"] = dict(tau=tau, bias=bias) if dr else None

    if verbose:
        print("\n" + "=" * 52)
        if dr:
            print("  domain randomization: acceleration lag τ=%.3fs, bias %s m/s^2" % (tau, np.round(bias, 3)))
        for k in range(sc.n_goals):
            win = sc.windows[k]
            if ctrl.done_times[k] is not None:
                end = ctrl.done_times[k]
                dw = sc.goal_dwell[k]
                ok = win[0] <= end - dw and end <= win[1]
                what = ("dwell done t=%.2fs (dwell start %.2fs)" % (end, end - dw)) if dw > 0 \
                    else ("reached t=%.2fs" % end)
                print("  %-2s %s  RL plan t_k=%.2fs  time window [%g, %g] %s" % (
                    sc.goal_names[k], what, t_vars_s[k], win[0], win[1], "satisfied" if ok else "violated"))
            else:
                print("  %-2s not completed" % sc.goal_names[k])
        for g in sc.gf:
            st = [None if d is None else d - sc.goal_dwell[k] for k, d in enumerate(ctrl.done_times)]
            gaps = ["%.1f" % (st[q] - st[p]) if st[p] is not None and st[q] is not None else "-"
                    for p, q in zip(g["visits"][:-1], g["visits"][1:])]
            print("  GF %s: spacing of consecutive dwell starts %s s (bound %g s) %s" % (
                g["name"], "/".join(gaps), g["gap"], "satisfied" if not gf_gap_violations(st, [g]) else "violated"))
        if sc.until_idx:
            print("  until (do not enter %s before it is due): %s" % (",".join(sc.goal_names[j] for j in sc.until_idx),
                                                   "violated" if log["until_viol"].any() else "satisfied"))
        print("  min obstacle distance: %.3f m  (collision if < %.2f m)  samples outside the room: %d" % (
            log["min_obs"].min(), ctrl.scene.robot_radius, int(log["out_of_room"].sum())))
        print("  result: %s" % ("SUCCESS" if evaluate(ctrl, log) else "FAILED"))
        print("  MPPI step time: mean %.1f ms, max %.1f ms" % (log["latency_ms"][1:].mean(), log["latency_ms"][1:].max()))
        print("=" * 52)
    return ctrl, log


def evaluate(ctrl, log):
    """Success = every goal dwelled for its dwell seconds within its time window, no collision (distance to obstacles >= robot_radius), never left the room, landing zone not entered early"""
    sc, dt = ctrl.scene, ctrl.done_times
    starts = [None if d is None else d - sc.goal_dwell[k] for k, d in enumerate(dt)]
    in_window = sc.times_ok(starts, dt)          # within each time window + spacing of consecutive visits of the same GF region
    return in_window and log["min_obs"].min() >= sc.robot_radius and not log["out_of_room"].any() \
        and not log["until_viol"].any()


def dist_to_goal(sc, log):
    """Straight-line distance to the center of the current goal at each time (moving goals at their position at that time)"""
    k = np.minimum(log["goal"], sc.n_goals - 1).astype(int)
    return np.linalg.norm(log["x"][:, :3] - goal_center(k, log["t"], sc), axis=1)


def done_pos(sc, k, done_times):
    """Position where goal k was completed (for the star marker); orbit center for moving goals not completed"""
    return goal_center(k, done_times[k], sc) if done_times[k] is not None else sc.goals[k]


def plot(ctrl, log, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import room_plot3d as rp
    sc = ctrl.scene
    s = rp.arrays_from_scene(sc)
    X, t = log["x"], log["t"]
    seg = np.minimum(log["goal"] + 1, sc.n_goals)
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(4, 3, width_ratios=[1.3, 1.3, 1])

    # 3D trajectory (two views) + RL reference trajectories
    for col, (elev, azim, title) in enumerate([(28, -60, "3D trajectory (orange: RL 3 s reference)"),
                                               (12, -120, "3D trajectory (another angle)")]):
        ax = fig.add_subplot(gs[:, col], projection="3d")
        rp.draw_scene(ax, s)
        for r in log["refs"][::5]:
            ax.plot(r[:, 0], r[:, 1], r[:, 2], color="orange", lw=0.7, alpha=0.6)
        rp.draw_traj(ax, X[:, :3], seg, sc.lo[2], s=s)
        for k in np.where(sc.goal_moving)[0]:        # moving goals: arc traced by the center within the time window; the star marks the completion position
            G = goal_center(k, np.linspace(*sc.windows[k], 50), sc)
            ax.plot(G[:, 0], G[:, 1], G[:, 2], color=rp.goal_color(s, k), lw=4, alpha=0.5)
            if ctrl.done_times[k] is not None:
                ax.scatter(*done_pos(sc, k, ctrl.done_times), marker="*", s=180, color="gold", edgecolor="k",
                           depthshade=False)
        rp.finish(ax, s, title, elev, azim)
        if col == 0:
            ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(gs[0, 2])
    for j, n in enumerate("xyz"):
        ax.plot(t, log["policy_action"][:, j] * Cfg.A_MAX, label="a_%s" % n, lw=1)
    ax.set_title("Policy output: acceleration mean (m/s^2)", fontsize=10); ax.legend(fontsize=8, ncol=3); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(t, dist_to_goal(sc, log), "k", lw=1)
    for k, (tv, w) in enumerate(zip(log["t_vars_s"], sc.windows)):
        ax.axvline(tv, color=rp.goal_color(s, k), ls="--", lw=1)
        ax.axvspan(w[0], w[1], color=rp.goal_color(s, k), alpha=0.07)
    ax.set_ylim(0, 2); ax.grid(alpha=0.3)
    ax.set_title("3D distance to current goal (dashed: RL arrival t_k)", fontsize=10)

    ax = fig.add_subplot(gs[2, 2])
    ax.plot(t, X[:, 2], "k", lw=1)
    for i, g in enumerate(sc.goals):
        ax.axhline(g[2], color=rp.goal_color(s, i), ls=":", lw=1)
    ax.set_title("z (m)", fontsize=10); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[3, 2])
    ax.plot(t, log["h"], "k", lw=1); ax.axhline(0, color="r", ls="--")
    ax.set_ylim(-0.5, 1.5); ax.set_xlabel("t (s)"); ax.grid(alpha=0.3)
    ax.set_title("CBF h(x,t)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print("figure saved:", out)


def save_video(ctrl, log, out, fps=25, speed=1.0, dpi=100):
    """
    Save one simulation run as mp4 (needs ffmpeg; falls back to gif otherwise)
    top left: 3D scene (fixed view) -- flown path (black), drone (red arrow = heading, faint lines on both sides = camera FOV),
          RL 3 s reference (orange), MPPI optimal prediction (green), MPPI samples (gray); a star appears when a goal is completed
    bottom left: top view (x-y), same content as 3D; dashed circles around pillars = pillar radius + robot_radius (the vehicle center must not enter)
    middle: policy output, distance to the current goal (time windows and RL arrival times t_k), CBF h, advancing over time
    right: onboard sensors (common/sensors.py): nose depth camera image (same intrinsics as the ROS simulation), IMU accelerometer, IMU gyroscope;
          the attitude is derived from the acceleration by differential flatness (the body tilts with maneuvers)
    speed: playback speed (1.0 = real time). The frame rate is derived from the recorded frame interval so that video length = simulated time / speed
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import room_plot3d as rp

    sc = ctrl.scene
    s = rp.arrays_from_scene(sc)
    X, t, frames = log["x"], log["t"], log["frames"]
    if not frames:
        raise ValueError("no video frames in the log; pass frame_every to simulate")
    done_times = list(log["done_times"])
    dist = dist_to_goal(sc, log)
    act = log["policy_action"] * Cfg.A_MAX
    step_s = (frames[1]["i"] - frames[0]["i"]) * Cfg.DT_MPPI if len(frames) > 1 else Cfg.DT_MPPI
    stride = max(1, int(round(speed * (1.0 / fps) / step_s)))   # skip frames according to the playback speed
    frames = frames[::stride]
    fps = speed / (stride * step_s)       # frame rate after skipping, so that playback time matches real time exactly

    from common import sensors
    sens = sensors.from_log(log, Cfg.DT_MPPI)
    cam = sensors.DepthCamera(sc)

    fig = plt.figure(figsize=(21, 13.5))
    gs = fig.add_gridspec(6, 3, width_ratios=[1.5, 1, 1])
    ax3 = fig.add_subplot(gs[0:3, 0], projection="3d")
    rp.draw_scene(ax3, s)
    rp.finish(ax3, s, "", 26, -60)
    # horizontal outline of each goal region (success boundary): dashed circle/rectangle at the goal height; outlines of moving goals move every frame
    # the visits of a GF goal are the same region; only the first visit is drawn (s["goal_first"]), labeled with the region name
    moving = [k for k in range(sc.n_goals) if sc.goal_moving[k] and s["goal_first"][k]]
    goal_ol3 = {}
    for k, g in enumerate(sc.goals):
        if not s["goal_first"][k]:
            continue
        xs, ys = rp.goal_outline_xy(s, k, t=t[0])
        goal_ol3[k], = ax3.plot(xs, ys, np.full_like(xs, g[2]), color=rp.goal_color(s, k), ls="--",
                                lw=2.0 if k in moving else 1.2)
    samp_lines = [ax3.plot([], [], [], color="gray", lw=0.5, alpha=0.35)[0] for _ in range(VIDEO_N_SAMPLES)]
    path_line, = ax3.plot([], [], [], color="k", lw=2.0, label="flown path")
    ref_line, = ax3.plot([], [], [], color="orange", lw=2.0, label="RL reference (3 s)")
    mppi_line, = ax3.plot([], [], [], color="limegreen", lw=2.0, label="MPPI optimal (%.1f s)" % (Cfg.N_MPPI * Cfg.DT_MPPI))
    ax3.plot([], [], [], color="gray", lw=0.8, label="MPPI samples")
    # drone: red 3D arrow starting at the position, pointing in the actual heading (yaw, horizontal);
    # faint red lines on both sides show the horizontal FOV (79°) of the forward depth camera, i.e. the heading determines what the camera sees
    heading = np.stack([np.cos(log["yaw"]), np.sin(log["yaw"]), np.zeros(len(X))], axis=1)
    ARROW_LEN, FOV_LEN, HALF_FOV = 0.35, 0.6, np.radians(79.1 / 2)
    drone = ax3.scatter([X[0, 0]], [X[0, 1]], [X[0, 2]], color="red", s=15, depthshade=False)
    arrow = {"q": ax3.quiver(*X[0, :3], *heading[0], length=ARROW_LEN, color="red", linewidth=3,
                             arrow_length_ratio=0.45)}
    fov_lines = [ax3.plot([], [], [], color="red", lw=0.8, alpha=0.5)[0] for _ in range(2)]
    ax3.plot([], [], [], color="red", lw=3, marker=">", markersize=9, label="drone (arrow = nose / yaw)")
    ax3.plot([], [], [], color="red", lw=0.8, alpha=0.5, label="camera FOV (79 deg)")
    ax3.plot([], [], [], color="k", ls="--", lw=1.2, label="goal region")
    star_p = [done_pos(sc, k, done_times) for k in range(sc.n_goals)]
    ticks = [ax3.scatter([g[0]], [g[1]], [g[2] + 0.5], marker="*", s=180, color="gold",
                         edgecolor="k", depthshade=False, alpha=0.0) for g in star_p]
    ax3.legend(loc="upper left", fontsize=9)
    title = fig.suptitle("", fontsize=13, family="monospace")

    # top view (x-y)
    from matplotlib.patches import Circle, Polygon, Rectangle
    ax2 = fig.add_subplot(gs[3:6, 0])
    lo, hi = s["lo"], s["hi"]
    ax2.add_patch(Rectangle(lo[:2], *(hi - lo)[:2], fill=False, ec="gray", ls="--", lw=1))
    for cx, cy, r, _, _ in s["cyl"]:
        ax2.add_patch(Circle((cx, cy), r, color="dimgray", alpha=0.6))
        ax2.add_patch(Circle((cx, cy), r + sc.robot_radius, fill=False, ec="dimgray", ls=":", lw=1))
    for cx, cy, _, hx, hy, _ in s["box"]:
        ax2.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, color="dimgray", alpha=0.5))
    goal_ol2 = {}
    for k, g in enumerate(sc.goals):
        if not s["goal_first"][k]:
            continue
        c = rp.goal_color(s, k)
        xy = np.stack(rp.goal_outline_xy(s, k, t=t[0]), axis=1)
        goal_ol2[k] = (ax2.add_patch(Polygon(xy, color=c, alpha=0.3)),
                       ax2.add_patch(Polygon(xy, fill=False, ec=c, ls="--", lw=1.5, zorder=4)))   # goal region boundary
        if k in moving:                                  # moving goals: orbit (thin dashed), label outside the orbit
            ax2.plot(*rp.orbit_xy(s, k), color=c, ls=":", lw=1)
            ax2.text(g[0], g[1] + sc.goal_orbit[k, 0] + 0.15, "%s (z=%.1f, %.2f rad/s)" % (
                rp.goal_label(s, k), g[2], sc.goal_orbit[k, 1]), color=c, fontsize=9, ha="center")
        else:
            ax2.text(g[0], xy[:, 1].max() + 0.08, "%s (z=%.1f)" % (rp.goal_label(s, k), g[2]), color=c, fontsize=9,
                     ha="center")
    ax2.scatter(*s["start"][:2], marker="^", color="k", s=50, zorder=5)
    ax2.text(s["start"][0], s["start"][1] + 0.1, "start", fontsize=9)
    samp2 = [ax2.plot([], [], color="gray", lw=0.5, alpha=0.35)[0] for _ in range(VIDEO_N_SAMPLES)]
    path2, = ax2.plot([], [], color="k", lw=2.0)
    ref2, = ax2.plot([], [], color="orange", lw=2.0)
    mppi2, = ax2.plot([], [], color="limegreen", lw=2.0)
    fov2 = [ax2.plot([], [], color="red", lw=0.8, alpha=0.5)[0] for _ in range(2)]
    arrow2 = ax2.quiver([X[0, 0]], [X[0, 1]], [heading[0, 0]], [heading[0, 1]], color="red", zorder=6,
                        angles="xy", scale_units="xy", scale=1.0 / ARROW_LEN, width=0.008)
    drone2, = ax2.plot([X[0, 0]], [X[0, 1]], "o", color="red", ms=4, zorder=7)
    ticks2 = [ax2.scatter([g[0]], [g[1]], marker="*", s=220, color="gold", edgecolor="k", zorder=8, alpha=0.0)
              for g in star_p]
    ax2.set_xlim(lo[0] - 0.05, hi[0] + 0.05); ax2.set_ylim(lo[1] - 0.05, hi[1] + 0.05)
    ax2.set_aspect("equal"); ax2.grid(alpha=0.3)
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)")
    ax2.set_title("top view (dotted circle: pillar + robot_radius, dashed: goal region)", fontsize=10)

    # time curves on the right: draw the full curve faintly first, then cover it with a solid line over time
    def side(ax, ylabel):
        ax.set_xlim(0, t[-1]); ax.grid(alpha=0.3); ax.set_ylabel(ylabel, fontsize=9)
        return ax.axvline(0, color="r", lw=1)
    ax_a = fig.add_subplot(gs[0:2, 1]); cur_a = side(ax_a, "policy a (m/s^2)")
    a_lines = []
    for j, n in enumerate("xyz"):
        ax_a.plot(t, act[:, j], color="C%d" % j, alpha=0.15, lw=1)
        a_lines.append(ax_a.plot([], [], color="C%d" % j, lw=1.2, label="a_%s" % n)[0])
    ax_a.set_ylim(-Cfg.A_MAX * 1.1, Cfg.A_MAX * 1.1); ax_a.legend(fontsize=8, ncol=3, loc="upper right")
    ax_d = fig.add_subplot(gs[2:4, 1]); cur_d = side(ax_d, "dist to goal (m)")
    for k, (tv, w) in enumerate(zip(log["t_vars_s"], sc.windows)):
        ax_d.axvspan(w[0], w[1], color=rp.goal_color(s, k), alpha=0.12)
        ax_d.axvline(tv, color=rp.goal_color(s, k), ls="--", lw=1)
    ax_d.plot(t, dist, color="k", alpha=0.15, lw=1)
    d_line, = ax_d.plot([], [], "k", lw=1.2)
    ax_d.set_ylim(0, 4)
    ax_h = fig.add_subplot(gs[4:6, 1]); cur_h = side(ax_h, "CBF h(x,t)")
    ax_h.axhline(0, color="r", ls="--", lw=1)
    ax_h.plot(t, log["h"], color="k", alpha=0.15, lw=1)
    h_line, = ax_h.plot([], [], "k", lw=1.2)
    ax_h.set_ylim(-0.5, 1.5); ax_h.set_xlabel("t (s)")

    # sensors: depth image (near red, far blue, black beyond the range) + IMU
    ax_c = fig.add_subplot(gs[0:2, 2])
    cmap = plt.get_cmap("jet_r").copy() if hasattr(plt.get_cmap("jet_r"), "copy") else plt.get_cmap("jet_r")
    cmap.set_bad("black")
    depth_img = ax_c.imshow(cam.render(X[0, :3], sens["R"][0]), cmap=cmap, vmin=0.0, vmax=cam.max_range,
                            interpolation="nearest")
    ax_c.set_xticks([]); ax_c.set_yticks([])
    ax_c.set_title("depth camera (nose, %dx%d, HFOV %.0f deg)" % (cam.WIDTH, cam.HEIGHT, cam.hfov), fontsize=10)
    fig.colorbar(depth_img, ax=ax_c, fraction=0.035, pad=0.02).set_label("depth (m)", fontsize=9)
    att_txt = ax_c.text(0.02, 0.97, "", transform=ax_c.transAxes, va="top", fontsize=9, color="w",
                        family="monospace")
    ax_f = fig.add_subplot(gs[2:4, 2]); cur_f = side(ax_f, "IMU accel, body (m/s^2)")
    ax_w = fig.add_subplot(gs[4:6, 2]); cur_w = side(ax_w, "IMU gyro, body (rad/s)")
    f_lines, w_lines = [], []
    for j, n in enumerate("xyz"):
        ax_f.plot(t, sens["accel"][:, j], color="C%d" % j, alpha=0.15, lw=1)
        f_lines.append(ax_f.plot([], [], color="C%d" % j, lw=1.2, label="f_%s" % n)[0])
        ax_w.plot(t, sens["gyro"][:, j], color="C%d" % j, alpha=0.15, lw=1)
        w_lines.append(ax_w.plot([], [], color="C%d" % j, lw=1.2, label="w_%s" % n)[0])
    ax_f.legend(fontsize=8, ncol=3, loc="center right"); ax_w.legend(fontsize=8, ncol=3, loc="upper right")
    ax_w.set_xlabel("t (s)")
    plt.tight_layout(rect=(0, 0, 1, 0.95))

    def set3d(line, P):
        line.set_data(P[:, 0], P[:, 1])
        line.set_3d_properties(P[:, 2])

    def update(n):
        f = frames[n]
        i = f["i"]
        ti = t[i]
        set3d(path_line, X[:i + 1, :3])
        set3d(ref_line, f["ref"])
        set3d(mppi_line, f["mppi"])
        for line, P in zip(samp_lines, f["samples"]):
            set3d(line, P)
        drone._offsets3d = ([X[i, 0]], [X[i, 1]], [X[i, 2]])
        arrow["q"].remove()   # a 3D quiver cannot change direction, redraw it every frame
        arrow["q"] = ax3.quiver(*X[i, :3], *heading[i], length=ARROW_LEN, color="red", linewidth=3,
                                arrow_length_ratio=0.45)
        for line, sgn in zip(fov_lines, (-1, 1)):
            psi = log["yaw"][i] + sgn * HALF_FOV
            set3d(line, np.array([X[i, :3], X[i, :3] + FOV_LEN * np.array([np.cos(psi), np.sin(psi), 0.0])]))
        for k, tk in enumerate(ticks):
            tk.set_alpha(1.0 if done_times[k] is not None and ti >= done_times[k] else 0.0)
        for k in moving:                                  # outlines of moving goals follow the goal
            xs, ys = rp.goal_outline_xy(s, k, t=ti)
            set3d(goal_ol3[k], np.stack([xs, ys, np.full_like(xs, sc.goals[k][2])], axis=1))
            for patch in goal_ol2[k]:
                patch.set_xy(np.stack([xs, ys], axis=1))
        # top view
        path2.set_data(X[:i + 1, 0], X[:i + 1, 1])
        ref2.set_data(f["ref"][:, 0], f["ref"][:, 1])
        mppi2.set_data(f["mppi"][:, 0], f["mppi"][:, 1])
        for line, P in zip(samp2, f["samples"]):
            line.set_data(P[:, 0], P[:, 1])
        arrow2.set_offsets([X[i, :2]])
        arrow2.set_UVC([heading[i, 0]], [heading[i, 1]])
        drone2.set_data([X[i, 0]], [X[i, 1]])
        for line, sgn in zip(fov2, (-1, 1)):
            psi = log["yaw"][i] + sgn * HALF_FOV
            line.set_data([X[i, 0], X[i, 0] + FOV_LEN * np.cos(psi)], [X[i, 1], X[i, 1] + FOV_LEN * np.sin(psi)])
        for k, tk in enumerate(ticks2):
            tk.set_alpha(1.0 if done_times[k] is not None and ti >= done_times[k] else 0.0)
        for j in range(3):
            a_lines[j].set_data(t[:i + 1], act[:i + 1, j])
        d_line.set_data(t[:i + 1], dist[:i + 1])
        h_line.set_data(t[:i + 1], log["h"][:i + 1])
        depth_img.set_data(cam.render(X[i, :3], sens["R"][i]))
        rpy = np.degrees(sens["rpy"][i])
        att_txt.set_text("roll %+5.1f  pitch %+5.1f  yaw %+4.0f deg" % tuple(rpy))
        for j in range(3):
            f_lines[j].set_data(t[:i + 1], sens["accel"][:i + 1, j])
            w_lines[j].set_data(t[:i + 1], sens["gyro"][:i + 1, j])
        for c in (cur_a, cur_d, cur_h, cur_f, cur_w):
            c.set_xdata([ti, ti])
        k = int(log["goal"][i])
        goal_txt = ("-> %s (t_k=%.1fs)" % (sc.goal_names[k], log["t_vars_s"][k])) if k < sc.n_goals else "ALL GOALS DONE"
        title.set_text("t = %5.2f s   %-20s  z = %.2f m   yaw = %+4.0f deg   policy a = [%+.2f %+.2f %+.2f] m/s^2" % (
            ti, goal_txt, X[i, 2], np.degrees(log["yaw"][i]), *act[i]))
        return []

    ani = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    if animation.writers.is_available("ffmpeg"):
        writer = animation.FFMpegWriter(fps=fps, bitrate=4000)
    else:
        out = os.path.splitext(out)[0] + ".gif"
        writer = animation.PillowWriter(fps=fps)
        print("ffmpeg not found, saving as gif instead")
    t0 = time.time()

    def progress(n, total):
        # single-line progress bar refreshed in place with \r
        done = (n + 1) / total
        el = time.time() - t0
        eta = el / done - el
        bar = "█" * int(30 * done) + "░" * (30 - int(30 * done))
        sys.stdout.write("\r  rendering video |%s| %3d%%  %d/%d frames  elapsed %3.0fs  remaining %3.0fs" % (
            bar, 100 * done, n + 1, total, el, eta))
        sys.stdout.flush()
    ani.save(out, writer=writer, dpi=dpi, progress_callback=progress)
    sys.stdout.write("\n")
    plt.close(fig)
    print("video saved: %s (%d frames, %.1f fps, length %.1f s = simulated %.1f s / %.1fx speed, rendering took %.0f s)" % (
        out, len(frames), fps, len(frames) / fps, t[frames[-1]["i"]] - t[frames[0]["i"]], speed, time.time() - t0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--dr", action="store_true", help="domain randomization on the plant (lag / bias / noise)")
    ap.add_argument("--video", action="store_true", help="save the simulation run as mp4")
    ap.add_argument("--video-fps", type=int, default=25)
    ap.add_argument("--video-speed", type=float, default=1.0, help="playback speed, 1.0 = real time")
    ap.add_argument("--run", default="gf1", help="use the model in models/<run>/ and its scene.yaml (default gf1)")
    args = ap.parse_args()
    mdir = run_dir(args.run)
    print("model %s, scene %s" % (os.path.abspath(mdir), scene_for_model(mdir)))
    # for videos, record one frame every 2 control cycles (0.04 s), i.e. 25 fps in real time
    frame_every = max(1, int(round(1.0 / (args.video_fps * Cfg.DT_MPPI)))) if args.video else None
    ctrl, log = simulate(args.seed, dr=args.dr, frame_every=frame_every, model_dir=mdir)
    out_dir = os.path.join(HERE, "results", args.run) if args.run else os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.join(out_dir, "rlmppi_seed%d%s" % (args.seed, "_dr" if args.dr else ""))
    if not args.no_plot:
        plot(ctrl, log, name + ".png")
    if args.video:
        save_video(ctrl, log, name + ".mp4", fps=args.video_fps, speed=args.video_speed)
