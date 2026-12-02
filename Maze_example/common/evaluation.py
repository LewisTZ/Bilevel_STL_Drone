"""
Evaluation of deployed trajectories (for ablations): uses only the trajectory itself with true sizes, independent of the controller mode and its internal goal logic
  task_result         same check as the ROS task manager: in order, after entering the current goal with its time window open,
                      staying dwell seconds continuously completes it, leaving restarts the timer; the task ends when all are completed or on timeout. Success = all completed and
                      [dwell start, completion] within each time window, no collision (body center closer than robot_radius to a static or moving obstacle surface),
                      not out of the room, no until violation (entering the landing zone before its turn)
  stl_robustness_eval STL robustness (true goal sizes and robot_radius, not the enlarged goals / relaxed safety radius of training):
                      phi = G (distance to static obstacles / walls / floor / ceiling and moving obstacles >= robot_radius)
                          AND AND_k F_[a_k, b_k-d] G_[0,d] (inside G_k) AND AND_{j: until} (not G_j) U (dwell in G_(j-1) completed)
                      the trajectory is first linearly interpolated in time onto a uniform EVAL_DT grid; ρ > 0 means the specification is satisfied
  evaluate_run        both combined. Success, collisions, safety distance etc. are counted until the task ends (all completed or timeout), as in the task manager;
                      the STL robustness uses the trajectory up to max(task end, horizon) according to the time horizon of the specification (in ROS the task manager's ~record_until
                      records up to the horizon). Otherwise, when the last goal has dwell 0, recording stops on entry and that sub-formula is always ~0
Positions of the moving obstacles follow from the task time and the initial phases dyn_s0 of the run
"""
import numpy as np

from common.scene import dyn_sdf, goal_sdf, obstacle_sdf, static_sdf, until_violated

EVAL_DT = 0.02


def resample(t, X, dt=EVAL_DT):
    tg = np.arange(t[0], t[-1] + 1e-9, dt)
    return tg, np.stack([np.interp(tg, t, X[:, j]) for j in range(X.shape[1])], axis=1)


def _upto(t, P, t_max):
    keep = t <= t_max + 1e-9
    return t[keep], P[keep]


def task_result(t, P, scene, timeout):
    """Returns (dwell start time of each goal, completion time, task end time); None for goals not completed"""
    G = scene.n_goals
    starts, ends = [None] * G, [None] * G
    cur, dwell_start, t_end = 0, None, t[-1]
    for ti, p in zip(t, P):
        if cur >= G:
            break
        if goal_sdf(p, cur, scene, np) <= 0.0:
            if dwell_start is None and ti >= scene.windows[cur, 0]:
                dwell_start = ti
            if dwell_start is not None and ti - dwell_start >= scene.dwell - 1e-9:
                starts[cur], ends[cur] = dwell_start, ti
                cur, dwell_start = cur + 1, None
                if cur >= G:
                    t_end = ti
                continue
        else:
            dwell_start = None
        if ti > timeout:
            t_end = ti
            break
    return starts, ends, t_end


def stl_robustness_eval(t, P, scene, dyn_s0):
    """Returns (ρ, dict of sub-formula robustness). A sub-formula whose time window is not covered by the trajectory is nan (and so is ρ)"""
    tg, Pg = resample(t, P)
    T = len(tg)
    d_safe = np.minimum(static_sdf(Pg, scene, np), dyn_sdf(Pg, tg, dyn_s0, scene, np))
    parts = {"safety": float(np.min(d_safe - scene.robot_radius))}
    D = int(round(scene.dwell / EVAL_DT))
    reach = []
    for k in range(scene.n_goals):
        if T - D <= 0:
            reach.append(np.full(max(T - D, 0), -np.inf))
            parts[scene.goal_names[k]] = float("nan")
            continue
        rho = -goal_sdf(Pg, k, scene, np)                                           # positive inside the goal
        hold = np.min(np.stack([rho[j:T - D + j] for j in range(D + 1)]), axis=0)   # G_[0,d], starting at tg[i]
        a, b = scene.windows[k, 0], scene.windows[k, 1] - scene.dwell
        s = tg[:T - D]
        mask = (s >= a - 1e-9) & (s <= b + 1e-9)
        reach.append(np.where(mask, hold, -np.inf))
        parts[scene.goal_names[k]] = float(reach[-1].max()) if mask.any() else float("nan")
    for j in scene.until_idx:
        not_j = np.minimum.accumulate(goal_sdf(Pg, j, scene, np))[D:]              # outside Gj all the way up to s + d
        v = np.minimum(reach[j - 1], not_j[:len(reach[j - 1])])
        parts["until_" + scene.goal_names[j]] = float(v.max()) if np.isfinite(v).any() else float("nan")
    vals = list(parts.values())
    return (float("nan") if np.isnan(vals).any() else float(min(vals))), parts


def evaluate_run(t, P, V, scene, timeout, dyn_s0, horizon):
    """
    t: (T,) task times (s); P, V: (T, 3) positions, velocities; dyn_s0: initial phases of the moving obstacles in this run; horizon: time horizon of the STL specification (s).
    Returns a dict of metrics
    """
    dyn_s0 = np.zeros(scene.n_dyn) if dyn_s0 is None else np.asarray(dyn_s0, float)
    starts, ends, t_end = task_result(t, P, scene, timeout)
    rho, parts = stl_robustness_eval(*_upto(t, P, max(t_end, horizon)), scene, dyn_s0)
    keep = t <= t_end + 1e-9
    t, P, V = t[keep], P[keep], V[keep]
    d_dyn = dyn_sdf(P, t, dyn_s0, scene, np)
    d_obs = np.minimum(obstacle_sdf(P, scene, np), d_dyn)
    hit = d_obs < scene.robot_radius
    collisions = int(hit[0]) + int(np.sum(hit[1:] & ~hit[:-1]))
    out_of_room = int(np.sum(np.any(P < scene.lo, axis=1) | np.any(P > scene.hi, axis=1)))
    cur = np.array([sum(e is not None and e <= ti for e in ends) for ti in t])     # index of the current goal = number of completed goals
    until_viol = until_violated(P, cur, scene, np)
    until_n = int(until_viol[0]) + int(np.sum(until_viol[1:] & ~until_viol[:-1]))
    window_ok = all(s is not None and scene.windows[k, 0] <= s + 1e-9 and e <= scene.windows[k, 1] + 1e-9
                    for k, (s, e) in enumerate(zip(starts, ends)))
    speed = np.linalg.norm(V, axis=1)
    return {
        "success": bool(window_ok and collisions == 0 and out_of_room == 0 and until_n == 0),
        "goals_reached": sum(e is not None for e in ends),
        "dwell_start": starts, "done": ends, "t_end": float(t_end),
        "collisions": collisions, "min_clear": float(d_obs.min()), "min_clear_dyn": float(d_dyn.min()),
        "out_of_room": out_of_room, "until_violations": until_n,
        "rho": rho, "rho_parts": parts,
        "path_len": float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))),
        "max_speed": float(speed.max()), "mean_speed": float(speed.mean()),
    }
