"""
Evaluation of deployed trajectories (for ablations): uses only the trajectory itself with true sizes, independent of the controller mode and its internal goal logic
  task_result         same check as the ROS task manager: in order, after entering the current goal with its time window open,
                      staying dwell seconds continuously completes it, leaving restarts the timer; the task ends when all are completed or on timeout.
                      Its bookkeeping check (success_task_logic) = all completed with [dwell start, completion] within each time window, dwell starts of consecutive GF visits
                      at most every − dwell apart, no collision, never left the room, until not violated. It is stricter than the STL: the dwell start is taken when the time window opens
                      and the vehicle is already inside, so if the first visit of a GF region arrives early, every later visit must enter exactly when its window opens; for reference only
  stl_robustness_eval STL robustness (true goal sizes and robot_radius, not the enlarged goals / relaxed safety radius of training):
                      φ = G (distance to obstacles / walls / floor / ceiling >= robot_radius) ∧ ⋀_k F_[a_k, b_k−d_k] G_[0,d_k] (inside G_k)
                          ∧ ⋀_{R: GF} G_[a_R, b_R−c_R] F_[0, c_R−d_R] G_[0,d_R] (inside R) ∧ ⋀_{j: until} (¬G_j) U (dwell in G_{j−1} completed)
                      the visits of a GF region (every) do not get separate F sub-formulas; the whole region is one GF sub-formula
                      the trajectory is first linearly interpolated in time onto a uniform EVAL_DT grid; ρ > 0 means the specification is satisfied
  evaluate_run        both combined. Success = STL robustness ρ > 0 (same criterion as the training success rate; ρ is nan and counts as failure when the trajectory does not cover all time windows).
                      collisions, safety distance etc. are counted until the task ends (all completed or timeout), as in the task manager;
                      the STL robustness uses the trajectory up to max(task end, horizon) according to the time horizon of the specification (in ROS the task manager's ~record_until
                      records up to the horizon). Otherwise, when the last goal has dwell 0, recording stops on entry and that sub-formula is always ~0
"""
import numpy as np

from common.scene import goal_sdf, obstacle_sdf, static_sdf, until_violated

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
        if goal_sdf(p, cur, ti, scene, np) <= 0.0:
            if dwell_start is None and ti >= scene.windows[cur, 0]:
                dwell_start = ti
            if dwell_start is not None and ti - dwell_start >= scene.goal_dwell[cur] - 1e-9:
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


def _gf_eval(tg, hold, g):
    """
    GF sub-formula G_[a, b−c] F_[0, c−d] G_[0, d]: for t in [a, b−c] take max_{s in [t, t+c−d]} hold(s), then min over t.
    hold[i]: robustness of dwelling d seconds from tg[i]. nan when the trajectory does not cover [a, b]
    """
    if hold is None or len(hold) == 0 or tg[0] > g["a"] + EVAL_DT or tg[len(hold) - 1] < g["b"] - g["dwell"] - EVAL_DT:
        return float("nan")
    E = int(round(g["gap"] / EVAL_DT))
    h = np.concatenate([hold, np.full(E + 1, -np.inf)])
    F = h[:len(hold)].copy()
    for j in range(1, E + 1):                       # sliding-window maximum: F[i] = max(h[i .. i+E])
        np.maximum(F, h[j:j + len(hold)], out=F)
    mask = (tg[:len(hold)] >= g["a"] - 1e-9) & (tg[:len(hold)] <= g["b"] - g["every"] + 1e-9)
    return float(F[mask].min()) if mask.any() else float("nan")


def _eventually_trace(rho, E):
    """Offline F_[0,E] rho; -inf at the end of the trajectory where the window is incomplete."""
    h = np.concatenate([rho, np.full(E, -np.inf)])
    out = h[:len(rho)].copy()
    for j in range(1, E + 1):
        np.maximum(out, h[j:j + len(rho)], out=out)
    return out


def stl_robustness_eval(t, P, scene):
    """Returns (ρ, dict of sub-formula robustness). A sub-formula whose time window is not covered by the trajectory is nan (and so is ρ)"""
    tg, Pg = resample(t, P)
    T = len(tg)
    parts = {"safety": float(np.min(static_sdf(Pg, scene, np) - scene.robot_radius))}
    reach, holds = [], {}
    for k in range(scene.n_goals):
        D = int(round(scene.goal_dwell[k] / EVAL_DT))
        if T - D <= 0:
            reach.append(np.full(max(T - D, 0), -np.inf))
            if scene.goal_gf[k] < 0 and not scene.goal_formula_child[k]:
                parts[scene.goal_names[k]] = float("nan")
            continue
        rho = -goal_sdf(Pg, k, tg, scene, np)                                       # positive inside the goal
        hold = np.min(np.stack([rho[j:T - D + j] for j in range(D + 1)]), axis=0)   # G_[0,d], starting at tg[i]
        a, b = scene.windows[k, 0], scene.windows[k, 1] - scene.goal_dwell[k]
        s = tg[:T - D]
        mask = (s >= a - 1e-9) & (s <= b + 1e-9)
        reach.append(np.where(mask, hold, -np.inf))
        holds[k] = hold
        if scene.goal_gf[k] < 0 and not scene.goal_formula_child[k]:
            parts[scene.goal_names[k]] = float(reach[-1].max()) if mask.any() else float("nan")
    for g in scene.gf:
        if "pair_goal" in g:
            k1, k2 = g["k0"], g["pair_goal"]
            rho1 = -goal_sdf(Pg, k1, tg, scene, np)
            rho2 = -goal_sdf(Pg, k2, tg, scene, np)
            pair = np.minimum(rho1, _eventually_trace(rho2, int(round(g["pair_within"] / EVAL_DT))))
            parts[g["name"]] = _gf_eval(tg, pair, g)
        else:
            parts[g["name"]] = _gf_eval(tg, holds.get(g["k0"]), g)
    for j in scene.until_idx:
        D = int(round(scene.goal_dwell[j - 1] / EVAL_DT))
        not_j = np.minimum.accumulate(goal_sdf(Pg, j, tg, scene, np))[D:]          # outside Gj all the time up to s + d
        v = np.minimum(reach[j - 1], not_j[:len(reach[j - 1])])
        parts["until_" + scene.goal_names[j]] = float(v.max()) if np.isfinite(v).any() else float("nan")
    vals = list(parts.values())
    return (float("nan") if np.isnan(vals).any() else float(min(vals))), parts


def evaluate_run(t, P, V, scene, timeout, horizon):
    """t: (T,) task time (s); P, V: (T, 3) position, velocity; horizon: time horizon of the STL specification (s). Returns a dict of metrics"""
    starts, ends, t_end = task_result(t, P, scene, timeout)
    rho, parts = stl_robustness_eval(*_upto(t, P, max(t_end, horizon)), scene)
    keep = t <= t_end + 1e-9
    t, P, V = t[keep], P[keep], V[keep]
    d_obs = obstacle_sdf(P, scene, np)
    hit = d_obs < scene.robot_radius
    collisions = int(hit[0]) + int(np.sum(hit[1:] & ~hit[:-1]))
    out_of_room = int(np.sum(np.any(P < scene.lo, axis=1) | np.any(P > scene.hi, axis=1)))
    # until: index of the current goal = number of completed goals
    cur = np.array([sum(e is not None and e <= ti for e in ends) for ti in t])
    until_viol = until_violated(P, cur, scene, np)
    until_n = int(until_viol[0]) + int(np.sum(until_viol[1:] & ~until_viol[:-1]))
    window_ok = scene.times_ok(starts, ends)       # within each time window + spacing of consecutive visits of the same GF region
    speed = np.linalg.norm(V, axis=1)
    return {
        "success": bool(np.isfinite(rho) and rho > 0),
        "success_task_logic": bool(window_ok and collisions == 0 and out_of_room == 0 and until_n == 0),
        "goals_reached": sum(e is not None for e in ends),
        "dwell_start": starts, "done": ends, "t_end": float(t_end),
        "collisions": collisions, "min_clear": float(d_obs.min()), "out_of_room": out_of_room, "until_violations": until_n,
        "rho": rho, "rho_parts": parts,
        "path_len": float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))),
        "max_speed": float(speed.max()), "mean_speed": float(speed.mean()),
    }
