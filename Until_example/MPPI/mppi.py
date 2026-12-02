"""
Low-level MPPI (shared by the Python simulation and the ROS node), cf. mppi_optimize_step in STL-BiNPI maze_example/rlmppi.py
cost = control cost + tracking of the RL reference + penalty on violating the time-varying CBF
The CBF has two parts (static safety has the larger weight: when they conflict, arrive late rather than collide):
  h_safe   = distance to obstacles / walls / floor / ceiling - robot_radius (from env_room.yaml);
             for until-goals Gj that are not yet due, also take the min with (distance to the surface of Gj - UNTIL_MARGIN) (until constraint)
  h_funnel = min_k [ SLOPE*max(t_k - t, 0) - margin - d(p, G_k(t)) ], k over all unfinished goals,
             d = straight-line distance (SDF) to the surface of the goal region at time t; for a moving goal the funnel center moves with the goal (each prediction step uses its own time t)
The funnel shrinks inside the goal radius at the RL-selected time t_k and stays there (dwell phase), matching the F G structure of the STL.
No yaw control: the controls are only the 3D acceleration; the nose keeps its takeoff heading (see "heading" in Cfg)
As in STL-BiNPI maze_example, JAX jit + lax.scan compile it into one GPU program: 150 steps x 512 samples take about 4 ms per step, meeting the hard 50 Hz deadline
"""
import os
import sys

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # do not preallocate GPU memory (GPU shared with RViz / simulator)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import Cfg  # noqa: E402
from common.scene import goal_sdf, static_sdf  # noqa: E402


def barriers(p, t, goal_k, time_vars_s, scene, geo, xp=np):
    """
    p: (..., 3); t: time (s); goal_k: index of the current goal (traced in JAX); time_vars_s: arrival times of the goals (s);
    returns (safety h_safe, time-varying funnel h_funnel).
    jnp inside MPPI; numpy when the controller logs the current h
    """
    sc = scene
    h_safe = static_sdf(p, sc, xp) - sc.robot_radius
    for j in sc.until_idx:                     # until: keep away from Gj before it is due
        h_safe = xp.where(goal_k < j, xp.minimum(h_safe, goal_sdf(p, j, t, sc, xp) - Cfg.UNTIL_MARGIN), h_safe)
    h_funnel = xp.full(p.shape[:-1], xp.inf)
    for k in range(sc.n_goals):                # only unfinished goals k >= goal_k
        d = goal_sdf(p, k, t, sc, xp)          # straight-line distance to the goal region surface (SDF, negative inside)
        hk = Cfg.FUNNEL_SLOPE * xp.maximum(time_vars_s[k] - t, 0.0) - Cfg.GOAL_R_MARGIN - d
        h_funnel = xp.where(k >= goal_k, xp.minimum(h_funnel, hk), h_funnel)
    return h_safe, h_funnel


def _integrate(p, v, a):
    """One double-integrator step; the speed norm is clipped to V_MAX (same as double_integrator in RL training)"""
    v_new = v + a * Cfg.DT_MPPI
    n = jnp.linalg.norm(v_new, axis=-1, keepdims=True)
    v_new = v_new * jnp.minimum(1.0, Cfg.V_MAX / jnp.maximum(n, 1e-6))
    return p + 0.5 * (v + v_new) * Cfg.DT_MPPI, v_new


def prediction_progress(p, t, goal_k, dwell_start, time_vars_s, scene, xp=np):
    """Each predicted trajectory advances its own visit state; leaving the real goal restarts the timer, a goal is not released just by its planned time.

    dwell_start = -1 means the dwell has not started. The state of the actual executor is only the initial value of the prediction; predicted completion does not
    change the actual task progress. When k == n_goals the completed state is kept and indexing stays safe.
    """
    ki = xp.minimum(goal_k, scene.n_goals - 1)
    inside = ((goal_k < scene.n_goals) & (t >= xp.asarray(time_vars_s)[ki])
              & (goal_sdf(p, ki, t, scene, xp) <= 0.0))
    started = xp.where(inside, xp.where(dwell_start >= 0.0, dwell_start, t), -1.0)
    done = inside & (t - started >= xp.asarray(scene.goal_dwell)[ki] - 1e-6)
    return xp.where(done, goal_k + 1, goal_k), xp.where(done, -1.0, started)


def _build_solver(scene):
    N, K, dt = Cfg.N_MPPI, Cfg.K_MPPI, Cfg.DT_MPPI

    @jax.jit
    def solve(U, key, x, t, ref, goal_k, time_vars_s, geo, w_track, dwell_start=-1.0):
        noise = jax.random.normal(key, (K, N, 3)) * Cfg.NOISE_SIGMA
        noise = noise.at[0].set(0.0)                                  # keep one nominal trajectory
        A = jnp.clip(U[None] + noise, -Cfg.A_MAX, Cfg.A_MAX)

        def body(carry, inp):
            p, v, cost, pred_k, pred_start = carry
            a, ref_i, t_i = inp
            p, v = _integrate(p, v, a)
            # the old goal is released only after this sampling step; the completing end point itself must still satisfy the old goal's constraint.
            h_safe, h_funnel = barriers(p, t_i, pred_k, time_vars_s, scene, geo, jnp)
            pred_k, pred_start = prediction_progress(p, t_i, pred_k, pred_start, time_vars_s, scene, jnp)
            e_p = p - ref_i[:3]
            e_v = v - ref_i[3:6]
            cost = cost + (w_track * (Cfg.Q_POS * jnp.sum(e_p * e_p, -1) + Cfg.Q_VEL * jnp.sum(e_v * e_v, -1))
                           + Cfg.R_CTRL * jnp.sum(a * a, -1) + Cfg.W_SAFE * jnp.maximum(-h_safe, 0.0)
                           + Cfg.W_CBF * jnp.maximum(-h_funnel, 0.0)) * dt
            return (p, v, cost, pred_k, pred_start), p

        init = (jnp.broadcast_to(x[:3], (K, 3)), jnp.broadcast_to(x[3:6], (K, 3)), jnp.zeros(K),
                jnp.full(K, goal_k, dtype=jnp.int32), jnp.full(K, dwell_start))
        ts = t + dt * jnp.arange(1, N + 1)
        (_, _, cost, _, _), P = jax.lax.scan(
            body, init, (A.transpose(1, 0, 2), ref, ts), unroll=10)

        gap = jnp.sort(cost)[int(Cfg.TEMP_QUANTILE * K)] - cost.min()          # cost gap between the TEMP_QUANTILE*K-th best sample and the best one
        lam = jnp.maximum(Cfg.TEMPERATURE, Cfg.TEMP_ADAPT * gap)               # adaptive temperature, see config
        w = jax.nn.softmax(-(cost - cost.min()) / lam)
        U_opt = jnp.einsum("k,knd->nd", w, A)

        def nominal(s, a):                                            # re-integrate the nominal trajectory with the optimal control sequence
            p, v = _integrate(s[:3], s[3:6], a)
            s = jnp.concatenate([p, v])
            return s, s
        _, traj = jax.lax.scan(nominal, x[:6], U_opt, unroll = 10)
        return U_opt, traj, P.transpose(1, 0, 2)

    return solve


class MPPI:
    def __init__(self, scene, seed=0):
        self.scene = scene
        self.N = Cfg.N_MPPI
        self.U = np.zeros((self.N, 3))
        self.key = jax.random.PRNGKey(seed)
        self.geo = (jnp.asarray(scene.geo), jnp.asarray(scene.geo_phase))   # geodesic distance tables (incl. phases of moving goals)
        self._solve = _build_solver(scene)
        # compile in advance (the first call takes a few seconds) so that the first deployed step does not stall
        self._solve(jnp.zeros((self.N, 3)), self.key, jnp.zeros(6), 0.0, jnp.zeros((self.N, 6)), 0,
                    jnp.zeros(scene.n_goals), self.geo, 1.0, -1.0)[0].block_until_ready()

    def warm_start(self, rl_actions):
        """Initialize the nominal control from the RL action sequence (each RL step repeated DT_RL/DT_MPPI times), ZOH warm start as in STL-BiNPI maze_example"""
        rep = int(round(Cfg.DT_RL / Cfg.DT_MPPI))
        U = np.repeat(rl_actions, rep, axis=0)
        if len(U) < self.N:
            U = np.concatenate([U, np.repeat(U[-1:], self.N - len(U), axis=0)])
        self.U = U[: self.N].copy()

    def barriers(self, p, t, goal_k, time_vars_s):
        """numpy version, for logging and display. p: (..., 3); returns (safety h_safe, time-varying funnel h_funnel)"""
        return barriers(p, t, goal_k, np.asarray(time_vars_s), self.scene, (self.scene.geo, self.scene.geo_phase), np)

    def barrier(self, p, t, goal_k, time_vars_s):
        """Total h(p, t) = min(safety, funnel), for logging and display"""
        return np.minimum(*self.barriers(p, t, goal_k, time_vars_s))

    def step(self, x, t, ref, goal_k, time_vars_s, track=1.0, dwell_start=None):

        self.key, sub = jax.random.split(self.key)
        U_opt, traj, P = self._solve(
            jnp.asarray(self.U, jnp.float32), sub, jnp.asarray(x[:6], jnp.float32), float(t),
            jnp.asarray(ref, jnp.float32), int(goal_k), jnp.asarray(time_vars_s, jnp.float32), self.geo,
            float(track),
            -1.0 if dwell_start is None else float(dwell_start))
        U_opt, traj = np.asarray(U_opt, float), np.asarray(traj, float)
        self.U = np.concatenate([U_opt[1:], U_opt[-1:]])
        return U_opt[0], traj, P
