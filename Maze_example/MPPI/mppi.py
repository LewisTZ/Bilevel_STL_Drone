"""
Low-level MPPI (shared by the Python simulation and the ROS node), cf. mppi_optimize_step in STL-BiNPI maze_example/rlmppi.py
cost = control cost + tracking of the RL reference + penalty on violating the time-varying CBF
The CBF has two parts (static safety has the larger weight: when they conflict, arrive late rather than collide):
  h_safe   = distance to static obstacles / walls / floor / ceiling / moving obstacles (at their predicted positions) - robot_radius (from env_room.yaml),
             for until-goals Gj that are not yet due, also take the min with (distance to the surface of Gj - UNTIL_MARGIN) (until constraint)
  h_funnel = min_k [ SLOPE*max(t_k - t, 0) - margin - d(p, G_k) ], k over all unfinished goals,
             d = distance to the goal region surface: geodesic far away (the funnel shrinks along the path around obstacles), straight-line nearby
The funnel shrinks inside the goal radius at the RL-selected time t_k and stays there (dwell phase), matching the F G structure of the STL.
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
from common.scene import dyn_sdf, goal_sdf, static_sdf  # noqa: E402


def geo_lookup(p, k, scene, geo, xp=np):
    """Same as scene.geodesic_dist, but the geodesic table geo is passed in by the caller (a jit argument in JAX, so the table of a dozen MB is not compiled as a constant)"""
    ijk = xp.clip(xp.round((p[..., :3] - scene.lo) / scene.geo_res), 0, scene.geo_n - 1).astype(np.int32)
    return geo[k, ijk[..., 0], ijk[..., 1], ijk[..., 2]]


def barriers(p, t, goal_k, time_vars_s, dyn_s0, scene, geo, xp=np):
    """
    p: (..., 3); t: time (s); goal_k: index of the current goal (traced in JAX); time_vars_s: arrival times of the goals (s);
    dyn_s0: initial phases of the moving obstacles (n_dyn,). Returns (safety h_safe, time-varying funnel h_funnel).
    jnp inside MPPI; numpy when the controller logs the current h
    """
    sc = scene
    h_safe = xp.minimum(static_sdf(p, sc, xp), dyn_sdf(p, t, dyn_s0, sc, xp)) - sc.robot_radius
    for j in sc.until_idx:                     # until: keep away from Gj before it is due
        h_safe = xp.where(goal_k < j, xp.minimum(h_safe, goal_sdf(p, j, sc, xp) - Cfg.UNTIL_MARGIN), h_safe)
    h_funnel = xp.full(p.shape[:-1], xp.inf)
    for k in range(sc.n_goals):                # only unfinished goals k >= goal_k
        sd = goal_sdf(p, k, sc, xp)
        # distance to the surface of the goal region: exact SDF close by, 3D geodesic distance (around obstacles) far away
        d = xp.where(sd < Cfg.FUNNEL_NEAR, sd, geo_lookup(p, k, sc, geo, xp))
        hk = Cfg.FUNNEL_SLOPE * xp.maximum(time_vars_s[k] - t, 0.0) - Cfg.GOAL_R_MARGIN - d
        h_funnel = xp.where(k >= goal_k, xp.minimum(h_funnel, hk), h_funnel)
    return h_safe, h_funnel


def _integrate(p, v, a):
    """One double-integrator step; the speed norm is clipped to V_MAX (same as double_integrator in RL training)"""
    v_new = v + a * Cfg.DT_MPPI
    n = jnp.linalg.norm(v_new, axis=-1, keepdims=True)
    v_new = v_new * jnp.minimum(1.0, Cfg.V_MAX / jnp.maximum(n, 1e-6))
    return p + 0.5 * (v + v_new) * Cfg.DT_MPPI, v_new


def _build_solver(scene):
    N, K, dt = Cfg.N_MPPI, Cfg.K_MPPI, Cfg.DT_MPPI

    @jax.jit
    def solve(U, key, x, t, ref, goal_k, time_vars_s, dyn_s0, geo, w_track):
        noise = jax.random.normal(key, (K, N, 3)) * Cfg.NOISE_SIGMA
        noise = noise.at[0].set(0.0)                                  # keep one nominal trajectory
        A = jnp.clip(U[None] + noise, -Cfg.A_MAX, Cfg.A_MAX)

        def body(carry, inp):
            p, v, cost = carry
            a, ref_i, t_i = inp
            p, v = _integrate(p, v, a)
            h_safe, h_funnel = barriers(p, t_i, goal_k, time_vars_s, dyn_s0, scene, geo, jnp)
            e_p = p - ref_i[:3]
            e_v = v - ref_i[3:6]
            cost = cost + (w_track * (Cfg.Q_POS * jnp.sum(e_p * e_p, -1) + Cfg.Q_VEL * jnp.sum(e_v * e_v, -1))
                           + Cfg.R_CTRL * jnp.sum(a * a, -1) + Cfg.W_SAFE * jnp.maximum(-h_safe, 0.0)
                           + Cfg.W_CBF * jnp.maximum(-h_funnel, 0.0)) * dt
            return (p, v, cost), p

        init = (jnp.broadcast_to(x[:3], (K, 3)), jnp.broadcast_to(x[3:6], (K, 3)), jnp.zeros(K))
        ts = t + dt * jnp.arange(1, N + 1)
        (_, _, cost), P = jax.lax.scan(body, init, (A.transpose(1, 0, 2), ref, ts))

        w = jax.nn.softmax(-(cost - cost.min()) / Cfg.TEMPERATURE)
        U_opt = jnp.einsum("k,knd->nd", w, A)

        def nominal(s, a):                                            # re-integrate the nominal trajectory with the optimal control sequence
            p, v = _integrate(s[:3], s[3:6], a)
            s = jnp.concatenate([p, v])
            return s, s
        _, traj = jax.lax.scan(nominal, x[:6], U_opt)
        return U_opt, traj, P.transpose(1, 0, 2)

    return solve


class MPPI:
    def __init__(self, scene, seed=0):
        self.scene = scene
        self.N = Cfg.N_MPPI
        self.U = np.zeros((self.N, 3))
        self.key = jax.random.PRNGKey(seed)
        self.geo = jnp.asarray(scene.geo)
        self._solve = _build_solver(scene)
        # compile in advance (the first call takes a few seconds) so that the first deployed step does not stall
        self._solve(jnp.zeros((self.N, 3)), self.key, jnp.zeros(6), 0.0, jnp.zeros((self.N, 6)), 0,
                    jnp.zeros(scene.n_goals), jnp.zeros(scene.n_dyn), self.geo, 1.0)[0].block_until_ready()

    def warm_start(self, rl_actions):
        """Initialize the nominal control from the RL action sequence (each RL step repeated DT_RL/DT_MPPI times), ZOH warm start as in STL-BiNPI maze_example"""
        rep = int(round(Cfg.DT_RL / Cfg.DT_MPPI))
        U = np.repeat(rl_actions, rep, axis=0)
        if len(U) < self.N:
            U = np.concatenate([U, np.repeat(U[-1:], self.N - len(U), axis=0)])
        self.U = U[: self.N].copy()

    def barriers(self, p, t, goal_k, time_vars_s, dyn_s0=None):
        """numpy version, for logging and display. p: (..., 3); returns (safety h_safe, time-varying funnel h_funnel)"""
        return barriers(p, t, goal_k, np.asarray(time_vars_s), dyn_s0, self.scene, self.scene.geo, np)

    def barrier(self, p, t, goal_k, time_vars_s, dyn_s0=None):
        """Total h(p, t) = min(safety, funnel), for logging and display"""
        return np.minimum(*self.barriers(p, t, goal_k, time_vars_s, dyn_s0))

    def step(self, x, t, ref, goal_k, time_vars_s, hold_goal=None, dyn_s0=None, track=1.0):
        """
        x: current state [p, v]; t: task time (s); ref: (N, 6) reference states
        goal_k: index of the current goal; time_vars_s: arrival times of the goals (s)
        hold_goal: goal point during the dwell phase; the reference becomes hovering at the goal center
        dyn_s0: initial phases of the moving obstacles, used to predict their positions at each sampled time
        track: multiplier of the reference-tracking cost (0 only near the goal in the MPPI-only ablation mode; the goal is always tracked with hold_goal)
        Returns (a0, optimal predicted trajectory (N, 6), positions of the sampled trajectories (K, N, 3))
        """
        N = self.N
        if hold_goal is not None:
            ref = np.concatenate([np.repeat(hold_goal[None], N, 0), np.zeros((N, 3))], axis=1)
        dyn_s0 = np.zeros(self.scene.n_dyn) if dyn_s0 is None else dyn_s0
        self.key, sub = jax.random.split(self.key)
        U_opt, traj, P = self._solve(jnp.asarray(self.U, jnp.float32), sub, jnp.asarray(x[:6], jnp.float32),
                                     float(t), jnp.asarray(ref, jnp.float32), int(goal_k),
                                     jnp.asarray(time_vars_s, jnp.float32), jnp.asarray(dyn_s0, jnp.float32),
                                     self.geo, 1.0 if hold_goal is not None else float(track))
        U_opt, traj = np.asarray(U_opt, float), np.asarray(traj, float)
        self.U = np.concatenate([U_opt[1:], U_opt[-1:]])
        return U_opt[0], traj, np.asarray(P)
