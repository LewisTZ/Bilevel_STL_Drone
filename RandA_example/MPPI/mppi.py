"""
Low-level MPPI (shared by the Python simulation and the ROS node), cf. mppi_optimize_step in STL-BiNPI maze_example/rlmppi.py
cost = control cost + tracking of the RL reference + penalty on violating the time-varying CBF
The CBF has two parts (static safety has the larger weight: when they conflict, arrive late rather than collide):
  h_safe   = distance to obstacles / walls / floor / ceiling - robot_radius (from env_room.yaml);
             for until-goals Gj that are not yet due, also take the min with (distance to the surface of Gj - UNTIL_MARGIN) (until constraint)
  h_funnel = min_k [ SLOPE*max(t_k - t, 0) - margin - d(p, G_k(t)) ], k over all unfinished goals,
             d = distance to the surface of the goal region at time t: far away scene.goal_dist (geodesic, the funnel shrinks along the path around obstacles),
             close by the straight-line distance; for a moving goal the funnel center moves with the goal (each prediction step uses its own time t)
The funnel shrinks inside the goal radius at the RL-selected time t_k and stays there (dwell phase), matching the F G structure of the STL.
Yaw: the yaw rate omega follows the EGO-style look-ahead rule of nominal_yaw_rate (not sampled, same for all samples); cost in yaw_cost (see "yaw" in Cfg)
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
from common.scene import goal_dist, goal_sdf, static_sdf  # noqa: E402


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
        sd = goal_sdf(p, k, t, sc, xp)
        # distance to the surface of the goal region: exact SDF close by, 3D geodesic distance (around obstacles) far away
        d = xp.where(sd < Cfg.FUNNEL_NEAR, sd, goal_dist(p, k, t, sc, xp, geo[0], geo[1]))
        hk = Cfg.FUNNEL_SLOPE * xp.maximum(time_vars_s[k] - t, 0.0) - Cfg.GOAL_R_MARGIN - d
        h_funnel = xp.where(k >= goal_k, xp.minimum(h_funnel, hk), h_funnel)
    return h_safe, h_funnel


def _integrate(p, v, a):
    """One double-integrator step; the speed norm is clipped to V_MAX (same as double_integrator in RL training)"""
    v_new = v + a * Cfg.DT_MPPI
    n = jnp.linalg.norm(v_new, axis=-1, keepdims=True)
    v_new = v_new * jnp.minimum(1.0, Cfg.V_MAX / jnp.maximum(n, 1e-6))
    return p + 0.5 * (v + v_new) * Cfg.DT_MPPI, v_new


def _wrap(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


def yaw_cost(v, psi, omega, xp=np):
    speed = xp.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)
    cos_d = (v[..., 0] * xp.cos(psi) + v[..., 1] * xp.sin(psi)) / xp.maximum(speed, 1e-6)
    blind = xp.maximum(speed - Cfg.V_FREE, 0.0) * xp.maximum(np.cos(Cfg.YAW_DEADBAND) - cos_d, 0.0)
    return Cfg.W_YAW * blind + Cfg.R_YAW * omega ** 2


def nominal_yaw_rate(x, psi0, U):
    """
    Nominal yaw rate (N,), used as the mean of the MPPI samples. Desired heading as in EGO-Planner traj_server::calculate_yaw:
    the desired heading at step i = horizontal direction from that point on the nominal trajectory to the point YAW_LOOKAHEAD s later (last point beyond the horizon);
    keep the current heading when the horizontal distance between the two points is <= YAW_MIN_DIST.
    Tracking: proportional omega = error / YAW_TRACK_TAU, limited to YAW_RATE_MAX; multiplied by a low-speed gain: 0 (hold heading) when the maximum nominal
    horizontal speed within YAW_LOOKAHEAD s from step i is <= YAW_HOLD_SPEED, rising linearly to 1 at V_FREE. While hovering the look-ahead direction comes from small residual accelerations (almost noise);
    the former rule "turn at full rate when the error exceeds one step of turning" made omega flip between ±YAW_RATE_MAX, causing visible translational disturbance in simulation.
    The gain uses the speed in the look-ahead window instead of the current speed: the vehicle starts turning while still hovering when the nominal trajectory is about to depart, not after departing (e.g. when leaving through the gap at G1)
    """
    N, dt = U.shape[0], Cfg.DT_MPPI ##N is the number of steps, dt is the time step for MPPI
    L = int(round(Cfg.YAW_LOOKAHEAD / dt))  # L is the number of steps to look ahead for yaw calculation

    def roll(s, a):  # roll forward one step
        p, v = _integrate(s[:3], s[3:6], a)
        s = jnp.concatenate([p, v])
        return s, s
    _, S = jax.lax.scan(roll, x[:6], U, unroll = 10)
    P_all = jnp.concatenate([x[None, :3], S[:, :3]])                  # (N+1, 3), p[0] is current position
    d = P_all[jnp.minimum(jnp.arange(N) + 1 + L, N)] - P_all[1:]     
    dis = jnp.hypot(d[:, 0], d[:, 1]) > Cfg.YAW_MIN_DIST
    target = jnp.arctan2(d[:, 1], d[:, 0])  # future target yaw (rad) for each step, wrap to (-pi, pi]
    speed = jnp.hypot(S[:, 3], S[:, 4])     # future xy-plane-speed  for each step in whole N steps                  
    v_ahead_max = speed[jnp.minimum(jnp.arange(N)[:, None] + jnp.arange(L + 1)[None, :], N - 1)].max(axis=1)
    gain = dis * jnp.clip((v_ahead_max - Cfg.YAW_HOLD_SPEED) / (Cfg.V_FREE - Cfg.YAW_HOLD_SPEED), 0.0, 1.0)

    def track(psi, inp):
        th, g = inp
        omega = jnp.clip(g * _wrap(th - psi) / Cfg.YAW_TRACK_TAU, -Cfg.YAW_RATE_MAX, Cfg.YAW_RATE_MAX)
        return psi + omega * dt, omega
    _, omega = jax.lax.scan(track, psi0, (target, gain),unroll = 10)
    return omega


def _build_solver(scene):
    N, K, dt = Cfg.N_MPPI, Cfg.K_MPPI, Cfg.DT_MPPI

    @jax.jit
    def solve(U, key, x, psi0, t, ref, goal_k, time_vars_s, geo, w_track):
        noise = jax.random.normal(key, (K, N, 3)) * Cfg.NOISE_SIGMA
        noise = noise.at[0].set(0.0)                                  # keep one nominal trajectory
        A = jnp.clip(U[None] + noise, -Cfg.A_MAX, Cfg.A_MAX)
        # Yaw is not sampled: all samples use the nominal rate of the look-ahead rule (sample weights are set almost only by translational cost, so weighting yaw noise only adds command jitter; no improvement in tests).
        # The yaw cost still uses each sample's own velocity: samples translating fast before the nose has turned are penalized, so MPPI slows down first
        omega = nominal_yaw_rate(x, psi0, U)

        def body(carry, inp):
            p, v, psi, cost = carry
            a, om, ref_i, t_i = inp
            p, v = _integrate(p, v, a)
            psi = psi + om * dt
            h_safe, h_funnel = barriers(p, t_i, goal_k, time_vars_s, scene, geo, jnp)
            e_p = p - ref_i[:3]
            e_v = v - ref_i[3:6]
            cost = cost + (w_track * (Cfg.Q_POS * jnp.sum(e_p * e_p, -1) + Cfg.Q_VEL * jnp.sum(e_v * e_v, -1))
                           + Cfg.R_CTRL * jnp.sum(a * a, -1) + Cfg.W_SAFE * jnp.maximum(-h_safe, 0.0)
                           + Cfg.W_CBF * jnp.maximum(-h_funnel, 0.0) + yaw_cost(v, psi, om, jnp)) * dt
            return (p, v, psi, cost), p

        init = (jnp.broadcast_to(x[:3], (K, 3)), jnp.broadcast_to(x[3:6], (K, 3)), jnp.full(K, psi0), jnp.zeros(K))
        ts = t + dt * jnp.arange(1, N + 1)
        (_, _, _, cost), P = jax.lax.scan(body, init, (A.transpose(1, 0, 2), omega, ref, ts),unroll = 10)

        gap = jnp.sort(cost)[int(Cfg.TEMP_QUANTILE * K)] - cost.min()          # cost gap between the TEMP_QUANTILE*K-th best sample and the best one
        lam = jnp.maximum(Cfg.TEMPERATURE, Cfg.TEMP_ADAPT * gap)               # adaptive temperature, see config
        w = jax.nn.softmax(-(cost - cost.min()) / lam)
        U_opt = jnp.einsum("k,knd->nd", w, A)
        W_opt = omega

        def nominal(s, a):                                            # re-integrate the nominal trajectory with the optimal control sequence
            p, v = _integrate(s[:3], s[3:6], a)
            s = jnp.concatenate([p, v])
            return s, s
        _, traj = jax.lax.scan(nominal, x[:6], U_opt, unroll = 10)
        psi_traj = psi0 + jnp.cumsum(W_opt) * dt                      # optimal yaw sequence (not wrapped)
        return U_opt, traj, P.transpose(1, 0, 2), W_opt, psi_traj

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
        self._solve(jnp.zeros((self.N, 3)), self.key, jnp.zeros(6), 0.0, 0.0, jnp.zeros((self.N, 6)), 0,
                    jnp.zeros(scene.n_goals), self.geo, 1.0)[0].block_until_ready()
        self._yaw_rate = jax.jit(nominal_yaw_rate)

    def yaw_rate(self, x, psi, U):
        """Yaw rate of the look-ahead rule of nominal_yaw_rate for a given acceleration sequence U (N, 3) (only used by the RL-only ablation mode)"""
        return float(self._yaw_rate(jnp.asarray(x[:6], jnp.float32), float(psi), jnp.asarray(U, jnp.float32))[0])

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

    def step(self, x, psi, t, ref, goal_k, time_vars_s, track=1.0):

        self.key, sub = jax.random.split(self.key)
        U_opt, traj, P, W_opt, psi_traj = self._solve(
            jnp.asarray(self.U, jnp.float32), sub, jnp.asarray(x[:6], jnp.float32), float(psi), float(t),
            jnp.asarray(ref, jnp.float32), int(goal_k), jnp.asarray(time_vars_s, jnp.float32), self.geo, float(track))
        U_opt, traj = np.asarray(U_opt, float), np.asarray(traj, float)
        self.U = np.concatenate([U_opt[1:], U_opt[-1:]])
        return U_opt[0], traj, P, float(W_opt[0]), np.asarray(psi_traj, float)
