"""
Bi-level controller (shared by the Python simulation and the ROS node)
  High-level RL (5 Hz): the policy outputs the 3D acceleration mean, rolled out for 3 s to give the reference trajectory
  Low-level MPPI (50 Hz): tracks the reference + time-varying CBF, outputs the acceleration command and the nominal trajectory
Goal logic as in training: after t >= t_k, enter goal k (true region) and stay dwell seconds continuously (dwell=0: done on entry) before switching to the next goal
goals marked until must not be entered before they are due (until constraint, guaranteed by h_safe in MPPI)
Yaw (heading) is optimized by MPPI together with the translation (yaw rate is the 4th control; nominal value as in EGO-Planner, heading towards the point 1 s ahead);
the controller integrates the yaw rate from MPPI into the yaw command
ablation mode (see "ablation" in Cfg): full = bi-level; rl = high level only; mppi = low level only
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import Cfg  # noqa: E402
from common.policy_np import PolicyNP  # noqa: E402
from common.scene import Scene, goal_center, goal_sdf, goal_vel  # noqa: E402
from MPPI.mppi import MPPI  # noqa: E402

MODES = ("full", "rl", "mppi")


class BilevelController:
    def __init__(self, scene=None, model_dir=None, seed=0, mode="full"):
        if mode not in MODES:
            raise ValueError("mode must be one of %s, got %r" % (MODES, mode))
        self.mode = mode
        self.scene = scene or Scene()
        if mode == "mppi":          # low level only: no network loaded
            self.policy = None
        else:
            self.policy = PolicyNP(self.scene, model_dir) if model_dir else PolicyNP(self.scene)
        self.mppi = MPPI(self.scene, seed)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.t_vars = None          # arrival times (RL steps)
        self.k = 0                  # current goal
        self.dwell_start = None     # time (s) at which the valid dwell in the current goal started
        self.prog_last = 0          # task index of the previous RL step (for p_prev)
        self.done_times = [None] * self.scene.n_goals   # completion time of each goal (s); None if not completed
        self.last_rl_t = -1e9
        self.ref_t = None           # time axis of the reference trajectory
        self.ref = None             # reference states (H+1, 6)
        self.policy_action = np.zeros(3)
        self.yaw = 0.0              # yaw command (rad)
        self.yaw_dot = 0.0
        self.last_yaw_t = None

    def start(self, x0, yaw0=0.0):
        """
        Task start: select arrival times with Critic + MCMC and warm-start MPPI with the RL actions; yaw0 is the current actual yaw.
        With MPPI only, arrival times are set by hand to end of time window − dwell − ABL_MPPI_MARGIN (as ra_example/MPPI hard-codes the times in the funnel),
        and the control sequence starts at 0
        """
        self.yaw = float(yaw0)
        if self.mode == "mppi":
            sc = self.scene
            self.t_vars = (sc.windows[:, 1] - sc.goal_dwell - Cfg.ABL_MPPI_MARGIN).astype(float) / Cfg.DT_RL
            return self.t_vars * Cfg.DT_RL
        aug = self._aug(x0, 0.0)
        t0 = time.perf_counter()
        self.t_vars = self.policy.sample_time_vars(aug, self.rng)
        self.mcmc_ms = (time.perf_counter() - t0) * 1000          # high level: Critic + MCMC select arrival times (once at task start)
        self._update_reference(x0, 0.0, warm_start=True)
        if self.mode == "rl":
            self.mppi.yaw_rate(x0, self.yaw, self._rl_accels())    # compile the yaw rule in advance so that the first control cycle does not stall
        return self.t_vars * Cfg.DT_RL

    def _aug(self, x, t):
        """
        Current augmented state [p, v, tau, p_prev, p, r, chi] (called once per RL step); the task index is derived from the goal logic:
        goal k not yet entered -> reach task (r = 0); entered and dwelling (only goals with dwell) -> dwell task (r = 1).
        When the task index is larger than at the previous RL step (a task was just completed), set p_prev = previous p and r = 2 as in training
        """
        sc = self.scene
        if self.k >= sc.n_goals:
            prog, r = sc.n_tasks, 0.0
        elif self.dwell_start is not None and sc.goal_dwell_steps[self.k] > 0:
            prog, r = int(sc.goal_task0[self.k]) + 1, 1.0
        else:
            prog, r = int(sc.goal_task0[self.k]), 0.0
        prog_prev = self.prog_last
        if prog > prog_prev:
            r = 2.0
        # deployment relaxes this to a window check: leaving the goal during the dwell falls back to the reach task (in training it would stay in the dwell task with r = 0); r stays 0 then
        self.prog_last = prog
        tau = np.floor(t / Cfg.DT_RL)
        return np.concatenate([x[:6], [tau, prog_prev, prog, r, 1.0]])

    def _update_reference(self, x, t, warm_start=False):
        aug = self._aug(x, t)
        states, actions = self.policy.reference(aug, self.t_vars)
        self.policy_action = actions[0] / Cfg.A_MAX       # current output of the policy network (normalized)
        self.ref_t = t + Cfg.DT_RL * np.arange(len(states) + 1)
        self.ref = np.concatenate([x[None, :6], states])
        self.ref_actions = actions
        self.last_rl_t = t
        if warm_start:
            self.mppi.warm_start(actions)

    def _fine_ref(self, t):
        ts = t + Cfg.DT_MPPI * np.arange(1, Cfg.N_MPPI + 1)
        return np.stack([np.interp(ts, self.ref_t, self.ref[:, j]) for j in range(6)], axis=1)

    def _rl_accels(self):
        """Expand the RL rollout action sequence to DT_MPPI steps (N_MPPI, 3) (ZOH, padded with the last action), for the yaw look-ahead rule"""
        U = np.repeat(self.ref_actions, int(round(Cfg.DT_RL / Cfg.DT_MPPI)), axis=0)
        if len(U) < Cfg.N_MPPI:
            U = np.concatenate([U, np.repeat(U[-1:], Cfg.N_MPPI - len(U), axis=0)])
        return U[:Cfg.N_MPPI]

    def _update_yaw(self, omega, t):
        """Yaw command = integral of the optimal MPPI yaw rate (over the actual call interval, wrapped to (-π, π])"""
        dt = Cfg.DT_MPPI if self.last_yaw_t is None else float(np.clip(t - self.last_yaw_t, 1e-3, 5 * Cfg.DT_MPPI))
        self.last_yaw_t = t
        self.yaw = (self.yaw + omega * dt + np.pi) % (2 * np.pi) - np.pi
        self.yaw_dot = omega

    def update_goal_logic(self, x, t):
        """
        In RL-only mode tasks advance with the training check (goals enlarged by GOAL_GROW_TRAIN): precise entry into the true region is normally the job of the MPPI funnel,
        and with the true sizes the RL often stops outside G1 and the task cannot advance. Success is not judged here (common/evaluation.py uses the true sizes)
        """
        G = self.scene.n_goals
        if self.k >= G:
            return
        t_k = self.t_vars[self.k] * Cfg.DT_RL
        grow = Cfg.GOAL_GROW_TRAIN if self.mode == "rl" else 0.0
        if goal_sdf(x[:3], self.k, t, self.scene, np) <= grow and t >= t_k:
            if self.dwell_start is None:
                self.dwell_start = t
            if t - self.dwell_start >= self.scene.goal_dwell[self.k] - 1e-6:      # dwell=0: done on entry
                self.done_times[self.k] = t
                self.k += 1
                self.dwell_start = None
        else:
            self.dwell_start = None

    def _goal_ref(self, k, ts):
        """Center and velocity (len(ts), 6) of goal k at times ts: reference during the dwell (hover at the center for a static goal, follow a moving goal)"""
        return np.concatenate([goal_center(k, ts, self.scene), goal_vel(k, ts, self.scene)], axis=1)

    def step(self, x, t):
        """
        x: [p, v] (actual state), t: task time (s). Returns the command and debug information;
        rl_ms: time of the high-level RL reference rollout in this cycle (only in RL steps, every DT_RL; None otherwise),
        mppi_ms: time of MPPI in this cycle (None in RL-only mode)
        """
        G = self.scene.n_goals
        self.update_goal_logic(x, t)
        rl_ms = None
        if self.k >= G:
            # task completed: no more RL calls (this state was hardly seen in training); MPPI holds the last goal (the landing zone center if there is one)
            self.policy_action = np.zeros(3)
            self.ref_t = t + Cfg.DT_RL * np.arange(Cfg.RL_HORIZON + 1)
            self.ref = self._goal_ref(G - 1, self.ref_t)
        elif self.mode != "mppi" and t - self.last_rl_t >= Cfg.DT_RL - 1e-6:
            t0 = time.perf_counter()
            self._update_reference(x, t)
            rl_ms = (time.perf_counter() - t0) * 1000
        if self.mode == "rl":
            return self._step_rl(x, t, rl_ms)

        # dwell phase (and after completion): the reference becomes the goal's own trajectory; with MPPI only, no reference tracking otherwise (weight 0)
        holding = self.k >= G or goal_sdf(x[:3], self.k, t, self.scene, np) <= 0.0
        if holding:
            ref = self._goal_ref(min(self.k, G - 1), t + Cfg.DT_MPPI * np.arange(1, Cfg.N_MPPI + 1))
        elif self.mode == "mppi":
            ref = np.zeros((Cfg.N_MPPI, 6))
        else:
            ref = self._fine_ref(t)
        t0 = time.perf_counter()
        a0, traj, samples, omega0, psi_traj = self.mppi.step(x, self.yaw, t, ref, self.k, self.t_vars * Cfg.DT_RL,
                                                             track=0.0 if self.mode == "mppi" and not holding else 1.0)
        mppi_ms = (time.perf_counter() - t0) * 1000
        if self.mode == "mppi" and self.k < G:
            # no RL reference: the "reference" shown and logged is replaced by the MPPI prediction
            self.ref_t = t + Cfg.DT_MPPI * np.arange(Cfg.N_MPPI + 1)
            self.ref = np.concatenate([x[None, :6], traj])
        self._update_yaw(omega0, t)
        return {
            "acc": a0, "pos_cmd": traj[0, :3], "vel_cmd": traj[0, 3:6], "mppi_traj": traj,
            "yaw": self.yaw, "yaw_dot": self.yaw_dot, "mppi_yaw": psi_traj,
            "mppi_samples": samples, "rl_ref": self.ref, "policy_action": self.policy_action,
            "goal": self.k, "dwell": 0.0 if self.dwell_start is None else t - self.dwell_start,
            "h": self._h(x, t), "rl_ms": rl_ms, "mppi_ms": mppi_ms,
        }

    def _step_rl(self, x, t, rl_ms):
        """
        RL only (ablation): execute the acceleration output by the policy at the latest RL step (held for DT_RL, as in training), without MPPI.
        Position/velocity command (tracked by SO3 in ROS) = integrate from the state at that RL step with the training double_integrator (speed norm clipped to V_MAX) to
        t + DT_MPPI; after completion PD hover on the last goal. Yaw uses the same look-ahead rule as MPPI, applied to the RL action sequence.
        In training, speed clipping makes "keep accelerating at V_MAX" free, so the cruising policy outputs almost always A_MAX along the velocity; the SO3 quadrotor
        has no such clipping and would keep accelerating if this were used as feed-forward. So the equivalent clipped acceleration (clip(v + a·dt) − v) / dt is sent:
        identical to the original action on the ideal double integrator; Python results are unchanged
        """
        G = self.scene.n_goals
        if self.k >= G:
            g = self._goal_ref(G - 1, np.array([t + Cfg.DT_MPPI]))[0]
            a = np.clip(Cfg.ABL_HOLD_KP * (g[:3] - x[:3]) + Cfg.ABL_HOLD_KD * (g[3:] - x[3:6]), -Cfg.A_MAX, Cfg.A_MAX)
            pos, vel, U = g[:3], g[3:], np.repeat(a[None], Cfg.N_MPPI, axis=0)
        else:
            a_rl = self.ref_actions[0]                    # m/s^2, applied over [last_rl_t, last_rl_t + DT_RL)
            tau = t + Cfg.DT_MPPI - self.last_rl_t
            p0, v0 = self.ref[0, :3], self.ref[0, 3:6]
            vel = v0 + a_rl * tau
            vel = vel * min(1.0, Cfg.V_MAX / max(np.linalg.norm(vel), 1e-6))
            pos = p0 + 0.5 * (v0 + vel) * tau
            v_next = x[3:6] + a_rl * Cfg.DT_MPPI
            v_next = v_next * min(1.0, Cfg.V_MAX / max(np.linalg.norm(v_next), 1e-6))
            a = np.clip((v_next - x[3:6]) / Cfg.DT_MPPI, -Cfg.A_MAX, Cfg.A_MAX)
            U = self._rl_accels()
        self._update_yaw(self.mppi.yaw_rate(x, self.yaw, U), t)
        ref_fine = self._fine_ref(t)
        return {
            "acc": np.asarray(a, float), "pos_cmd": pos, "vel_cmd": vel, "mppi_traj": ref_fine,
            "yaw": self.yaw, "yaw_dot": self.yaw_dot, "mppi_yaw": np.full(Cfg.N_MPPI, self.yaw),
            "mppi_samples": np.zeros((0, Cfg.N_MPPI, 3)), "rl_ref": self.ref, "policy_action": self.policy_action,
            "goal": self.k, "dwell": 0.0 if self.dwell_start is None else t - self.dwell_start,
            "h": self._h(x, t), "rl_ms": rl_ms, "mppi_ms": None,
        }

    def _h(self, x, t):
        G = self.scene.n_goals
        if self.k < G:
            return float(self.mppi.barrier(x[:3], t, self.k, self.t_vars * Cfg.DT_RL))
        return float(self.mppi.barriers(x[:3], t, G, self.t_vars * Cfg.DT_RL)[0])
