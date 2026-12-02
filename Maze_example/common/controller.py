"""
Bi-level controller (shared by the Python simulation and the ROS node)
  High-level RL (5 Hz): the policy outputs the 3D acceleration mean, rolled out for 3 s to give the reference trajectory
  Low-level MPPI (50 Hz): tracks the reference + time-varying CBF, outputs the acceleration command and the nominal trajectory
Goal logic as in training: after t >= t_k, enter goal k (true region) and stay dwell seconds continuously (dwell=0: done on entry) before switching to the next goal
goals marked until must not be entered before they are due (until constraint, guaranteed by h_safe in MPPI)
Moving obstacles: the controller only needs their phases dyn_s0 at t=0 (inferred from observations, see observe_dyn);
            their positions at any later time follow analytically from the back-and-forth uniform motion, used by MPPI for prediction and avoidance (the RL network does not see moving obstacles)
Yaw (heading) as in EGO-Planner: points at the reference point 1 s ahead, rate limited to pi rad/s and low-pass filtered
ablation mode (see "ablation" in Cfg): full = bi-level; rl = high level only; mppi = low level only
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import Cfg  # noqa: E402
from common.policy_np import PolicyNP  # noqa: E402
from common.scene import Scene, dyn_phase_from_obs, goal_sdf  # noqa: E402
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
        self.dyn_s0 = np.zeros(self.scene.n_dyn)   # phases of the moving obstacles at t=0

    def observe_dyn(self, pos, vel, t):
        """Update the phases from observed horizontal positions / velocities of the moving obstacles (n_dyn, 2) at task time t"""
        if self.scene.n_dyn:
            self.dyn_s0 = dyn_phase_from_obs(np.asarray(pos, float), np.asarray(vel, float), t, self.scene)

    def start(self, x0, yaw0=0.0, dyn_s0=None):
        """
        Task start: select arrival times with Critic + MCMC and warm-start MPPI with RL actions;
        yaw0 is the current actual yaw; dyn_s0 are the phases of the moving obstacles (None: keep the result of observe_dyn).
        With MPPI only, arrival times are set by hand to end of time window − dwell − ABL_MPPI_MARGIN (as ra_example/MPPI hard-codes the times in the funnel),
        and the control sequence starts at 0
        """
        self.yaw = float(yaw0)
        if dyn_s0 is not None:
            self.dyn_s0 = np.asarray(dyn_s0, float)
        if self.mode == "mppi":
            sc = self.scene
            self.t_vars = (sc.windows[:, 1] - sc.dwell - Cfg.ABL_MPPI_MARGIN).astype(float) / Cfg.DT_RL
            return self.t_vars * Cfg.DT_RL
        aug = self._aug(x0, 0.0)
        t0 = time.perf_counter()
        self.t_vars = self.policy.sample_time_vars(aug, self.rng)
        self.mcmc_ms = (time.perf_counter() - t0) * 1000          # high level: Critic + MCMC select arrival times (once at task start)
        self._update_reference(x0, 0.0, warm_start=True)
        return self.t_vars * Cfg.DT_RL

    def _aug(self, x, t):
        """
        Current augmented state [p, v, tau, p_prev, p, r, chi] (called once per RL step), as in the example:
        p = index of the current goal; if larger than at the previous RL step (a goal was just completed) p_prev = previous p and r = 2, else r = 0.
        The phases of the moving obstacles are not part of the augmented state
        """
        prog = min(self.k, self.scene.n_goals)
        prog_prev = self.prog_last
        r = 2.0 if prog > prog_prev else 0.0
        self.prog_last = prog
        tau = np.floor(t / Cfg.DT_RL)
        return np.concatenate([x[:6], [tau, prog_prev, prog, r, 1.0]])

    def _update_reference(self, x, t, warm_start=False):
        aug = self._aug(x, t)
        states, actions = self.policy.reference(aug, self.t_vars, self.dyn_s0)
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

    def _update_yaw(self, x, t):
        """
        Target heading as EGO traj_server::calculate_yaw: towards the reference point YAW_LOOKAHEAD seconds ahead; heading held if that point is too close (<= YAW_MIN_DIST).
        Tracking as nominal_yaw_rate of RandA: proportional omega = error / YAW_TRACK_TAU, limited to YAW_RATE_MAX; times a low-speed gain:
        0 when the maximum horizontal reference speed in [t, t + YAW_LOOKAHEAD] is <= YAW_HOLD_SPEED (heading held while hovering), rising linearly to 1 at V_FREE,
        so the drone turns while still hovering just before it starts. The old rule "full rate if the error exceeds one step of rotation" could flip the command back and forth while hovering
        (which caused translational disturbances of several m/s^2 in an earlier simulation). All angle arithmetic uses differences on (-pi, pi]
        """
        dt = Cfg.DT_MPPI if self.last_yaw_t is None else max(t - self.last_yaw_t, 1e-3)
        self.last_yaw_t = t
        t_la = min(t + Cfg.YAW_LOOKAHEAD, self.ref_t[-1])
        p_la = np.array([np.interp(t_la, self.ref_t, self.ref[:, j]) for j in range(2)])
        d = p_la - x[:2]
        ts = np.linspace(t, t_la, 11)
        ahead = np.hypot(np.interp(ts, self.ref_t, self.ref[:, 3]), np.interp(ts, self.ref_t, self.ref[:, 4])).max()
        gain = np.clip((ahead - Cfg.YAW_HOLD_SPEED) / (Cfg.V_FREE - Cfg.YAW_HOLD_SPEED), 0.0, 1.0)
        if np.linalg.norm(d) <= Cfg.YAW_MIN_DIST:
            gain = 0.0
        diff = (np.arctan2(d[1], d[0]) - self.yaw + np.pi) % (2 * np.pi) - np.pi
        self.yaw_dot = float(np.clip(gain * diff / Cfg.YAW_TRACK_TAU, -Cfg.YAW_RATE_MAX, Cfg.YAW_RATE_MAX))
        self.yaw = (self.yaw + self.yaw_dot * dt + np.pi) % (2 * np.pi) - np.pi

    def update_goal_logic(self, x, t):
        """
        In RL-only mode tasks advance with the training check (goals enlarged by GOAL_GROW_TRAIN): precise entry into the true region is normally the job of the MPPI funnel,
        with true sizes the RL often stops outside the goal and the task does not advance. Success is not evaluated here (common/evaluation.py uses true sizes)
        """
        G = self.scene.n_goals
        if self.k >= G:
            return
        t_k = self.t_vars[self.k] * Cfg.DT_RL
        grow = Cfg.GOAL_GROW_TRAIN if self.mode == "rl" else 0.0
        if goal_sdf(x[:3], self.k, self.scene, np) <= grow and t >= t_k:
            if self.dwell_start is None:
                self.dwell_start = t
            if t - self.dwell_start >= self.scene.dwell - 1e-6:      # dwell=0: done on entry
                self.done_times[self.k] = t
                self.k += 1
                self.dwell_start = None
        else:
            self.dwell_start = None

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
            # task done: no more RL calls (state rarely seen in training); MPPI hovers at the last goal (center of the landing zone if there is one)
            self.policy_action = np.zeros(3)
            self.ref_t = np.array([t, t + 1e3])
            self.ref = np.repeat(np.concatenate([self.scene.goals[-1], np.zeros(3)])[None], 2, 0)
        elif self.mode != "mppi" and t - self.last_rl_t >= Cfg.DT_RL - 1e-6:
            t0 = time.perf_counter()
            self._update_reference(x, t)
            rl_ms = (time.perf_counter() - t0) * 1000
        if self.mode == "rl":
            return self._step_rl(x, t, rl_ms)

        # dwell phase (and after the task): hover on the goal; with MPPI only, the reference is not tracked otherwise (weight 0)
        hold = None
        if self.k >= G:
            hold = self.scene.goals[-1]
        elif goal_sdf(x[:3], self.k, self.scene, np) <= 0.0:
            hold = self.scene.goals[self.k]
        ref = np.zeros((Cfg.N_MPPI, 6)) if self.mode == "mppi" else self._fine_ref(t)
        t0 = time.perf_counter()
        a0, traj, samples = self.mppi.step(x, t, ref, self.k, self.t_vars * Cfg.DT_RL, hold_goal=hold,
                                           dyn_s0=self.dyn_s0, track=0.0 if self.mode == "mppi" else 1.0)
        mppi_ms = (time.perf_counter() - t0) * 1000
        if self.mode == "mppi" and self.k < G:
            # no RL reference: the "reference" for yaw, display and logging is the MPPI prediction
            self.ref_t = t + Cfg.DT_MPPI * np.arange(Cfg.N_MPPI + 1)
            self.ref = np.concatenate([x[None, :6], traj])
        self._update_yaw(x, t)
        return {
            "acc": a0, "pos_cmd": traj[0, :3], "vel_cmd": traj[0, 3:6], "mppi_traj": traj,
            "yaw": self.yaw, "yaw_dot": self.yaw_dot,
            "mppi_samples": samples, "rl_ref": self.ref, "policy_action": self.policy_action,
            "goal": self.k, "dwell": 0.0 if self.dwell_start is None else t - self.dwell_start,
            "h": self._h(x, t), "rl_ms": rl_ms, "mppi_ms": mppi_ms,
        }

    def _step_rl(self, x, t, rl_ms):
        """
        RL only (ablation): execute the acceleration output by the policy at the latest RL step (held for DT_RL, as in training), without MPPI.
        Position/velocity command (tracked by SO3 in ROS) = integrate from the state at that RL step with the training double_integrator (speed norm clipped to V_MAX) to
        t + DT_MPPI; after completion PD hover on the last goal.
        In training, speed clipping makes "keep accelerating at V_MAX" free, so the cruising policy outputs almost always A_MAX along the velocity; the SO3 quadrotor
        Without this clipping, using it as a feedforward keeps accelerating (measured up to 1.66 m/s). So the clipped equivalent acceleration is sent:
        (clip(v + a*dt) - v) / dt: identical to the original action on an ideal double integrator; Python results are unchanged
        """
        if self.k >= self.scene.n_goals:
            g = self.scene.goals[-1]
            a = np.clip(Cfg.ABL_HOLD_KP * (g - x[:3]) - Cfg.ABL_HOLD_KD * x[3:6], -Cfg.A_MAX, Cfg.A_MAX)
            pos, vel = np.asarray(g, float), np.zeros(3)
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
        self._update_yaw(x, t)
        return {
            "acc": np.asarray(a, float), "pos_cmd": pos, "vel_cmd": vel, "mppi_traj": self._fine_ref(t),
            "yaw": self.yaw, "yaw_dot": self.yaw_dot,
            "mppi_samples": np.zeros((0, Cfg.N_MPPI, 3)), "rl_ref": self.ref, "policy_action": self.policy_action,
            "goal": self.k, "dwell": 0.0 if self.dwell_start is None else t - self.dwell_start,
            "h": self._h(x, t), "rl_ms": rl_ms, "mppi_ms": None,
        }

    def _h(self, x, t):
        G = self.scene.n_goals
        if self.k < G:
            return float(self.mppi.barrier(x[:3], t, self.k, self.t_vars * Cfg.DT_RL, self.dyn_s0))
        return float(self.mppi.barriers(x[:3], t, G, self.t_vars * Cfg.DT_RL, self.dyn_s0)[0])
