"""
Bi-level controller (shared by the Python simulation and the ROS node)
  High-level RL (5 Hz): the policy outputs the 3D acceleration mean, rolled out for 3 s to give the reference trajectory
  Low-level MPPI (50 Hz): tracks the reference + time-varying CBF, outputs the acceleration command and the nominal trajectory
Goal logic as in training: after t >= t_k, enter goal k (true region) and stay dwell seconds continuously (dwell=0: done on entry) before switching to the next goal
goals marked until must not be entered before they are due (until constraint, guaranteed by h_safe in MPPI)
No yaw control: only translational commands (position / velocity / acceleration); the nose keeps its takeoff heading (see "heading" in Cfg)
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

class BilevelController:
    def __init__(self, scene=None, model_dir=None, seed=0):
        self.scene = scene or Scene()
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

    def start(self, x0):
        """Task start: select arrival times with Critic + MCMC and warm-start MPPI with the RL actions"""
        aug = self._aug(x0, 0.0)
        t0 = time.perf_counter()
        self.t_vars = self.policy.sample_time_vars(aug, self.rng)
        self.mcmc_ms = (time.perf_counter() - t0) * 1000          # high level: Critic + MCMC select arrival times (once at task start)
        self._update_reference(x0, 0.0, warm_start=True)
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
        self.last_rl_t = t
        if warm_start:
            self.mppi.warm_start(actions)

    def _fine_ref(self, t):
        ts = t + Cfg.DT_MPPI * np.arange(1, Cfg.N_MPPI + 1)
        return np.stack([np.interp(ts, self.ref_t, self.ref[:, j]) for j in range(6)], axis=1)

    def update_goal_logic(self, x, t):
        """Check with true sizes: completed after entering goal k at t >= t_k and staying dwell seconds continuously"""
        G = self.scene.n_goals
        if self.k >= G:
            return
        t_k = self.t_vars[self.k] * Cfg.DT_RL
        if goal_sdf(x[:3], self.k, t, self.scene, np) <= 0.0 and t >= t_k:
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
        mppi_ms: time of MPPI in this cycle
        """
        G = self.scene.n_goals
        old_k = self.k
        self.update_goal_logic(x, t)
        goal_changed = self.k != old_k
        rl_ms = None
        if self.k >= G:
            # task completed: no more RL calls (this state was hardly seen in training); MPPI holds the last goal (the landing zone center if there is one)
            self.policy_action = np.zeros(3)
            self.ref_t = t + Cfg.DT_RL * np.arange(Cfg.RL_HORIZON + 1)
            self.ref = self._goal_ref(G - 1, self.ref_t)
        elif goal_changed or t - self.last_rl_t >= Cfg.DT_RL - 1e-6:
            t0 = time.perf_counter()
            self._update_reference(x, t)
            rl_ms = (time.perf_counter() - t0) * 1000

        # dwell phase (and after completion): the reference becomes the goal's own trajectory
        holding = self.k >= G or goal_sdf(x[:3], self.k, t, self.scene, np) <= 0.0
        if holding:
            ref = self._goal_ref(min(self.k, G - 1), t + Cfg.DT_MPPI * np.arange(1, Cfg.N_MPPI + 1))
        else:
            ref = self._fine_ref(t)
        t0 = time.perf_counter()
        a0, traj, samples = self.mppi.step(x, t, ref, self.k, self.t_vars * Cfg.DT_RL, dwell_start=self.dwell_start)
        mppi_ms = (time.perf_counter() - t0) * 1000
        return {
            "acc": a0, "pos_cmd": traj[0, :3], "vel_cmd": traj[0, 3:6], "mppi_traj": traj,
            "mppi_samples": samples, "rl_ref": self.ref, "policy_action": self.policy_action,
            "goal_changed": goal_changed,
            "goal": self.k, "dwell": 0.0 if self.dwell_start is None else t - self.dwell_start,
            "h": self._h(x, t), "rl_ms": rl_ms, "mppi_ms": mppi_ms,
        }

    def _h(self, x, t):
        G = self.scene.n_goals
        if self.k < G:
            return float(self.mppi.barrier(x[:3], t, self.k, self.t_vars * Cfg.DT_RL))
        return float(self.mppi.barriers(x[:3], t, G, self.t_vars * Cfg.DT_RL)[0])
