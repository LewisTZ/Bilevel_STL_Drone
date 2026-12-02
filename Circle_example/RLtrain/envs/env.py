"""
RL environment: one-step transition + dense reward (single sample; batched with vmap in the rollout)
Dynamics and logic update are shared with deployment (common/scene.py)
"""
import jax.numpy as jnp

from common.config import Cfg
from common.scene import double_integrator, goal_center, goal_dist, logic_update


def env_step(aug, a_act, action, time_vars, scene, alpha, bias, noise):
    """
    aug: (aug_dim,), a_act: (3,) acceleration actually applied in the previous step, action: (3,) in [-1,1] acceleration command
    Domain randomization: the actual acceleration follows the command with a first-order lag (alpha = 1 - exp(-dt/tau)), plus a constant bias and noise
    (alpha=1, bias=noise=0 is the ideal double integrator). Returns next_aug, actual acceleration of the next step, reward
    """
    phys = aug[Cfg.IDX_PHYS]
    a_act = a_act + alpha * (action * Cfg.A_MAX - a_act)
    next_phys = double_integrator(phys, a_act + bias + noise, Cfg.DT_RL, jnp, scene.lo, scene.hi)
    logic = logic_update(aug, next_phys, time_vars, scene, jnp)
    next_aug = jnp.concatenate([next_phys, logic])
    return next_aug, a_act, compute_reward(aug, next_aug, scene)


def compute_reward(aug, next_aug, scene):
    """
    The four terms of STL-BiNPI maze_example/RLtrain/envs/rewards.py plus a separate reward for dwell tasks; distances are geodesic (straight-line distance to a goal behind a wall would pull the vehicle into the wall).
    Moving goals as in overtake_example: the distance uses the goal position at the next time tau' * DT_RL (see scene.goal_dist)
    """
    P = scene.n_tasks
    prog = aug[Cfg.IDX_PROG]
    prog_n, r_n, chi_n = next_aug[Cfg.IDX_PROG], next_aug[Cfg.IDX_R], next_aug[Cfg.IDX_CHI]
    pi = jnp.minimum(prog, P - 1).astype(jnp.int32)
    ki = jnp.asarray(scene.task_goal)[pi]                       # goal of the current task (reach and dwell tasks share the same goal)
    is_dwell = jnp.asarray(scene.task_dwell)[pi].astype(jnp.float32)
    t_n = next_aug[Cfg.IDX_TAU] * Cfg.DT_RL
    done = prog_n - prog

    r_dist = -Cfg.LAMBDA_DIST * goal_dist(next_aug[Cfg.IDX_P], ki, t_n, scene, jnp)  # 1. distance to the current goal
    r_prog = Cfg.LAMBDA_PROG * done * (1.0 - is_dwell)                                # 2. a reach task completed
    r_dwell = is_dwell * (Cfg.LAMBDA_HOLD * (r_n >= 1.0) + Cfg.LAMBDA_DWELL * done)   # 3. dwell task: per step of dwelling + dwell completed
    r_succ = Cfg.LAMBDA_SUCC * ((prog_n >= P) & (chi_n > 0.5)).astype(jnp.float32)   # 4. all done and safe, every step afterwards
    r_inv = Cfg.LAMBDA_INV * (chi_n < 0.5).astype(jnp.float32)                       # 5. once violated, penalized every step afterwards
    z_ref = goal_center(ki, t_n, scene, jnp)[2] if Cfg.ALT_REF is None else Cfg.ALT_REF
    dz = jnp.abs(next_aug[Cfg.IDX_P][2] - z_ref)
    r_alt = -Cfg.LAMBDA_ALT * jnp.maximum(dz - Cfg.ALT_TOL, 0.0)                     # 6. altitude keeping (penalty on deviation beyond the tolerance)
    return r_dist + r_prog + r_dwell + r_succ + r_inv + r_alt
