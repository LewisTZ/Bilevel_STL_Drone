"""
RL environment: one-step transition + dense reward (single sample; batched with vmap in the rollout)
Dynamics and logic update are shared with deployment (common/scene.py)
"""
import jax.numpy as jnp

from common.config import Cfg
from common.scene import double_integrator, geodesic_dist, logic_update


def env_step(aug, a_act, action, time_vars, dyn_s0, scene, alpha, bias, noise):
    """
    aug: (aug_dim,), a_act: (3,) acceleration actually applied in the previous step, action: (3,) in [-1,1] acceleration command
    dyn_s0: initial phases of the moving obstacles in this episode (episode parameter, not part of the augmented state)
    Domain randomization: the actual acceleration follows the command with a first-order lag (alpha = 1 - exp(-dt/tau)), plus a constant bias and noise
    (alpha=1, bias=noise=0 is the ideal double integrator). Returns next_aug, actual acceleration of the next step, reward
    """
    phys = aug[Cfg.IDX_PHYS]
    a_act = a_act + alpha * (action * Cfg.A_MAX - a_act)
    next_phys = double_integrator(phys, a_act + bias + noise, Cfg.DT_RL, jnp, scene.lo, scene.hi)
    logic = logic_update(aug, next_phys, time_vars, dyn_s0, scene, jnp)
    next_aug = jnp.concatenate([next_phys, logic])
    return next_aug, a_act, compute_reward(aug, next_aug, scene)


def compute_reward(aug, next_aug, scene):
    """The four terms of STL-BiNPI maze_example/RLtrain/envs/rewards.py; the only difference is that distances are geodesic (the straight-line distance to a goal behind a wall leads the drone into the wall)"""
    G = scene.n_goals
    prog = aug[Cfg.IDX_PROG]
    prog_n, chi_n = next_aug[Cfg.IDX_PROG], next_aug[Cfg.IDX_CHI]
    ki = jnp.minimum(prog, G - 1).astype(jnp.int32)

    r_dist = -Cfg.LAMBDA_DIST * geodesic_dist(next_aug[Cfg.IDX_P], ki, scene, jnp)   # 1. distance to the current goal
    r_prog = Cfg.LAMBDA_PROG * (prog_n - prog)                                        # 2. one goal completed
    r_succ = Cfg.LAMBDA_SUCC * ((prog_n >= G) & (chi_n > 0.5)).astype(jnp.float32)   # 3. all done and safe, every step afterwards
    r_inv = Cfg.LAMBDA_INV * (chi_n < 0.5).astype(jnp.float32)                       # 4. once violated, penalty at every step afterwards
    return r_dist + r_prog + r_succ + r_inv
