"""
Batched parallel rollout (jax.lax.scan over time, vmap over batch)
"""
from functools import partial

import jax
import jax.numpy as jnp

from algo.ppo import compute_log_prob
from common.config import Cfg
from common.scene import normalize_obs
from envs.env import env_step


@partial(jax.jit, static_argnames=["actor_apply", "scene"])
def rollout(key, actor_apply, actor_params, init_aug, time_vars, dyn_s0, scene):
    """
    init_aug: (B, aug_dim), time_vars: (B, G), dyn_s0: (B, n_dyn) initial phases of the moving obstacles per episode (episode parameters, not part of the augmented state).
    Returns the transitions arranged as (B, T, ...)
    """
    B = init_aug.shape[0]
    step_v = jax.vmap(env_step, in_axes=(0, 0, 0, 0, 0, None, 0, 0, 0))
    key, k_lag, k_bias = jax.random.split(key, 3)

    # domain randomization parameters of each episode
    if Cfg.DR_ENABLE:
        tau = jax.random.uniform(k_lag, (B, 1), minval=Cfg.DR_ACC_LAG[0], maxval=Cfg.DR_ACC_LAG[1])
        alpha = 1.0 - jnp.exp(-Cfg.DT_RL / tau)
        bias = jax.random.uniform(k_bias, (B, 3), minval=-Cfg.DR_ACC_BIAS, maxval=Cfg.DR_ACC_BIAS)
        obs_sigma = jnp.array([Cfg.DR_POS_NOISE] * 3 + [Cfg.DR_VEL_NOISE] * 3)
        acc_sigma = Cfg.DR_ACC_NOISE
    else:
        alpha, bias, obs_sigma, acc_sigma = jnp.ones((B, 1)), jnp.zeros((B, 3)), jnp.zeros(6), 0.0

    def observe(aug, k):
        """Observation seen by the policy / critic: noisy position and velocity, logic state unchanged"""
        noisy = aug.at[:, Cfg.IDX_PHYS].add(jax.random.normal(k, (B, 6)) * obs_sigma)
        return normalize_obs(noisy, time_vars, scene, jnp)

    def body(carry, k):
        aug, a_act = carry
        k_obs, k_act, k_acc, k_next = jax.random.split(k, 4)
        obs = observe(aug, k_obs)
        mean, log_std = actor_apply(actor_params, obs)
        u = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape)
        action = jnp.clip(u, -1.0, 1.0)
        noise = jax.random.normal(k_acc, (B, 3)) * acc_sigma
        next_aug, a_act, reward = step_v(aug, a_act, action, time_vars, dyn_s0, scene, alpha, bias, noise)
        next_obs = observe(next_aug, k_next)
        out = {"obs": obs, "next_obs": next_obs, "u": u, "logp": compute_log_prob(mean, log_std, u),
               "reward": reward, "aug": next_aug}
        return (next_aug, a_act), out

    _, traj = jax.lax.scan(body, (init_aug, jnp.zeros((B, 3))), jax.random.split(key, scene.T_steps))
    return jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), traj)
