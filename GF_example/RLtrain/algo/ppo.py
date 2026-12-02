"""
PPO (same structure as STL-BiNPI maze_example: GAE + clipped objective + entropy regularization; here with shuffled mini-batches and several epochs)
Actions u are sampled from a Gaussian and clipped to [-1,1] when executed; log-probabilities are computed for u.
"""
from functools import partial

import jax
import jax.numpy as jnp

from common.config import Cfg


@jax.jit
def calculate_gae(rewards, values, next_values, dones):
    """rewards/values/...: (B, T)"""
    deltas = rewards + Cfg.GAMMA * next_values * (1.0 - dones) - values

    def scan_fn(adv_next, inp):
        delta, done = inp
        adv = delta + Cfg.GAMMA * Cfg.GAE_LAMBDA * (1.0 - done) * adv_next
        return adv, adv

    _, adv_T = jax.lax.scan(scan_fn, jnp.zeros(deltas.shape[0]), (deltas.T, dones.T), reverse=True)
    adv = adv_T.T
    return adv, adv + values


def compute_log_prob(mean, log_std, u):
    log_std = jnp.clip(log_std, -5.0, 1.0)
    var = jnp.exp(2 * log_std)
    return jnp.sum(-0.5 * ((u - mean) ** 2 / var + 2 * log_std + jnp.log(2 * jnp.pi)), axis=-1)


def actor_loss_fn(actor_params, actor_apply, mb):
    mean, log_std = actor_apply(actor_params, mb["obs"])
    lp = compute_log_prob(mean, log_std, mb["u"])
    ratio = jnp.exp(lp - mb["logp"])
    adv = mb["adv"]
    loss_clip = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - Cfg.CLIP_EPS, 1 + Cfg.CLIP_EPS) * adv))
    entropy = jnp.sum(jnp.clip(log_std, -5.0, 1.0) + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
    return loss_clip - Cfg.ENT_COEF * entropy, entropy


def critic_loss_fn(critic_params, critic_apply, mb):
    v = critic_apply(critic_params, mb["obs"])
    return jnp.mean((v - mb["target"]) ** 2)


@partial(jax.jit, static_argnames=["actor_apply", "critic_apply"])
def update(actor_state, critic_state, batch, key, actor_apply, critic_apply):
    n = batch["obs"].shape[0]
    mb_size = n // Cfg.N_MINIBATCH
    batch = dict(batch)
    batch["adv"] = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)

    def mb_step(carry, idx):
        a_state, c_state = carry
        mb = jax.tree_util.tree_map(lambda x: x[idx], batch)
        (a_loss, ent), a_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(a_state.params, actor_apply, mb)
        c_loss, c_grads = jax.value_and_grad(critic_loss_fn)(c_state.params, critic_apply, mb)
        a_state = a_state.apply_gradients(grads=a_grads)
        c_state = c_state.apply_gradients(grads=c_grads)
        return (a_state, c_state), (a_loss, c_loss, ent)

    def epoch(carry, k):
        perm = jax.random.permutation(k, n)[: mb_size * Cfg.N_MINIBATCH].reshape(Cfg.N_MINIBATCH, mb_size)
        return jax.lax.scan(mb_step, carry, perm)

    keys = jax.random.split(key, Cfg.PPO_EPOCHS)
    (actor_state, critic_state), (a_l, c_l, ent) = jax.lax.scan(epoch, (actor_state, critic_state), keys)
    return actor_state, critic_state, {"loss_actor": a_l.mean(), "loss_critic": c_l.mean(), "entropy": ent.mean()}
