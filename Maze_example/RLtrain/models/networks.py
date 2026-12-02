"""
Actor / Critic networks, same structure as STL-BiNPI maze_example: 3 fully connected layers of 512 + ReLU, orthogonal initialization
Input: normalized augmented state + time variables (see normalize_obs in common/scene.py)
Actor output: mean of the 3D acceleration action in [-1,1]^3 (tanh) and log_std
Critic output: state value V(s, t_vars)
"""
import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from common.config import Cfg

kernel_init = nn.initializers.orthogonal(np.sqrt(2))
action_init = nn.initializers.orthogonal(0.01)


class Actor(nn.Module):
    action_dim: int = Cfg.ACT_DIM

    @nn.compact
    def __call__(self, obs):
        x = obs
        for h in Cfg.HIDDEN:
            x = nn.relu(nn.Dense(h, kernel_init=kernel_init)(x))
        mean = nn.tanh(nn.Dense(self.action_dim, kernel_init=action_init)(x))
        log_std = self.param("log_std", nn.initializers.constant(Cfg.INIT_LOG_STD), (self.action_dim,))
        return mean, jnp.maximum(log_std, Cfg.LOG_STD_MIN)        # lower bound on the noise, prevents policy collapse from a too small std


class Critic(nn.Module):
    @nn.compact
    def __call__(self, obs):
        x = obs
        for h in Cfg.HIDDEN:
            x = nn.relu(nn.Dense(h, kernel_init=kernel_init)(x))
        return jnp.squeeze(nn.Dense(1, kernel_init=kernel_init)(x), -1)
