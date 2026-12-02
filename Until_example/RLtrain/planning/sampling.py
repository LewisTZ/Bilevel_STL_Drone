"""
Three ways to sample the arrival time variables t_vars (time each goal's dwell starts, in RL steps), as in STL-BiNPI maze_example:
  uniform sampling / critic-guided Metropolis-Hastings / elite buffer replay
Feasible set (difference constraints, see Scene._time_closure): t_k in [a_k, b_k - dwell] (sampling window), t_1 >= flight time from the start to G1,
        t_{k+1} - t_k >= gap_k (flight + dwell), consecutive visits of the same GF region t_q - t_p <= E;
        closure t_D[i, j] = upper bound of t_j - t_i, t_lo / t_ub = earliest / latest feasible arrival times. With wide sampling windows (e.g. sampling_window/time_window omitted)
        the arrival times are found by Critic + MCMC over the whole feasible set (as in ra_example)
feas = (first_min (n,), t_lo (G,), t_ub (G,), t_D (G, G))
"""
from functools import partial

import jax
import jax.numpy as jnp

from common.config import Cfg


def _sequential(pick, n, windows, feas):
    """
    Take t_k one by one in order: the feasible interval [L_k, U_k] is given by the closure and the t_i already taken (i < k) (t_k >= t_i - t_D[k, i], t_k <= t_i + t_D[i, k]);
    pick(k, L_k, U_k) returns t_k, which then tightens the intervals of the later goals. With the closure this always completes to a feasible solution
    """
    first_min, t_lo, t_ub, D = feas
    G = windows.shape[0]
    L = jnp.broadcast_to(t_lo, (n, G))
    L = L.at[:, 0].set(jnp.maximum(L[:, 0], first_min))
    U = jnp.broadcast_to(t_ub, (n, G))
    ts = []
    for k in range(G):
        t = pick(k, L[:, k], U[:, k])
        ts.append(t)
        L = jnp.maximum(L, t[:, None] - D[:, k][None, :])
        U = jnp.minimum(U, t[:, None] + D[k, :][None, :])
    return jnp.stack(ts, axis=1)


def sample_uniform_times(key, n, windows, feas=None):
    """
    windows: (G, 2) sampling interval of each goal's t_k.
    feas=None: independent uniform sampling per goal (enough when windows are narrow and do not overlap);
    feas=(first_min, t_lo, t_ub, t_D): sample t_k ~ U[L_k, U_k] in order (see _sequential), which guarantees feasibility
    """
    lo, hi = windows[:, 0], windows[:, 1]
    u = jax.random.uniform(key, (n, windows.shape[0]))
    if feas is None:
        return lo + u * (hi - lo)
    return _sequential(lambda k, a, b: jnp.minimum(a + u[:, k] * jnp.maximum(b - a, 0.0), hi[k]), n, windows, feas)


def repair_times(times, windows, feas):
    """Clamp infeasible time variables (e.g. elite-buffer entries stored for another start) one by one to the nearest feasible value"""
    hi = windows[:, 1]
    return _sequential(lambda k, a, b: jnp.clip(times[:, k], a, jnp.minimum(jnp.maximum(b, a), hi[k])),
                       times.shape[0], windows, feas)


@partial(jax.jit, static_argnames=["value_fn"])
def metropolis_hastings(key, value_fn, params, init_states, init_times, windows, first_min, t_D):
    """
    value_fn(params, states, times) -> (B,); MH sampling of V within the feasible set, returns the highest-value times after burn-in
    first_min: (B,) shortest flight time (steps) from each episode's start to G1; t_D: (G, G) closure of the arrival-time difference constraints (steps)
    Note: the critic parameters must be passed as arguments, not captured in a closure; otherwise every parameter update triggers recompilation and the compile cache keeps growing
    """
    lo, hi = windows[:, 0], windows[:, 1]
    v0 = value_fn(params, init_states, init_times)

    def step(carry, k):
        times, values = carry
        k1, k2 = jax.random.split(k)
        prop = times + jax.random.normal(k1, times.shape) * Cfg.MCMC_STEP
        valid = jnp.all(prop >= lo, -1) & jnp.all(prop <= hi, -1) & (prop[:, 0] >= first_min) \
            & jnp.all(prop[:, None, :] - prop[:, :, None] <= t_D + 1e-3, axis=(-2, -1))
        v_new = value_fn(params, init_states, prop)
        log_alpha = jnp.where(valid, (v_new - values) / Cfg.MCMC_TEMP, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k2, values.shape)) < log_alpha
        times = jnp.where(accept[:, None], prop, times)
        values = jnp.where(accept, v_new, values)
        return (times, values), (times, values)

    _, (hist_t, hist_v) = jax.lax.scan(step, (init_times, v0), jax.random.split(key, Cfg.N_MCMC))
    hist_t, hist_v = hist_t[Cfg.N_WARMUP:], hist_v[Cfg.N_WARMUP:]
    best = jnp.argmax(hist_v, axis=0)
    return hist_t[best, jnp.arange(init_times.shape[0])]


class EliteBuffer:
    """Keep the batch of time variables with the highest STL robustness"""

    def __init__(self, n_vars, capacity=Cfg.BATCH_SIZE):
        self.times = jnp.zeros((capacity, n_vars))
        self.scores = jnp.full((capacity,), -1e9)
        self.capacity = capacity

    def update(self, new_times, new_scores):
        t = jnp.concatenate([self.times, new_times])
        s = jnp.concatenate([self.scores, new_scores])
        idx = jnp.argsort(s)[-self.capacity:]
        self.times, self.scores = t[idx], s[idx]

    def sample(self, key, n):
        valid = self.scores > -1e8
        # with no valid sample in the buffer yet, fall back to uniform sampling (handled by the caller)
        idx = jax.random.choice(key, self.capacity, (n,), p=valid / jnp.maximum(valid.sum(), 1))
        return self.times[idx], valid.any()
