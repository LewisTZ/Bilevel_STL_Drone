"""
STL robustness (batched, JAX)
  φ = G_[0,T] (safe)  ∧  ⋀_k F_[a_k, b_k-dwell_k] G_[0,dwell_k] (inside goal k)
      ∧  ⋀_{j: until} (¬inside Gj) U (inside G(j-1))
  dwell_k is set per goal; with dwell_k = 0 it reduces to F_[a_k, b_k] (inside goal k)
  goals Gj marked until: true in the yaml must not be entered before G(j-1) (i.e. all previous goals) is completed
Robustness > 0 means the whole trajectory satisfies the task specification. Time windows are evaluated as fixed scene windows (as in STL-BiNPI maze_example).
Moving goals use their position at each step's time (as overtake_example precomputes the goal trajectory).
"""
import jax
import jax.numpy as jnp
import numpy as np

from common.config import Cfg
from common.scene import goal_sdf, static_sdf


def stl_robustness(P, scene):
    """P: (B, T, 3), P[:, i] is the position after the (i+1)-th RL step (time (i+1) * DT_RL; the episode starts at tau = 0)"""
    T = P.shape[1]
    ts = (np.arange(T) + 1) * Cfg.DT_RL
    scores = [jnp.min(static_sdf(P, scene, jnp, Cfg.WALL_BONUS_TRAIN) - scene.r_safe_train, axis=1)]
    reach = []
    for k in range(scene.n_goals):
        D = int(scene.goal_dwell_steps[k])
        rho = Cfg.GOAL_GROW_TRAIN - goal_sdf(P, k, ts, scene, jnp)                      # (B, T), goals enlarged during training
        hold = jnp.min(jnp.stack([rho[:, j:T - D + j] for j in range(D + 1)]), axis=0)  # G_[0,D]
        a, b = scene.task_windows_steps[k]          # task time window (not the sampling window)
        s = np.arange(T - D) + 1                                                         # start time (steps)
        mask = (s >= a) & (s <= b)
        reach.append(jnp.where(mask, hold, -1e3))                                        # (B, T-D)
        scores.append(jnp.max(reach[-1], axis=1))                                        # F_[a,b-D]
    for j in scene.until_idx:
        # (¬Gj) U ψ, ψ = G(j-1) completes its dwell within its time window: max_s min(ψ(s), min_{s' <= s+D} ρ_¬Gj(s')), D = dwell steps of G(j-1)
        D = int(scene.goal_dwell_steps[j - 1])
        not_j = jax.lax.cummin(goal_sdf(P, j, ts, scene, jnp), axis=1)[:, D:]
        scores.append(jnp.max(jnp.minimum(reach[j - 1], not_j), axis=1))
    return jnp.min(jnp.stack(scores), axis=0)
