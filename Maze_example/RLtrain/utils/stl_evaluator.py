"""
STL robustness (batched, JAX)
  phi = G_[0,T] (static safety AND away from moving obstacles)  AND  AND_k F_[a_k, b_k-dwell] G_[0,dwell] (inside goal k)
      ∧  ⋀_{j: until} (¬inside Gj) U (inside G(j-1))
  with dwell = 0 this reduces to AND_k F_[a_k, b_k] (inside goal k)
  goals Gj marked until: true in the yaml must not be entered before G(j-1) (i.e. all previous goals) is completed
Robustness > 0 means the whole trajectory satisfies the task specification. Time windows are evaluated as fixed scene windows (as in STL-BiNPI maze_example).
"""
import jax
import jax.numpy as jnp
import numpy as np

from common.config import Cfg
from common.scene import dyn_sdf, goal_sdf, static_sdf


def stl_robustness(P, scene, s0=None):
    """P: (B, T, 3), P[:, i] = position after RL step i+1; s0: (B, n_dyn) initial phases of the moving obstacles per episode"""
    T = P.shape[1]
    D = scene.dwell_steps
    scores = [jnp.min(static_sdf(P, scene, jnp, Cfg.WALL_BONUS_TRAIN) - scene.r_safe_train, axis=1)]
    if scene.n_dyn > 0:
        t = (jnp.arange(T) + 1.0)[None] * Cfg.DT_RL                                       # (1, T)
        scores.append(jnp.min(dyn_sdf(P, t, s0[:, None, :], scene, jnp) - scene.r_safe_train, axis=1))
    reach = []
    for k in range(scene.n_goals):
        rho = Cfg.GOAL_GROW_TRAIN - goal_sdf(P, k, scene, jnp)                          # (B, T), goals enlarged during training
        hold = jnp.min(jnp.stack([rho[:, j:T - D + j] for j in range(D + 1)]), axis=0)  # G_[0,D]
        a, b = scene.task_windows_steps[k]          # task time window (not the sampling window)
        s = np.arange(T - D) + 1                                                         # start time (steps)
        mask = (s >= a) & (s <= b)
        reach.append(jnp.where(mask, hold, -1e3))                                        # (B, T-D)
        scores.append(jnp.max(reach[-1], axis=1))                                        # F_[a,b-D]
    for j in scene.until_idx:
        # (not Gj) U psi, psi = G(j-1) completes its dwell within its time window: max_s min(psi(s), min_{s' <= s+D} rho_notGj(s'))
        not_j = jax.lax.cummin(goal_sdf(P, j, scene, jnp), axis=1)[:, D:]
        scores.append(jnp.max(jnp.minimum(reach[j - 1], not_j), axis=1))
    return jnp.min(jnp.stack(scores), axis=0)
