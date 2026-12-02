"""
STL robustness (batched, JAX)
  φ = G_[0,T] (safe)  ∧  ⋀_{k ordinary goals} F_[a_k, b_k-dwell_k] G_[0,dwell_k] (inside goal k)
      ∧  ⋀_{R GF regions} G_[a_R, b_R-c_R] F_[0, c_R-d_R] G_[0,d_R] (inside region R)
      ∧  ⋀_{j: until} (¬inside Gj) U (inside G(j-1))
  dwell_k is set per goal; with dwell_k = 0 it reduces to F_[a_k, b_k] (inside goal k)
  goals Gj marked until: true in the yaml must not be entered before G(j-1) (i.e. all previous goals) is completed
  The visits that a GF region (every: c in the yaml) is expanded into do not get separate F sub-formulas; the whole region is one GF sub-formula (being inside the region at any time counts,
  regardless of which visit it is)
Robustness > 0 means the whole trajectory satisfies the task specification. Time windows are evaluated as fixed scene windows (as in STL-BiNPI maze_example).
Moving goals use their position at each step's time (as overtake_example precomputes the goal trajectory).
"""
import jax
import jax.numpy as jnp
import numpy as np

from common.config import Cfg
from common.scene import goal_sdf, static_sdf


def gf_robustness(hold, Ga, Gb, E):
    """
    G_[Ga, Gb] F_[0, E] (hold), all in RL steps. hold: (B, T-D), hold[:, i] is the robustness of dwelling from step i+1 (G_[0,D]).
    For t in [Ga, Gb]: max_{s in [t, t+E]} hold(s), then min over t. Time 0 (the start, not in P) and times after the episode end count as not satisfied
    """
    B, n = hold.shape
    h = jnp.concatenate([jnp.full((B, 1), -1e3), hold, jnp.full((B, E + 1), -1e3)], axis=1)   # h[:, s] corresponds to step s
    F = jnp.max(jnp.stack([h[:, Ga + j:Gb + 1 + j] for j in range(E + 1)]), axis=0)           # (B, Gb-Ga+1)
    return jnp.min(F, axis=1)


def eventually_trace(rho, E):
    """rho[:, s] -> robustness of F_[0,E] rho at each start step s; going past the end of the trajectory counts as not satisfied."""
    B, T = rho.shape
    h = jnp.concatenate([rho, jnp.full((B, E), -1e3)], axis=1)
    return jnp.max(jnp.stack([h[:, j:j + T] for j in range(E + 1)]), axis=0)


def stl_robustness(P, scene):
    """P: (B, T, 3), P[:, i] is the position after the (i+1)-th RL step (time (i+1) * DT_RL; the episode starts at tau = 0)"""
    T = P.shape[1]
    ts = (np.arange(T) + 1) * Cfg.DT_RL
    scores = [jnp.min(static_sdf(P, scene, jnp, Cfg.WALL_BONUS_TRAIN) - scene.r_safe_train, axis=1)]
    reach, holds = [], {}
    for k in range(scene.n_goals):
        D = int(scene.goal_dwell_steps[k])
        rho = Cfg.GOAL_GROW_TRAIN - goal_sdf(P, k, ts, scene, jnp)                      # (B, T), goals enlarged during training
        hold = jnp.min(jnp.stack([rho[:, j:T - D + j] for j in range(D + 1)]), axis=0)  # G_[0,D]
        holds[k] = hold
        a, b = scene.task_windows_steps[k]          # task time window (not the sampling window)
        s = np.arange(T - D) + 1                                                         # start time (steps)
        mask = (s >= a) & (s <= b)
        reach.append(jnp.where(mask, hold, -1e3))                                        # (B, T-D)
        if scene.goal_gf[k] < 0 and not scene.goal_formula_child[k]:
            scores.append(jnp.max(reach[-1], axis=1))                                    # F_[a,b-D]
    for g in scene.gf:
        if "pair_goal" in g:
            # G F (in(G1) and F_[0,t] in(G2)): G1/G2 are atomic in, no extra YAML dwell required.
            k1, k2 = g["k0"], g["pair_goal"]
            rho1 = Cfg.GOAL_GROW_TRAIN - goal_sdf(P, k1, ts, scene, jnp)
            rho2 = Cfg.GOAL_GROW_TRAIN - goal_sdf(P, k2, ts, scene, jnp)
            hold = jnp.minimum(rho1, eventually_trace(rho2, g["pair_E"]))
            scores.append(gf_robustness(hold, g["Ga"], g["Gb"], int(g["E"])))
        else:
            scores.append(gf_robustness(holds[g["k0"]], g["Ga"], g["Gb"], int(g["E"])))  # G_[a,b-c] F_[0,c-d] G_[0,d]
    for j in scene.until_idx:
        # (¬Gj) U ψ, ψ = G(j-1) completes its dwell within its time window: max_s min(ψ(s), min_{s' <= s+D} ρ_¬Gj(s')), D = dwell steps of G(j-1)
        D = int(scene.goal_dwell_steps[j - 1])
        not_j = jax.lax.cummin(goal_sdf(P, j, ts, scene, jnp), axis=1)[:, D:]
        scores.append(jnp.max(jnp.minimum(reach[j - 1], not_j), axis=1))
    return jnp.min(jnp.stack(scores), axis=0)
