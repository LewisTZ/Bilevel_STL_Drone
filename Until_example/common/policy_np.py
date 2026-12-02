"""
High-level RL at deployment (shared by the ROS node and the Python simulation)
  - loads policy.npz exported by train.py
  - reference trajectory: from the current augmented state, roll out RL_HORIZON steps with the actor mean (no noise) and the double integrator, updating the logic state;
    JAX jit + lax.scan, about 1 ms (once every 0.2 s, inside the same 20 ms cycle as MPPI)
  - arrival times: Metropolis-Hastings with the critic selects the highest-value t_vars in the feasible set (only once at task start, numpy)
"""
import json
import os

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from .config import Cfg, MODEL_DIR  # noqa: E402
from .scene import Scene, double_integrator, leg_dist, logic_update, normalize_obs  # noqa: E402


def _mlp(x, Ws, bs, xp=np):
    for W, b in zip(Ws[:-1], bs[:-1]):
        x = xp.maximum(x @ W + b, 0.0)
    return x @ Ws[-1] + bs[-1]


def _build_reference(scene):
    @jax.jit
    def ref(aug, time_vars, Ws, bs):
        def body(s, _):          # same normalize_obs / double_integrator / logic_update as the training environment
            a = jnp.tanh(_mlp(normalize_obs(s, time_vars, scene, jnp), Ws, bs, jnp)) * Cfg.A_MAX
            phys = double_integrator(s[Cfg.IDX_PHYS], a, Cfg.DT_RL, jnp, scene.lo, scene.hi)
            return jnp.concatenate([phys, logic_update(s, phys, time_vars, scene, jnp)]), (phys, a)
        _, (S, A) = jax.lax.scan(body, aug, None, length=Cfg.RL_HORIZON)
        return S, A
    return ref


class PolicyNP:
    def __init__(self, scene, model_dir=MODEL_DIR):
        """
        scene: the real scene (same as MPPI). If the model was trained with RL_GOAL_AT_CENTER (meta.json), the high level uses a separate scene
        with moving goals static at the orbit center (as in training) for the reference rollout and arrival-time selection; self.scene is that scene; the real motion is left to the low level
        """
        d = np.load(os.path.join(model_dir, "policy.npz"))
        with open(os.path.join(model_dir, "meta.json")) as f:
            meta = json.load(f)
        if meta.get("rl_goal_at_center", False) and scene.goal_moving.any():
            scene = Scene(scene.path, n_obstacles=scene.n_obstacles_arg, motion=(0.0, 0.0))
        self.scene = scene
        n = meta["n_layers"]
        self.aW = [jnp.asarray(d["actor_W%d" % i]) for i in range(n)]
        self.ab = [jnp.asarray(d["actor_b%d" % i]) for i in range(n)]
        self.cW = [d["critic_W%d" % i] for i in range(n)]
        self.cb = [d["critic_b%d" % i] for i in range(n)]
        assert list(np.atleast_1d(meta["dwell_steps"])) == scene.goal_dwell_steps.tolist() \
            and meta["T_steps"] == scene.T_steps, \
            "scene time parameters differ from training, please retrain"
        obs_dim = normalize_obs(np.zeros(scene.aug_dim), np.zeros(scene.n_goals), scene, np).shape[-1]
        assert meta["obs_dim"] == obs_dim, "network input size differs from training (number of goals changed), please retrain"
        self._ref = _build_reference(scene)
        self._ref(jnp.zeros(scene.aug_dim), jnp.zeros(scene.n_goals), self.aW, self.ab)[0].block_until_ready()  # compile in advance

    def value(self, aug, time_vars):
        return _mlp(normalize_obs(aug, time_vars, self.scene, np), self.cW, self.cb)[..., 0]

    def reference(self, aug, time_vars):
        """Roll out RL_HORIZON steps, return reference states (H, 6) and corresponding actions (H, 3, in m/s^2)"""
        S, A = self._ref(jnp.asarray(aug, jnp.float32), jnp.asarray(time_vars, jnp.float32), self.aW, self.ab)
        return np.asarray(S, float), np.asarray(A, float)

    def sample_time_vars(self, aug, rng, n_iter=Cfg.N_MCMC, n_warmup=Cfg.N_WARMUP):
        """Metropolis-Hastings from a single initial state, returns t_vars (RL steps)"""
        sc = self.scene
        win = sc.time_windows_steps
        lo, hi = win[:, 0], win[:, 1]
        # feasibility (as in training, see Scene._time_closure): the first leg must be reachable at V_PLAN; each later leg also needs time for the previous goal's dwell;
        # consecutive visits of the same GF region have an upper bound on their spacing. t_D = closure of the difference constraints (upper bounds of t_j - t_i)
        # the first leg uses the geodesic distance from the actual start (position in aug) to G1; the start is not necessarily the yaml start (random starts in training)
        first = float(leg_dist(np.asarray(aug[Cfg.IDX_P], np.float32), 0, sc)) / Cfg.V_PLAN / Cfg.DT_RL
        D = sc.t_D.astype(float)

        def feasible(t):
            return (np.all(t >= lo) and np.all(t <= hi) and t[0] >= first
                    and np.all(t[None, :] - t[:, None] <= D + 1e-3))

        # feasible initial point: take the earliest feasible time of each goal in order (tightened by the times already taken), then sample uniformly up to the latest feasible time
        L, U = sc.t_lo.astype(float).copy(), sc.t_ub.astype(float).copy()
        L[0] = max(L[0], first)
        t = np.zeros_like(lo)
        for k in range(len(lo)):
            t[k] = L[k] + rng.uniform() * max(min(hi[k], U[k]) - L[k], 0.0) * 0.3
            L = np.maximum(L, t[k] - D[:, k])
            U = np.minimum(U, t[k] + D[k, :])
        if not feasible(t):
            raise RuntimeError("time windows of the scene are too tight, no feasible arrival times: earliest feasible %s steps" % np.round(t, 1))
        v = self.value(aug, t)
        best_t, best_v = t.copy(), -np.inf
        for i in range(n_iter):
            prop = t + rng.normal(size=t.shape) * Cfg.MCMC_STEP
            if feasible(prop):
                v_new = self.value(aug, prop)
                if np.log(rng.uniform()) < (v_new - v) / Cfg.MCMC_TEMP:
                    t, v = prop, v_new
            if i >= n_warmup and v > best_v:
                best_t, best_v = t.copy(), v
        return best_t
