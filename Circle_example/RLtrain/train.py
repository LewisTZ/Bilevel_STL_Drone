"""
High-level RL training (PPO + time-variable sampling), structure follows STL-BiNPI maze_example/RLtrain/train.py
Task: enter the goals in order G1→G2→G3(→L), each within its time window (and stay dwell seconds when dwell > 0), without collision;
      a goal Gj marked until must not be entered before G(j-1) is completed (until)

Environment curriculum (as in STL-BiNPI maze_example): stage by stage, add curriculum obstacles (those not marked fixed in the yaml)
and change the orbit radius and angular velocity of moving goals, continuing from the previous stage's network, up to the real scene.

Usage (in Circle_example/):
    python RLtrain/train.py              # train from scratch following the curriculum
    python RLtrain/train.py --resume     # continue from the last checkpoint (resumes in the right stage)
    python RLtrain/train.py --run my_run2 --init my_run --iters 2000   # start from the network of models/my_run, train 2000 iterations in the real scene
Output (models/): ckpt.msgpack latest checkpoint, ckpt_stageK_Npillars[_R..w..].msgpack checkpoint at the end of each stage,
              policy.npz weights for deployment, meta.json, training curves and best-trajectory plot
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from algo.ppo import calculate_gae, update
from common.config import Cfg, MODEL_DIR, SCENE_FILE, run_dir
from common.scene import Scene, goal_center, goal_vel, leg_dist, normalize_obs, start_ok
from models.networks import Actor, Critic
from planning.rollout import rollout
from planning.sampling import EliteBuffer, metropolis_hastings, repair_times, sample_uniform_times
from utils.stl_evaluator import stl_robustness


def stage_motion(s):
    """
    (R, ω) override of the moving goal in stage s; when a CURRICULUM entry has two items (n, iterations) or its second item is None, the yaml is used.
    With Cfg.RL_GOAL_AT_CENTER every stage uses (0, 0): during RL training the moving goal stays at the orbit center
    """
    if Cfg.RL_GOAL_AT_CENTER:
        return (0.0, 0.0)
    c = Cfg.CURRICULUM[s]
    return c[1] if len(c) >= 3 else None


def stage_desc(s):
    """Short description of a stage (for printing, file names and training curves)"""
    m = stage_motion(s)
    return "%d pillars" % Cfg.CURRICULUM[s][0] + ("" if m is None else ", R=%.1f w=%.2f" % tuple(m))


def stage_scene(s):
    return Scene(SCENE_PATH, n_obstacles=Cfg.CURRICULUM[s][0], motion=stage_motion(s))


class Trainer:
    def __init__(self, seed=0):
        self.scene = stage_scene(0)
        sc = self.scene
        last = stage_motion(len(Cfg.CURRICULUM) - 1)
        full = Scene(SCENE_PATH)
        if Cfg.RL_GOAL_AT_CENTER:
            print("[Init] RL_GOAL_AT_CENTER: moving goals stay at the orbit center during training; at deployment the RL still uses the center, the low level uses the real motion from the yaml")
        elif last is not None and not np.allclose(full.goal_orbit[full.goal_moving, :2], np.array(last)):
            print("[Init] Warning: the moving-goal (R, ω) of the last curriculum stage = %s differs from the yaml and will not match at deployment (which uses the yaml); "
                  "use None in the last stage" % (tuple(last),))
        self.key = jax.random.PRNGKey(seed)
        self.windows = jnp.asarray(sc.time_windows_steps)
        print("[Init] %d goals, dwell %s steps, episode %d steps (%.0fs)" % (sc.n_goals, sc.goal_dwell_steps.tolist(), sc.T_steps,
                                                             sc.T_steps * Cfg.DT_RL))
        print("[Init] %d tasks: %s" % (sc.n_tasks, " -> ".join(sc.task_names)))
        if sc.until_idx:
            print("[Init] until goals:", [sc.goal_names[j] for j in sc.until_idx], "(must not be entered before they are due)")
        print("[Init] task time windows (s):", sc.windows.round(1).tolist())
        print("[Init] arrival-time sampling windows (s):", (np.asarray(self.windows) * Cfg.DT_RL).round(1).tolist())
        print("[Init] latest feasible arrival time of each goal (s):", (sc.t_ub * Cfg.DT_RL).round(1).tolist(),
              ", minimum spacing between consecutive goals (s):", (sc.gap_steps * Cfg.DT_RL).round(1).tolist(), "(flight at V_PLAN + dwell)")
        if sc.start_range is not None:
            t_far = sc.leg0_max / Cfg.V_PLAN
            t_last = sc.t_ub[0] * Cfg.DT_RL
            print("[Init] random start range %s; longest geodesic distance to G1 %.1f m (%.1f m/s needs %.1f s, latest feasible arrival at G1 %.1f s%s)" % (
                sc.start_range.tolist(), sc.leg0_max, Cfg.V_PLAN, t_far, t_last,
                "" if t_far <= t_last else ", the farthest start cannot make it!"))

        self.actor, self.critic = Actor(), Critic()

        dummy = normalize_obs(jnp.zeros((1, sc.aug_dim)), jnp.zeros((1, sc.n_goals)), sc, jnp)
        self.obs_dim = dummy.shape[-1]
        self.key, k1, k2 = jax.random.split(self.key, 3)

        def make_tx():
            return optax.chain(optax.clip_by_global_norm(Cfg.GRAD_NORM_CLIP),
                               optax.adamw(Cfg.LR, weight_decay=Cfg.WEIGHT_DECAY))

        self.actor_state = TrainState.create(apply_fn=self.actor.apply, params=self.actor.init(k1, dummy), tx=make_tx())
        self.critic_state = TrainState.create(apply_fn=self.critic.apply, params=self.critic.init(k2, dummy), tx=make_tx())
        self.elite = EliteBuffer(sc.n_goals)
        self.value_fn = self._make_value_fn()
        self.history = {k: [] for k in ["iter", "stage", "return", "success", "goals", "safe", "entropy",
                                        "loss_actor", "loss_critic"]}
        self.stage = 0
        self.start_iter = 0
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.ckpt_path = os.path.join(MODEL_DIR, "ckpt.msgpack")

    # ---------------- checkpoint and export ----------------
    def save(self, it):
        state = {"actor": self.actor_state, "critic": self.critic_state,
                 "elite_t": self.elite.times, "elite_s": self.elite.scores}
        with open(self.ckpt_path, "wb") as f:
            f.write(serialization.to_bytes(state))
        with open(os.path.join(MODEL_DIR, "history.json"), "w") as f:
            json.dump({"iter": it, "history": self.history}, f)
        self.export()

    def load(self):
        if not os.path.exists(self.ckpt_path):
            print("[Checkpoint] no checkpoint found, training from scratch")
            return
        target = {"actor": self.actor_state, "critic": self.critic_state,
                  "elite_t": self.elite.times, "elite_s": self.elite.scores}
        with open(self.ckpt_path, "rb") as f:
            st = serialization.from_bytes(target, f.read())
        self.actor_state, self.critic_state = st["actor"], st["critic"]
        self.elite.times, self.elite.scores = st["elite_t"], st["elite_s"]
        hist_file = os.path.join(MODEL_DIR, "history.json")
        if os.path.exists(hist_file):
            with open(hist_file) as f:
                h = json.load(f)
            self.history, self.start_iter = h["history"], h["iter"] + 1
        print("[Checkpoint] loaded, continuing from iteration %d" % self.start_iter)

    def load_params(self, src_dir):
        """--init: take only the network parameters and optimizer state from src_dir/ckpt.msgpack; training history and elite buffer start from zero"""
        target = {"actor": self.actor_state, "critic": self.critic_state,
                  "elite_t": self.elite.times, "elite_s": self.elite.scores}
        with open(os.path.join(src_dir, "ckpt.msgpack"), "rb") as f:
            st = serialization.from_bytes(target, f.read())
        self.actor_state, self.critic_state = st["actor"], st["critic"]
        print("[Init] network parameters taken from %s" % os.path.abspath(os.path.join(src_dir, "ckpt.msgpack")))

    def export(self, policy_file="policy.npz"):
        """Export numpy weights for the Python simulation and the ROS node (no JAX dependency)"""
        out = {}
        for name, params in [("actor", self.actor_state.params), ("critic", self.critic_state.params)]:
            p = params["params"]
            for i in range(len(Cfg.HIDDEN) + 1):
                out["%s_W%d" % (name, i)] = np.asarray(p["Dense_%d" % i]["kernel"])
                out["%s_b%d" % (name, i)] = np.asarray(p["Dense_%d" % i]["bias"])
            if name == "actor":
                out["actor_log_std"] = np.asarray(p["log_std"])
        np.savez(os.path.join(MODEL_DIR, policy_file), **out)
        with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
            json.dump({"obs_dim": self.obs_dim, "n_layers": len(Cfg.HIDDEN) + 1,
                       "dt_rl": Cfg.DT_RL, "a_max": Cfg.A_MAX, "v_max": Cfg.V_MAX,
                       "dwell_steps": self.scene.goal_dwell_steps.tolist(), "T_steps": self.scene.T_steps,
                       "rl_goal_at_center": bool(Cfg.RL_GOAL_AT_CENTER)}, f, indent=2)

    # ---------------- curriculum stages ----------------
    @staticmethod
    def stage_of(it):
        """Stage that global iteration it belongs to"""
        end = 0
        for s, c in enumerate(Cfg.CURRICULUM):
            n_it = c[-1]
            end += n_it
            if it < end:
                return s
        return len(Cfg.CURRICULUM) - 1

    def set_stage(self, s):
        """
        Switch to stage s: the scene keeps only the first n pillars, moving goals use this stage's (R, ω); network and optimizer state are kept,
        the elite buffer is cleared (scores from the old scene are not comparable)
        """
        self.stage = s
        self.scene = stage_scene(s)
        self.value_fn = self._make_value_fn()
        self.elite = EliteBuffer(self.scene.n_goals)
        self.best_success = 0.0                    # best success rate of this stage (used by save_best)
        print("\n[Curriculum] stage %d/%d: %d curriculum pillars + %d fixed obstacles in the scene, training %d iterations" % (
            s + 1, len(Cfg.CURRICULUM), self.scene.n_obstacles, self.scene.n_fixed, Cfg.CURRICULUM[s][-1]))
        for k in np.where(self.scene.goal_moving)[0]:
            print("[Curriculum] %s moves around its center: R = %.2f m, ω = %.3f rad/s" % ((self.scene.goal_names[k],) + tuple(self.scene.goal_orbit[k, :2])))
        if stage_motion(s) is not None and stage_motion(s)[0] == 0:
            print("[Curriculum] moving goals stay at the orbit center in this stage")

    def save_best(self, it, stats):
        """When this stage reaches a new best success rate, also save ckpt_best_stageK.msgpack / policy_best_stageK.npz (not overwritten by later iterations)"""
        if stats["success"] <= self.best_success:
            return
        self.best_success = stats["success"]
        state = {"actor": self.actor_state, "critic": self.critic_state,
                 "elite_t": self.elite.times, "elite_s": self.elite.scores}
        with open(os.path.join(MODEL_DIR, "ckpt_best_stage%d.msgpack" % (self.stage + 1)), "wb") as f:
            f.write(serialization.to_bytes(state))
        self.export("policy_best_stage%d.npz" % (self.stage + 1))
        print("[Best] stage %d new best success rate %.1f%% (iteration %d), saved policy_best_stage%d.npz" % (
            self.stage + 1, stats["success"], it, self.stage + 1))

    def save_stage(self, s):
        import shutil
        m = stage_motion(s)
        tag = "stage%d_%dpillars" % (s + 1, Cfg.CURRICULUM[s][0]) + ("" if m is None else "_R%.1fw%.2f" % tuple(m))
        shutil.copy(self.ckpt_path, os.path.join(MODEL_DIR, "ckpt_%s.msgpack" % tag))
        shutil.copy(os.path.join(MODEL_DIR, "policy.npz"), os.path.join(MODEL_DIR, "policy_%s.npz" % tag))
        print("[Curriculum] stage %d finished, saved ckpt_%s.msgpack" % (s + 1, tag))

    # ---------------- training ----------------
    def sample_start(self, key, n, n_try=16):
        """
        Episode starts (n, 3). If the yaml sets start_range: sample uniformly in that range, taking for each episode the first of n_try candidates that can take off safely
        (start_ok, distance to obstacles >= robot_radius + START_CLEAR); if none, use start;
        otherwise: start plus a perturbation of ±START_NOISE (±0.05 in z)
        """
        sc = self.scene
        if sc.start_range is None:
            noise = jax.random.uniform(key, (n, 3), minval=-1, maxval=1) * jnp.array(
                [Cfg.START_NOISE, Cfg.START_NOISE, 0.05])
            return jnp.asarray(sc.start)[None] + noise
        lo, hi = jnp.asarray(sc.start_range[:, 0]), jnp.asarray(sc.start_range[:, 1])
        cand = lo + jax.random.uniform(key, (n, n_try, 3)) * (hi - lo)
        ok = start_ok(cand, sc, jnp)                                                  # (n, n_try)
        first = jnp.argmax(ok, axis=1)
        p = jnp.take_along_axis(cand, first[:, None, None], axis=1)[:, 0]
        return jnp.where(ok.any(axis=1)[:, None], p, jnp.asarray(sc.start)[None])

    def reset_states(self, key, n, times=None, p0=None):
        """
        times=None: all episodes start at the start position (used for MCMC value estimation)
        otherwise mix in mid-task states according to MIDSTART_RATIO: just finished dwelling in G_{k}, heading to G_{k+1},
        time tau = t_k + dwell, so that the later legs are trained enough as well
        p0: start positions (n, 3) of the episodes that start at the beginning (see sample_start); None samples new ones
        """
        sc = self.scene
        k1, k2, k3 = jax.random.split(key, 3)
        if p0 is None:
            p0 = self.sample_start(jax.random.fold_in(key, 2), n)
        noise = jax.random.uniform(k1, (n, 3), minval=-1, maxval=1) * jnp.array(
            [Cfg.START_NOISE, Cfg.START_NOISE, 0.05])
        if times is None:
            seg = jnp.zeros(n, jnp.int32)
        else:
            mid = jax.random.uniform(k2, (n,)) < Cfg.MIDSTART_RATIO
            seg = jnp.where(mid, jax.random.randint(k3, (n,), 1, sc.n_goals), 0)
        if times is None:
            tau = jnp.zeros(n)
        else:
            prev_t = jnp.take_along_axis(times, jnp.maximum(seg - 1, 0)[:, None], axis=1)[:, 0]
            tau = jnp.where(seg > 0, jnp.round(prev_t) + jnp.asarray(sc.goal_dwell_steps)[jnp.maximum(seg - 1, 0)], 0.0)
        # state just after finishing G_seg: at the goal's position at time tau, velocity equal to the goal's (0 for static goals)
        prev_k = jnp.maximum(seg - 1, 0)
        p_mid = goal_center(prev_k, tau * Cfg.DT_RL, sc, jnp) + noise * 0.5
        v_mid = goal_vel(prev_k, tau * Cfg.DT_RL, sc, jnp)
        p = jnp.where(seg[:, None] > 0, p_mid, p0)
        v = jnp.where(seg[:, None] > 0, v_mid, 0.0)
        # logic state as in the step that normally completes G_seg: task index prog = reach task of the next goal, p_prev = prog - 1, r = 2
        mid = seg > 0
        prog = jnp.asarray(sc.goal_task0)[seg].astype(jnp.float32)
        logic = jnp.stack([tau, jnp.where(mid, prog - 1.0, 0.0), prog, jnp.where(mid, 2.0, 0.0), jnp.ones(n)], axis=1)
        return jnp.concatenate([p, v, logic], axis=-1)

    def _make_value_fn(self):
        """Created only once (as a static argument of jit); network parameters are passed explicitly"""
        critic, scene = self.critic, self.scene

        def value_fn(params, states, times):
            return critic.apply(params, normalize_obs(states, times, scene, jnp))
        return value_fn

    def sample_times(self, key, p0):
        """
        p0: start positions of this batch (B, 3); the MCMC part evaluates values from each episode's own start, consistent with the rollout
        """
        B = Cfg.BATCH_SIZE
        n_uni, n_mcmc = int(Cfg.RATIO_UNI * B), int(Cfg.RATIO_MCMC * B)
        n_elite = B - n_uni - n_mcmc
        ku, km1, km2, ke, ke2 = jax.random.split(key, 5)
        sc = self.scene
        # feasibility: shortest flight time (steps) to G1 from each episode's own start; spacing between goals and latest arrival times, see Scene
        first_min = leg_dist(p0, 0, sc, jnp) / Cfg.V_PLAN / Cfg.DT_RL
        gaps, ub = jnp.asarray(sc.gap_steps), jnp.asarray(sc.t_ub)
        sl_u, sl_m, sl_e = slice(0, n_uni), slice(n_uni, n_uni + n_mcmc), slice(n_uni + n_mcmc, B)
        feas = lambda sl: (first_min[sl], gaps, ub)                                      # noqa: E731
        t_uni = sample_uniform_times(ku, n_uni, self.windows, feas(sl_u))
        t_mcmc = metropolis_hastings(km1, self.value_fn, self.critic_state.params,
                                     self.reset_states(km2, n_mcmc, p0=p0[sl_m]),
                                     sample_uniform_times(km2, n_mcmc, self.windows, feas(sl_m)), self.windows,
                                     first_min[sl_m], gaps)
        t_elite, ok = self.elite.sample(ke, n_elite)
        if not bool(ok):
            t_elite = sample_uniform_times(ke2, n_elite, self.windows, feas(sl_e))
        t_elite = repair_times(t_elite, self.windows, feas(sl_e))     # elite times come from other starts; repair them for this episode's start
        return jnp.concatenate([t_uni, t_mcmc, t_elite])

    def train(self):
        total = sum(c[-1] for c in Cfg.CURRICULUM)
        if self.start_iter >= total:
            print("[Run] the checkpoint has already been trained for %d iterations, CURRICULUM has %d in total, nothing left. "
                  "To continue training, increase the iterations of CURRICULUM in common/config.py first" % (self.start_iter, total))
            return
        B, T = Cfg.BATCH_SIZE, self.scene.T_steps
        critic_v = jax.jit(lambda params, obs: self.critic.apply(params, obs))
        self.set_stage(self.stage_of(self.start_iter))
        for it in range(self.start_iter, total):
            if self.stage_of(it) != self.stage:
                self.save(it - 1)                  # save the last iteration of this stage first, so the stage snapshot is not stuck at the previous multiple of 100
                self.save_stage(self.stage)
                self.set_stage(self.stage_of(it))
            sc = self.scene
            self.key, k_t, k_r, k_roll, k_up, k_p0 = jax.random.split(self.key, 6)
            p0 = self.sample_start(k_p0, B)
            times = self.sample_times(k_t, p0)
            init = self.reset_states(k_r, B, times, p0)
            traj = rollout(k_roll, self.actor.apply, self.actor_state.params, init, times, sc)

            # STL metrics are only meaningful for complete episodes that start at the start position
            full = init[:, Cfg.IDX_PROG] == 0
            P = traj["aug"][:, :, Cfg.IDX_P]
            rob = jnp.where(full, stl_robustness(P, sc), -1e9)
            self.elite.update(times, rob)

            obs = traj["obs"].reshape(B * T, -1)
            values = critic_v(self.critic_state.params, obs).reshape(B, T)
            next_values = critic_v(self.critic_state.params, traj["next_obs"].reshape(B * T, -1)).reshape(B, T)
            rewards = traj["reward"] * Cfg.REWARD_SCALE
            dones = jnp.zeros((B, T)).at[:, -1].set(1.0)
            adv, target = calculate_gae(rewards, values, next_values, dones)
            batch = {"obs": obs, "u": traj["u"].reshape(B * T, -1), "logp": traj["logp"].reshape(-1),
                     "adv": adv.reshape(-1), "target": target.reshape(-1)}
            self.actor_state, self.critic_state, info = update(
                self.actor_state, self.critic_state, batch, k_up, self.actor.apply, self.critic.apply)

            if it % 10 == 0:
                final = traj["aug"][:, -1]
                fm = full.astype(jnp.float32)
                nf = jnp.maximum(fm.sum(), 1.0)
                stats = {"return": float((traj["reward"].sum(1) * fm).sum() / nf),
                         "success": float(((rob > 0) * fm).sum() / nf * 100),
                         "goals": float((final[:, Cfg.IDX_PROG] * fm).sum() / nf),   # number of completed tasks (reach + dwell)
                         "safe": float((final[:, Cfg.IDX_CHI] * fm).sum() / nf * 100),
                         "entropy": float(info["entropy"]),
                         "loss_actor": float(info["loss_actor"]), "loss_critic": float(info["loss_critic"])}
                self.history["iter"].append(it)
                self.history["stage"].append(self.stage + 1)
                for k, v in stats.items():
                    self.history[k].append(v)
                best = int(jnp.argmax(rob))
                print("[Stg.%d] Iter. %5d | r %5.1f | Succ.rt. %5.1f%% | Cmpltd %.2f/%d | Cmpltd safely %5.1f%% | Rob.max %6.3f | "
                      "Critic Loss %.4f | RobMax's t*=%s" % (
                          self.stage + 1, it, stats["return"], stats["success"], stats["goals"], sc.n_tasks, stats["safe"],
                          float(rob[best]), stats["loss_critic"],
                          "[%s]" % ", ".join("%.3f" % v for v in np.asarray(times[best], dtype=float) * Cfg.DT_RL)))
                self.save_best(it, stats)
            if it % 100 == 0:
                self.save(it)

        self.save(total - 1)
        self.save_stage(self.stage)
        self.plot_curves()
        self.plot_best(np.asarray(P), np.asarray(rob))
        print("=== Training finished, model exported to %s ===" % MODEL_DIR)

    # ---------------- visualization ----------------
    def plot_curves(self):
        h = self.history
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        for ax, (k, title) in zip(axs.flat, [("return", "Episode return"), ("success", "STL success (%)"),
                                             ("goals", "Tasks completed (reach + dwell)"), ("safe", "Safe (%)"),
                                             ("entropy", "Entropy"), ("loss_critic", "Critic loss")]):
            ax.plot(h["iter"], h[k])
            end = 0
            for s_, c in enumerate(Cfg.CURRICULUM):
                n_it = c[-1]
                ax.axvline(end, color="gray", ls=":", lw=1)
                ax.text(end, 1.0, " " + stage_desc(s_),
                        transform=ax.get_xaxis_transform(), fontsize=7, va="top")
                end += n_it
            ax.set_title(title)
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, "training_curves.png"), dpi=110)
        plt.close()

    def plot_best(self, P, rob):
        sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
        import room_plot3d as rp
        sc = self.scene
        s = rp.arrays_from_scene(sc)
        traj = P[int(np.argmax(rob))]
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection="3d")
        rp.draw_scene(ax, s)
        rp.draw_traj(ax, traj, None, sc.lo[2])
        rp.finish(ax, s, "Best rollout, robustness=%.3f" % rob.max())
        plt.savefig(os.path.join(MODEL_DIR, "best_rollout.png"), dpi=110)
        plt.close()


SCENE_PATH = SCENE_FILE  


def prepare_run_dir(run, resume, overwrite):
    """
    Determine the model directory and freeze the training scene:
      new training: copy config/env_room.yaml to <model dir>/scene.yaml and train only with that copy (editing the yaml later does not affect this run);
              refuse to overwrite when the directory already contains a checkpoint (use another --run name, or add --resume / --overwrite)
      --resume: keep using the scene.yaml in the directory (with a notice if it differs from the current yaml in config)
    """
    import filecmp
    import shutil
    global MODEL_DIR, SCENE_PATH
    MODEL_DIR = run_dir(run)
    os.makedirs(MODEL_DIR, exist_ok=True)
    saved = os.path.join(MODEL_DIR, "scene.yaml")
    has_ckpt = os.path.exists(os.path.join(MODEL_DIR, "ckpt.msgpack"))
    if resume:
        if not os.path.exists(saved):
            shutil.copy(SCENE_FILE, saved)
            print("[Run] the old model directory has no scene.yaml, copied the current config/env_room.yaml")
        elif not filecmp.cmp(saved, SCENE_FILE, shallow=False):
            print("[Run] Note: config/env_room.yaml has changed; continued training still uses scene.yaml in the model directory")
    else:
        if has_ckpt and not overwrite:
            raise SystemExit("[Run] %s already contains a model. Use another --run name, or add --resume to continue or --overwrite to overwrite" % MODEL_DIR)
        shutil.copy(SCENE_FILE, saved)
    SCENE_PATH = saved
    print("[Run] model directory %s, scene %s" % (os.path.abspath(MODEL_DIR), SCENE_PATH))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default=None, help="save the model to models/<run>/ (models/ if not given)")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting an existing model in the directory (train from scratch)")
    ap.add_argument("--init", default=None, help="continue from the network in the checkpoint of models/<init>/ (without its training history), saved to --run")
    ap.add_argument("--iters", type=int, default=None,
                    help="use with --init: train only this many iterations with the settings of the last curriculum stage (real scene); default: that stage's iterations")
    args = ap.parse_args()
    if args.init:
        if args.resume:
            raise SystemExit("--init and --resume cannot be used together")
        Cfg.CURRICULUM = [tuple(Cfg.CURRICULUM[-1][:-1]) + (args.iters or Cfg.CURRICULUM[-1][-1],)]
    prepare_run_dir(args.run, args.resume, args.overwrite)
    tr = Trainer(args.seed)
    if args.resume:
        tr.load()
    elif args.init:
        tr.load_params(run_dir(args.init))
    tr.train()
