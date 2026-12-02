"""
High-level RL training (PPO + time-variable sampling), structure follows STL-BiNPI maze_example/RLtrain/train.py
Task: enter the goals in order G1→G2→G3(→L), each within its time window (and stay dwell seconds when dwell > 0), without collision;
      a goal Gj marked until must not be entered before G(j-1) is completed (until)

Environment curriculum (cf. noballs -> 1balls -> 2balls of STL-BiNPI maze_example): following Cfg.CURRICULUM, static curriculum obstacles and moving obstacles are added stage by stage,
each stage continues from the network of the previous stage, until the full scene.

Usage (in Maze_example/):
    python RLtrain/train.py              # train from scratch following the curriculum
    python RLtrain/train.py --resume     # continue from the last checkpoint (resumes in the right stage)
Output (models/): ckpt.msgpack latest checkpoint, ckpt_stageK_Npillars_Mmoving.msgpack checkpoint at the end of each stage,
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
from common.scene import Scene, dyn_init_phase, normalize_obs
from models.networks import Actor, Critic
from planning.rollout import rollout
from planning.sampling import EliteBuffer, metropolis_hastings, sample_uniform_times
from utils.stl_evaluator import stl_robustness


class Trainer:
    def __init__(self, seed=0):
        self.scene = Scene(SCENE_PATH, n_obstacles=Cfg.CURRICULUM[0][0], n_moving=self.stage_moving(0))
        sc = self.scene
        self.key = jax.random.PRNGKey(seed)
        self.windows = jnp.asarray(sc.time_windows_steps)
        print("[Init] %d goals, dwell %d steps, episode %d steps (%.0fs)" % (sc.n_goals, sc.dwell_steps, sc.T_steps, sc.T_steps * Cfg.DT_RL))
        if sc.until_idx:
            print("[Init] until goals:", [sc.goal_names[j] for j in sc.until_idx], "(must not be entered before they are due)")
        print("[Init] task time windows (s):", sc.windows.round(1).tolist())
        print("[Init] arrival-time sampling windows (s):", (np.asarray(self.windows) * Cfg.DT_RL).round(1).tolist())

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
                       "dwell_steps": self.scene.dwell_steps, "T_steps": self.scene.T_steps}, f, indent=2)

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

    @staticmethod
    def stage_moving(s):
        """Number of moving obstacles enabled in stage s; CURRICULUM written as (n_static, iterations) means all are enabled"""
        c = Cfg.CURRICULUM[s]
        return None if len(c) == 2 else c[1]

    def set_stage(self, s):
        """Switch to stage s: the scene keeps only the first n pillars; network and optimizer states are kept, the elite buffer is cleared (scores of the old scene are not comparable)"""
        n_obs = Cfg.CURRICULUM[s][0]
        self.stage = s
        self.scene = Scene(SCENE_PATH, n_obstacles=n_obs, n_moving=self.stage_moving(s))
        self.value_fn = self._make_value_fn()
        self.elite = EliteBuffer(self.scene.n_goals)
        self.best_success = 0.0                    # best success rate of this stage (used by save_best)
        print("\n[Curriculum] stage %d/%d: %d curriculum pillars + %d fixed obstacles in the scene, training %d iterations" % (
            s + 1, len(Cfg.CURRICULUM), self.scene.n_obstacles, self.scene.n_fixed, Cfg.CURRICULUM[s][-1]))
        print("[Curriculum] moving obstacles enabled: %d / %d" % (self.scene.n_dyn_active, self.scene.n_dyn))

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
        tag = "stage%d_%dpillars_%dmoving" % (s + 1, Cfg.CURRICULUM[s][0], self.scene.n_dyn_active)
        shutil.copy(self.ckpt_path, os.path.join(MODEL_DIR, "ckpt_%s.msgpack" % tag))
        shutil.copy(os.path.join(MODEL_DIR, "policy.npz"), os.path.join(MODEL_DIR, "policy_%s.npz" % tag))
        print("[Curriculum] stage %d finished, saved ckpt_%s.msgpack" % (s + 1, tag))

    # ---------------- training ----------------
    def sample_dyn_phase(self, key, n):
        """Phases of the moving obstacles at t=0: the same in every episode if the yaml fixes offset, otherwise uniform on [0, 2L)"""
        return dyn_init_phase(jax.random.uniform(key, (n, self.scene.n_dyn)), self.scene, jnp)

    def reset_states(self, key, n, times=None):
        """
        times=None: all episodes start at the start position (used for MCMC value estimation)
        otherwise mix in mid-task states according to MIDSTART_RATIO: just finished dwelling in G_{k}, heading to G_{k+1},
        time tau = t_k + dwell, so that the later legs are trained enough as well
        The phases of the moving obstacles are not part of the augmented state (see s0 in train, passed to rollout as episode parameters)
        """
        sc = self.scene
        k1, k2, k3 = jax.random.split(key, 3)
        noise = jax.random.uniform(k1, (n, 3), minval=-1, maxval=1) * jnp.array(
            [Cfg.START_NOISE, Cfg.START_NOISE, 0.05])
        if times is None:
            seg = jnp.zeros(n, jnp.int32)
        else:
            mid = jax.random.uniform(k2, (n,)) < Cfg.MIDSTART_RATIO
            seg = jnp.where(mid, jax.random.randint(k3, (n,), 1, sc.n_goals), 0)
        bases = jnp.concatenate([jnp.asarray(sc.start)[None], jnp.asarray(sc.goals)])   # start, G1, G2, ...
        p = bases[seg] + noise * jnp.where(seg[:, None] > 0, 0.5, 1.0)
        if times is None:
            tau = jnp.zeros(n)
        else:
            prev_t = jnp.take_along_axis(times, jnp.maximum(seg - 1, 0)[:, None], axis=1)[:, 0]
            tau = jnp.where(seg > 0, jnp.round(prev_t) + sc.dwell_steps, 0.0)
        # logic state identical to the step in which G_seg is completed normally (as in the example): p = seg, p_prev = p - 1, r = 2
        prog = seg.astype(jnp.float32)
        logic = jnp.stack([tau, jnp.where(seg > 0, prog - 1.0, 0.0), prog, jnp.where(seg > 0, 2.0, 0.0),
                           jnp.ones(n)], axis=1)
        return jnp.concatenate([p, jnp.zeros((n, 3)), logic], axis=-1)

    def _make_value_fn(self):
        """Created only once (as a static argument of jit); network parameters are passed explicitly"""
        critic, scene = self.critic, self.scene

        def value_fn(params, states, times):
            return critic.apply(params, normalize_obs(states, times, scene, jnp))
        return value_fn

    def sample_times(self, key):
        """The critic only sees the augmented state (no moving obstacles); the MCMC part evaluates from the start state"""
        B = Cfg.BATCH_SIZE
        n_uni, n_mcmc = int(Cfg.RATIO_UNI * B), int(Cfg.RATIO_MCMC * B)
        n_elite = B - n_uni - n_mcmc
        ku, km1, km2, ke, ke2 = jax.random.split(key, 5)
        t_uni = sample_uniform_times(ku, n_uni, self.windows)
        t_mcmc = metropolis_hastings(km1, self.value_fn, self.critic_state.params,
                                     self.reset_states(km2, n_mcmc),
                                     sample_uniform_times(km2, n_mcmc, self.windows), self.windows)
        t_elite, ok = self.elite.sample(ke, n_elite)
        if not bool(ok):
            t_elite = sample_uniform_times(ke2, n_elite, self.windows)
        return jnp.concatenate([t_uni, t_mcmc, t_elite])

    def train(self):
        total = sum(c[-1] for c in Cfg.CURRICULUM)
        B, T = Cfg.BATCH_SIZE, self.scene.T_steps
        critic_v = jax.jit(lambda params, obs: self.critic.apply(params, obs))
        self.set_stage(self.stage_of(self.start_iter))
        for it in range(self.start_iter, total):
            if self.stage_of(it) != self.stage:
                self.save(it - 1)                  # save the last iteration of this stage first, so the stage snapshot is not stuck at the previous multiple of 100
                self.save_stage(self.stage)
                self.set_stage(self.stage_of(it))
            sc = self.scene
            self.key, k_t, k_r, k_roll, k_up, k_s0 = jax.random.split(self.key, 6)
            s0 = self.sample_dyn_phase(k_s0, B)
            times = self.sample_times(k_t)
            init = self.reset_states(k_r, B, times)
            traj = rollout(k_roll, self.actor.apply, self.actor_state.params, init, times, s0, sc)

            # STL metrics are only meaningful for complete episodes that start at the start position
            full = init[:, Cfg.IDX_PROG] == 0
            P = traj["aug"][:, :, Cfg.IDX_P]
            rob = jnp.where(full, stl_robustness(P, sc, s0), -1e9)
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
                         "goals": float((final[:, Cfg.IDX_PROG] * fm).sum() / nf),
                         "safe": float((final[:, Cfg.IDX_CHI] * fm).sum() / nf * 100),
                         "entropy": float(info["entropy"]),
                         "loss_actor": float(info["loss_actor"]), "loss_critic": float(info["loss_critic"])}
                self.history["iter"].append(it)
                self.history["stage"].append(self.stage + 1)
                for k, v in stats.items():
                    self.history[k].append(v)
                best = int(jnp.argmax(rob))
                print("[Stg.%d|%d mov] Iter. %5d | r %5.1f | Succ.rt. %5.1f%% | Cmpltd %.2f/%d | Cmpltd safely %5.1f%% | Rob.max %6.3f | "
                      "Critic Loss %.4f | RobMax's t*=%s" % (
                          self.stage + 1, sc.n_dyn_active, it, stats["return"], stats["success"], stats["goals"], sc.n_goals, stats["safe"],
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
                                             ("goals", "Goals completed"), ("safe", "Safe (%)"),
                                             ("entropy", "Entropy"), ("loss_critic", "Critic loss")]):
            ax.plot(h["iter"], h[k])
            end = 0
            for s_, c in enumerate(Cfg.CURRICULUM):
                n_obs, n_it = c[0], c[-1]
                ax.axvline(end, color="gray", ls=":", lw=1)
                ax.text(end, 1.0, " %d pillars %s moving" % (n_obs, "all" if len(c) == 2 else c[1]),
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
    args = ap.parse_args()
    prepare_run_dir(args.run, args.resume, args.overwrite)
    tr = Trainer(args.seed)
    if args.resume:
        tr.load()
    tr.train()
