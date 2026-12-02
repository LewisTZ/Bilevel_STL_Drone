"""
Reads env_room.yaml into numeric arrays, and provides geometry and logic functions that work with numpy / jax.numpy.
The xp argument is numpy or jax.numpy, so training (JAX) and deployment (numpy) share the same rules.
"""
import numpy as np
import yaml

from .config import Cfg, SCENE_FILE
from .task_spec import expand_goals, gf_gap_violations, temporal_relation_violations


class Scene:
    def __init__(self, path=SCENE_FILE, n_obstacles=None, motion=None):
        """
        n_obstacles: for curriculum training, load only the first n curriculum obstacles of the yaml; None loads all (real scene).
        obstacles marked fixed: true are not part of the curriculum, are loaded in every stage and do not count towards n
        motion: for curriculum training, (R, ω) overrides the orbit radius and angular velocity of moving goals (goals with motion) in the yaml; the phase is taken from the yaml;
                R = 0 keeps the goal at the orbit center. None follows the yaml (real scene)
        """
        self.path, self.n_obstacles_arg = path, n_obstacles      # for building the center version of the scene for the high-level RL at deployment (see PolicyNP)
        with open(path) as f:
            s = yaml.safe_load(f)
        is_fixed = [bool(ob.get("fixed", False)) for ob in s["obstacles"]]
        rank = np.cumsum([not f for f in is_fixed])          # index of each curriculum obstacle in the yaml (from 1)
        if n_obstacles is not None:
            s["obstacles"] = [ob for ob, f, r in zip(s["obstacles"], is_fixed, rank) if f or r <= n_obstacles]
        self.n_fixed = sum(is_fixed)
        self.n_obstacles = len(s["obstacles"]) - self.n_fixed   # number of loaded curriculum obstacles
        room = s["room"]
        self.lo = np.array([room["x"][0], room["y"][0], room["z"][0]], dtype=np.float32)
        self.hi = np.array([room["x"][1], room["y"][1], room["z"][1]], dtype=np.float32)
        self.start = np.array(s["start"], dtype=np.float32)
        # random start range for training start_range: [[x0, x1], [y0, y1], [z0, z1]] (optional). If omitted, only a START_NOISE perturbation around start
        sr = s.get("start_range")
        self.start_range = None if sr is None else np.array(sr, dtype=np.float32)   # (3, 2)
        if self.start_range is not None:
            if self.start_range.shape != (3, 2) or np.any(self.start_range[:, 0] > self.start_range[:, 1]):
                raise ValueError("start_range must be [[x0, x1], [y0, y1], [z0, z1]] with lower <= upper in each row")
            if np.any(self.start_range[:, 0] < self.lo) or np.any(self.start_range[:, 1] > self.hi):
                raise ValueError("start_range exceeds the room")

        cyl, box = [], []
        for ob in s["obstacles"]:
            if ob["type"] == "cylinder":
                cyl.append([ob["center"][0], ob["center"][1], ob["radius"], ob["z_range"][0], ob["z_range"][1]])
            else:
                box.append(list(ob["center"]) + [v / 2.0 for v in ob["size"]])
        self.cyl = np.array(cyl, dtype=np.float32).reshape(-1, 5)   # cx, cy, r, z0, z1
        self.box = np.array(box, dtype=np.float32).reshape(-1, 6)   # cx, cy, cz, hx, hy, hz

        if s.get("moving_obstacles"):
            raise ValueError("moving obstacles are not supported, remove moving_obstacles from the yaml")
        self.aug_dim = Cfg.AUG_DIM

        if s.get("landing"):
            raise ValueError("landing in the yaml is no longer supported: add it as the last goal in goals with until: true")
        # the goals (regions) in the yaml are expanded into a sequence of visits: GF goals (every) become several visits G1.1, G2.1, G1.2, ...,
        # each visit is a "goal" (with its own time window, time variable t_k and geodesic table), see task_spec.py
        goals, gf, relations = expand_goals(s, with_relations=True)
        self.goal_names = [g["_name"] for g in goals]
        self.goal_region = np.array([g["_region"] for g in goals], np.int32)     # goal index in the yaml (same for all visits of a region)
        self.goal_gf = np.array([-1 if g["_gf"] is None else g["_gf"] for g in goals], np.int32)   # GF region it belongs to, -1 for ordinary goals
        self.goal_formula_child = np.array([bool(g.get("_formula_child", False)) for g in goals])
        # a goal with until: true must not be entered before it is due: (¬inside Gk) U (inside G(k-1)), i.e. not before all previous goals are completed
        self.until_idx = [k for k, g in enumerate(goals) if g.get("until", False) and k > 0]
        self.goal_until = np.array([k in self.until_idx for k in range(len(goals))])
        # goal regions: sphere {center, radius} or box {center, size}
        self.goals = np.array([g["center"] for g in goals], dtype=np.float32)
        self.goal_is_box = np.array(["size" in g for g in goals])
        self.goal_r = np.array([g.get("radius", 0.0) for g in goals], dtype=np.float32)
        self.goal_half = np.array([[v / 2.0 for v in g["size"]] if "size" in g else [0.0] * 3 for g in goals],
                                  dtype=np.float32).reshape(-1, 3)
        self.goal_r_in = np.where(self.goal_is_box, self.goal_half.min(axis=1), self.goal_r)   # radius of the inscribed sphere
        # moving goal motion: {type: circle, radius: R, omega: ω, phase: φ}: the sphere center moves on a horizontal circle around center,
        # center at time t (s, from task start) = center + R [cos(ωt+φ), sin(ωt+φ), 0] (see goal_center).
        # goals without motion are static, stored as R = ω = φ = 0
        orbit = []
        for k, g in enumerate(goals):
            m = g.get("motion")
            if m is None:
                orbit.append([0.0, 0.0, 0.0])
                continue
            if m.get("type", "circle") != "circle":
                raise ValueError("%s: motion.type only supports circle" % self.goal_names[k])
            if "size" in g or k in self.until_idx:
                raise ValueError("%s: only spherical, non-until goals can move" % self.goal_names[k])
            R, w = (float(m["radius"]), float(m["omega"])) if motion is None else (float(motion[0]), float(motion[1]))
            orbit.append([R, w, float(m.get("phase", 0.0))])
        self.goal_orbit = np.array(orbit, dtype=np.float32).reshape(-1, 3)      # (G, 3): R, ω (rad/s), φ (rad)
        self.goal_moving = self.goal_orbit[:, 0] > 0
        # the task time window time_window [a, b] (s) can be omitted: it is then the whole task [0, horizon] (only order and completion within the horizon are required)
        if any("time_window" not in g for g in goals) and "horizon" not in s["task"]:
            raise ValueError("task.horizon must be given when some goal has no time_window")
        h = float(s["task"].get("horizon", 0.0))
        self.windows = np.array([g.get("time_window", [0.0, h]) for g in goals], dtype=np.float32)  # seconds
        # dwell time per goal: the goal's dwell (s) takes precedence, otherwise task.dwell (default 0); 0 means done on entry
        task_dwell_default = float(s["task"].get("dwell", 0.0))
        self.goal_dwell = np.array([float(g.get("dwell", task_dwell_default)) for g in goals], dtype=np.float32)
        self.robot_radius = float(s["task"]["robot_radius"])
        self.r_safe_train = self.robot_radius - Cfg.SAFE_TRAIN_SLACK
        self.n_goals = len(self.goals)

        self._build_geodesic()

        # derived quantities (RL steps)
        self.goal_dwell_steps = np.round(self.goal_dwell / Cfg.DT_RL).astype(np.int32)
        # task sequence (as the subgoals of the examples; each task has a goal and a time variable t_idx = goal index):
        #   one reach task per goal; a goal with dwell > 0 is followed by a dwell task. E.g. dwell at G3: [reach G1, reach G2, reach G3, stay G3]
        task_goal, task_dwell = [], []
        self.goal_task0 = np.zeros(self.n_goals + 1, np.int32)          # index of each goal's reach task; last entry = n_tasks
        for k in range(self.n_goals):
            self.goal_task0[k] = len(task_goal)
            task_goal.append(k); task_dwell.append(False)
            if self.goal_dwell_steps[k] > 0:
                task_goal.append(k); task_dwell.append(True)
        self.n_tasks = len(task_goal)
        self.goal_task0[self.n_goals] = self.n_tasks
        self.task_goal = np.array(task_goal, np.int32)                  # goal of each task (also the index of its time variable)
        self.task_dwell = np.array(task_dwell)                          # whether the task is a dwell task
        self.task_dwell_steps = np.where(self.task_dwell, self.goal_dwell_steps[self.task_goal], 0).astype(np.int32)
        self.task_goal_ext = np.append(self.task_goal, self.n_goals).astype(np.int32)   # G when p = n_tasks
        self.task_names = ["%s %s" % ("stay" if d else "reach", self.goal_names[g])
                           for g, d in zip(self.task_goal, self.task_dwell)]
        self.horizon = float(s["task"].get("horizon", self.windows[-1, 1]))   # total task duration (s)
        self.T_steps = int(round(self.horizon / Cfg.DT_RL))
        # task time windows (for the STL check): the dwell must start within [a_k, b_k - dwell_k] (RL steps)
        self.task_windows_steps = np.stack(
            [self.windows[:, 0] / Cfg.DT_RL, (self.windows[:, 1] - self.goal_dwell) / Cfg.DT_RL], axis=1)
        # sampling windows (for selecting arrival times t_k): sampling_window from the yaml, otherwise the task time window (as SAMPLING_WINDOWS in Maze)
        self.sampling_windows = np.array(
            [g.get("sampling_window", [w[0], w[1] - d]) for g, w, d in zip(goals, self.windows, self.goal_dwell)],
            dtype=np.float32)
        self.time_windows_steps = self.sampling_windows / Cfg.DT_RL
        # feasibility of arrival times (RL steps): consecutive goals are at least gap_k = flight time of leg k+1 (at V_PLAN) + dwell of goal k apart;
        # t_ub[k] = latest feasible arrival time of goal k (leaving time for the later goals, computed backwards from the last goal).
        # the flight time of the first leg (start -> G1) depends on the start and is computed by the caller from the actual start
        self.gap_steps = (self.leg_len[1:] / Cfg.V_PLAN / Cfg.DT_RL + self.goal_dwell_steps[:-1]).astype(np.float32)
        # GF region (G_[a, b-c] F_[0, c-d] G_[0, d]): upper bound E = c - d on the spacing of consecutive arrival times of the same region (RL steps, rounded down);
        # the G interval used by the STL robustness [Ga, Gb] = [a, b - c] (RL steps)
        self.gf = gf
        # compiled form of the general formula G F (G1 and F G2): in every pair of visits the dwell in G2 must start
        # at most max_gap seconds after the corresponding dwell start in G1. This differs from the GF bound on "consecutive visits of the same goal".
        self.temporal_relations = relations
        for g in self.gf:
            g["E"] = float(np.floor(g["gap"] / Cfg.DT_RL + 1e-6))
            if "pair_within" in g:
                g["pair_E"] = int(np.floor(float(g["pair_within"]) / Cfg.DT_RL + 1e-6))
            g["Ga"], g["Gb"] = int(round(g["a"] / Cfg.DT_RL)), int(round((g["b"] - g["every"]) / Cfg.DT_RL))
            g["D"] = int(round(g["dwell"] / Cfg.DT_RL))
            g["k0"] = g["visits"][0]                   # region geometry (center, radius, motion) from the first visit
        self._time_closure()

    def _time_closure(self):
        """
        The constraints on the arrival times t_k (RL steps) form a system of difference constraints:
          sampling window lo_k <= t_k <= hi_k; consecutive goals t_{k+1} - t_k >= gap_k (flight + dwell);
          consecutive visits of the same GF region t_q - t_p <= E
        Floyd-Warshall closure (incl. indirect constraints): t_D[i, j] = upper bound of t_j - t_i; t_lo / t_ub = earliest / latest feasible arrival time of each goal
        (t_ub equals the former latest feasible time computed backwards from the last goal; identical without GF goals).
        With the closure, taking values one by one in [max(t_lo_k, t_i - t_D[k, i]), min(t_ub_k, t_i + t_D[i, k])] (i < k already chosen) always completes to a feasible solution.
        the flight time of the first leg (start -> first goal) depends on the start; the caller adds t_0 >= first_min
        """
        G, o = self.n_goals, self.n_goals                     # node o is the time origin
        W = np.full((G + 1, G + 1), np.inf)
        np.fill_diagonal(W, 0.0)
        W[o, :G] = self.time_windows_steps[:, 1]
        W[:G, o] = -self.time_windows_steps[:, 0]
        for k in range(G - 1):
            W[k + 1, k] = min(W[k + 1, k], -float(self.gap_steps[k]))
        for g in self.gf:
            for p, q in zip(g["visits"][:-1], g["visits"][1:]):
                W[p, q] = min(W[p, q], g["E"])
        for r in self.temporal_relations:
            W[r["before"], r["after"]] = min(W[r["before"], r["after"]],
                                                float(r["max_gap"]) / Cfg.DT_RL)
        D = W.copy()
        for m in range(G + 1):
            D = np.minimum(D, D[:, m:m + 1] + D[m:m + 1, :])
        if np.any(np.diag(D) < -1e-6):
            hint = []
            for g in self.gf:
                need, p, q = max((float(self.gap_steps[p:q].sum()) * Cfg.DT_RL, p, q)
                                 for p, q in zip(g["visits"][:-1], g["visits"][1:])) if len(g["visits"]) > 1 else (0, 0, 0)
                if need > g["E"] * Cfg.DT_RL + 1e-6:
                    hint.append("%s: between consecutive visits (e.g. %s -> %s) at V_PLAN = %.1f m/s at least %.1f s are needed (flight + dwell), "
                                "more than every - dwell = %g s" % (g["name"], self.goal_names[p], self.goal_names[q],
                                                              Cfg.V_PLAN, need, g["gap"]))
            raise ValueError("the arrival-time constraints have no solution (time windows, flight times and GF spacing contradict each other)%s" % (
                ":\n  " + "\n  ".join(hint) if hint else ", relax time_window / every or reduce visits"))
        self.t_D = D[:G, :G].astype(np.float32)
        self.t_ub = D[o, :G].astype(np.float32)
        self.t_lo = (-D[:G, o] + 0.0).astype(np.float32)      # + 0.0 removes -0.0

    def times_ok(self, starts, ends, tol=1e-9):
        """
        Whether the dwell start / completion times (s, None if not completed) satisfy the timing specification: [dwell start, completion] of each goal within its time window,
        and dwell starts of consecutive visits of the same GF region at most every - dwell apart
        """
        win = all(s is not None and e is not None and self.windows[k, 0] <= s + tol and e <= self.windows[k, 1] + tol
                  for k, (s, e) in enumerate(zip(starts, ends)))
        return win and not gf_gap_violations(starts, self.gf, tol) \
            and not temporal_relation_violations(starts, self.temporal_relations, tol)

    def fixed_times(self, margin):
        """
        Arrival times (s) set by hand in MPPI-only mode (ablation): end of time window − dwell − margin;
        with GF goals the latest feasible arrival time of the closure − margin (so that the spacing of the visits of a region is satisfied)
        """
        if self.gf:
            return self.t_ub.astype(float) * Cfg.DT_RL - margin
        return (self.windows[:, 1] - self.goal_dwell - margin).astype(float)

    def _build_geodesic(self, res=0.05):
        """
        One 3D geodesic distance field per goal: shortest path from each point to the goal region (sphere/box) around obstacles, 0 inside the region.
        For a moving goal this table is to the whole ring it sweeps (goal_sweep_sdf); in addition GEO_PHASES phase points along the orbit get one table each
        (geo_phase); the geodesic distance to the goal at the current time is interpolated between neighboring phases (see goal_dist).
        Used for RL reward shaping, the far-field MPPI funnel constraint and the arrival-time feasibility check at deployment.
          Grid res, 26-neighbor Dijkstra (scipy). Not traversable: as is_safe_train (closer than r_safe_train to obstacles; walls / floor / ceiling
          relaxed by WALL_BONUS_TRAIN), obstacles only block within their own height range; until-goals not yet due when heading to Gk (grown by UNTIL_MARGIN)
          are not traversable either. Unreachable cells (inside obstacles etc.) get straight-line distance + GEO_UNREACHABLE,
          so passing through an obstacle is never "shorter" than going around.
          Results are cached in models/geo_cache/ keyed by the scene content (without scipy the cache is read directly; it must be generated once with scipy)
        """
        import hashlib
        import os
        from .config import MODEL_DIR
        key = hashlib.sha1(b"".join(np.ascontiguousarray(np.asarray(v, np.float64)).tobytes() for v in [
            self.lo, self.hi, self.cyl, self.box, self.goals, self.goal_r, self.goal_half, self.goal_is_box,
            self.goal_orbit[:, 0], self.until_idx, [self.r_safe_train, res, Cfg.UNTIL_MARGIN, Cfg.WALL_BONUS_TRAIN, GEO_UNREACHABLE,
                                                    Cfg.GEO_PHASES]])).hexdigest()[:16]
        cache = os.path.join(MODEL_DIR, "geo_cache", "geo3d_%s.npz" % key)
        axes = [np.arange(self.lo[i], self.hi[i] + 1e-6, res) for i in range(3)]
        shape = tuple(len(a) for a in axes)
        # index of each moving goal in geo_phase (-1 for static goals)
        self.geo_slot = np.cumsum(self.goal_moving) * self.goal_moving - 1
        if os.path.exists(cache):
            data = np.load(cache)
            self.geo, self.geo_phase = data["geo"], data["geo_phase"]
        else:
            self.geo, self.geo_phase = self._dijkstra_fields(axes, shape, res)
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez_compressed(cache, geo=self.geo, geo_phase=self.geo_phase)
            except OSError:
                pass
        self.geo_res = res
        self.geo_n = np.array(shape)
        # geodesic length of each leg: start → G1 region, G1 center → G2 region, ... (upper bound by leg_dist for moving goals)
        prev = np.concatenate([self.start[None], self.goals[:-1]])
        self.leg_len = np.array([float(leg_dist(prev[k], k, self)) for k in range(len(self.goals))])
        # longest geodesic distance to G1 from the start range (positions where takeoff is safe): the first time window must allow for the farthest start
        self.leg0_max = self.leg_len[0]
        if self.start_range is not None:
            g = np.stack(np.meshgrid(*[np.linspace(a, b, 9) for a, b in self.start_range], indexing="ij"), -1).reshape(-1, 3)
            ok = start_ok(g, self)
            if not ok.any():
                raise ValueError("no safe takeoff position inside start_range (all inside or too close to obstacles)")
            self.leg0_max = max(self.leg0_max, float(leg_dist(g[ok], 0, self).max()))

    def sample_start(self, rng):
        """numpy: random safe takeoff position, uniform in start_range (for the Python simulation); returns start if start_range is not set"""
        if self.start_range is None:
            return self.start.copy()
        for _ in range(1000):
            p = rng.uniform(self.start_range[:, 0], self.start_range[:, 1]).astype(np.float32)
            if start_ok(p, self):
                return p
        return self.start.copy()

    def _dijkstra_fields(self, axes, shape, res):
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import dijkstra
        except ImportError:
            raise RuntimeError("computing 3D geodesic distances requires scipy; please pip install scipy, or in an environment with scipy "
                               "run once to generate the models/geo_cache/ cache")
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        free = np.concatenate([static_sdf(P[i:i + 200000], self, np, Cfg.WALL_BONUS_TRAIN)
                               for i in range(0, len(P), 200000)]) > self.r_safe_train
        idx = np.arange(len(P)).reshape(shape)
        offs = [(dx, dy, dz) for dx in (0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]
        pairs = []
        for o in offs:                                            # 13 directions (the other half follows from the undirected graph)
            sa = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(o, shape))
            sb = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(o, shape))
            pairs.append((idx[sa].ravel(), idx[sb].ravel(), res * float(np.linalg.norm(o))))
        sdf_goal = [goal_sweep_sdf(P, k, self) for k in range(self.n_goals)]   # static goals (incl. until) are their regions
        graphs, memo = {}, {}

        def field(k, sdf, center, tag=None):
            """
            Geodesic distance table to the region {sdf <= 0} on the graph used when heading to goal k.
            tag: visits of the same region (GF) give the same result and are reused per (region, tag, blocking until-goals)
            """
            block = tuple(j for j in self.until_idx if j > k)      # until-goals not yet due
            key = (int(self.goal_region[k]), tag, block)
            if key in memo:
                return memo[key]
            if block not in graphs:
                ok_node = free.copy()
                for j in block:
                    ok_node &= sdf_goal[j] >= Cfg.UNTIL_MARGIN
                rows, cols, w = [], [], []
                for a, b, d in pairs:
                    m = ok_node[a] & ok_node[b]
                    rows.append(a[m]); cols.append(b[m]); w.append(np.full(m.sum(), d, np.float32))
                graphs[block] = (coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                                            shape=(len(P), len(P))).tocsr(), ok_node)
            g, ok_node = graphs[block]
            src = np.where((sdf <= 0.0) & ok_node)[0]
            if len(src) == 0:                                     # region too small or touching obstacles: take the traversable cells closest to the region
                src = np.array([np.argmin(np.where(ok_node, sdf, np.inf))])
            dist = dijkstra(g, directed=False, indices=src, min_only=True)
            eu = np.linalg.norm(P - center, axis=1)
            memo[key] = np.where(np.isfinite(dist), dist, eu + GEO_UNREACHABLE).reshape(shape).astype(np.float32)
            return memo[key]

        fields = [field(k, sdf_goal[k], self.goals[k]) for k in range(self.n_goals)]
        phase = []                                                # moving goals: one table per phase point along the orbit
        for k in np.where(self.goal_moving)[0]:
            R = self.goal_orbit[k, 0]
            per = []
            for i, th in enumerate(2 * np.pi * np.arange(Cfg.GEO_PHASES) / Cfg.GEO_PHASES):
                c = self.goals[k] + R * np.array([np.cos(th), np.sin(th), 0.0], np.float32)
                per.append(field(k, np.linalg.norm(P - c, axis=1) - self.goal_r[k], c, tag=i))
            phase.append(np.stack(per))
        geo_phase = np.stack(phase) if phase else np.zeros((0, Cfg.GEO_PHASES) + shape, np.float32)
        return np.stack(fields), geo_phase                        # (G, nx, ny, nz), (M, GEO_PHASES, nx, ny, nz)


GEO_UNREACHABLE = 10.0   # unreachable cells in the geodesic table (inside obstacles etc.) = straight-line distance + this value


def geodesic_dist(p, k, scene, xp=np, geo=None):
    """
    3D geodesic distance to the region of goal k (table lookup, 0 inside; for a moving goal to the ring it sweeps). p: (..., 3), k: integer (may be traced)
    geo: geodesic distance table, default scene.geo (MPPI passes it into jit as an argument so that the ~10 MB table is not compiled in as a constant)
    """
    geo = xp.asarray(scene.geo) if geo is None else geo
    ijk = xp.clip(xp.round((p[..., :3] - scene.lo) / scene.geo_res), 0, scene.geo_n - 1).astype(np.int32)
    return geo[k, ijk[..., 0], ijk[..., 1], ijk[..., 2]]


def goal_center(k, t, scene, xp=np):
    """
    Center of goal k at time t (s, from task start): center + R [cos(ωt+φ), sin(ωt+φ), 0], R = 0 for static goals.
    k, t can be scalars, arrays (broadcast) or traced; returns (..., 3)
    """
    c = xp.asarray(scene.goals)[k]
    o = xp.asarray(scene.goal_orbit)[k]
    th = o[..., 1] * t + o[..., 2]
    off = xp.stack([o[..., 0] * xp.cos(th), o[..., 0] * xp.sin(th), xp.zeros_like(th)], axis=-1)
    return c + off


def goal_vel(k, t, scene, xp=np):
    """Velocity of goal k at time t, Rω [-sin(ωt+φ), cos(ωt+φ), 0], 0 for static goals. Arguments as goal_center"""
    o = xp.asarray(scene.goal_orbit)[k]
    th = o[..., 1] * t + o[..., 2]
    s = o[..., 0] * o[..., 1]
    return xp.stack([-s * xp.sin(th), s * xp.cos(th), xp.zeros_like(th)], axis=-1)


def goal_sdf(p, k, t, scene, xp=np):
    """
    Signed distance from the vehicle center to the surface of goal k's region at time t (negative inside). Sphere: |p-c(t)| - r; box: box SDF.
    k, t may be traced; p: (..., 3), t is broadcast against the leading dimensions of p (e.g. p: (B, T, 3), t: (T,))
    """
    d = p - goal_center(k, t, scene, xp)
    sph = xp.linalg.norm(d, axis=-1) - xp.asarray(scene.goal_r)[k]
    q = xp.abs(d) - xp.asarray(scene.goal_half)[k]
    box = xp.linalg.norm(xp.maximum(q, 0.0), axis=-1) + xp.minimum(xp.max(q, axis=-1), 0.0)
    return xp.where(xp.asarray(scene.goal_is_box)[k], box, sph)


def goal_sweep_sdf(p, k, scene):
    """numpy, integer k: signed distance to the region swept by goal k. Static goals: goal_sdf; moving spherical goals: a torus"""
    if not scene.goal_moving[k]:
        return goal_sdf(p, k, 0.0, scene)
    d = p - scene.goals[k]
    ring = np.hypot(d[..., 0], d[..., 1]) - scene.goal_orbit[k, 0]
    return np.hypot(ring, d[..., 2]) - scene.goal_r[k]


def _phase_lookup(p, slot, scene, xp, geo_phase):
    """Values of the geodesic tables of a moving goal's phase points at p: (GEO_PHASES, ...); slot is an integer"""
    gp = xp.asarray(scene.geo_phase) if geo_phase is None else geo_phase
    ijk = xp.clip(xp.round((p[..., :3] - scene.lo) / scene.geo_res), 0, scene.geo_n - 1).astype(np.int32)
    return gp[slot][:, ijk[..., 0], ijk[..., 1], ijk[..., 2]]


def goal_dist(p, k, t, scene, xp=np, geo=None, geo_phase=None):
    """
    Geodesic distance to the region of goal k at time t (0 inside), for rewards and the MPPI funnel. Static goals look up geo;
    moving goals interpolate linearly between the geodesic tables (geo_phase) of the two phase points adjacent to the current phase ωt+φ; within GEO_NEAR of the goal surface
    the straight-line distance to the current goal is used (no obstacles in this range, so straight line = geodesic, and no phase interpolation error).
    geo / geo_phase: geodesic distance tables, default from scene (MPPI passes them into jit as arguments)
    """
    geo_d = geodesic_dist(p, k, scene, xp, geo)
    if not scene.goal_moving.any():
        return geo_d
    n = Cfg.GEO_PHASES
    o = xp.asarray(scene.goal_orbit)[k]
    u = ((o[1] * t + o[2]) / (2 * np.pi)) % 1.0 * n             # phase position (0..n)
    i0 = xp.floor(u).astype(np.int32) % n
    w = u - xp.floor(u)
    slot = xp.maximum(xp.asarray(scene.geo_slot)[k], 0)
    gp = xp.asarray(scene.geo_phase) if geo_phase is None else geo_phase
    ijk = xp.clip(xp.round((p[..., :3] - scene.lo) / scene.geo_res), 0, scene.geo_n - 1).astype(np.int32)
    d0 = gp[slot, i0, ijk[..., 0], ijk[..., 1], ijk[..., 2]]
    d1 = gp[slot, (i0 + 1) % n, ijk[..., 0], ijk[..., 1], ijk[..., 2]]
    sd = goal_sdf(p, k, t, scene, xp)
    d_move = xp.where(sd < Cfg.GEO_NEAR, xp.maximum(sd, 0.0), (1.0 - w) * d0 + w * d1)
    return xp.where(xp.asarray(scene.goal_moving)[k], d_move, geo_d)


def leg_dist(p, k, scene, xp=np):
    """Upper bound of the path length for arrival-time feasibility (integer k): geodesic distance; for a moving goal the farthest of all phase points on the orbit (worst case)"""
    if not scene.goal_moving[k]:
        return geodesic_dist(p, k, scene, xp)
    return _phase_lookup(p, int(scene.geo_slot[k]), scene, xp, None).max(axis=0)


def until_violated(p, k, scene, xp=np):
    """Violation of the until constraint: goal Gj was entered while the current goal index k has not reached that until-goal j (k < j). Always False without until-goals"""
    v = xp.zeros(p.shape[:-1], bool)
    for j in scene.until_idx:      # until-goals cannot move (checked in Scene), any time will do
        v = xp.logical_or(v, xp.logical_and(k < j, goal_sdf(p, j, 0.0, scene, xp) <= 0.0))
    return v


def obstacle_sdf(p, scene, xp=np):
    """Distance from the vehicle center to the nearest obstacle surface (pillars, boxes), excluding walls / floor / ceiling. Used for collision checks"""
    d = xp.full(p.shape[:-1], 1e3)
    if scene.cyl.shape[0] > 0:
        c = scene.cyl
        horiz = xp.sqrt((p[..., None, 0] - c[:, 0]) ** 2 + (p[..., None, 1] - c[:, 1]) ** 2) - c[:, 2]
        vert = xp.maximum(c[:, 3] - p[..., None, 2], p[..., None, 2] - c[:, 4])
        out = xp.sqrt(xp.maximum(horiz, 0.0) ** 2 + xp.maximum(vert, 0.0) ** 2)
        d = xp.minimum(d, xp.min(out + xp.minimum(xp.maximum(horiz, vert), 0.0), axis=-1))
    if scene.box.shape[0] > 0:
        b = scene.box
        q = xp.abs(p[..., None, :] - b[:, :3]) - b[:, 3:]
        out = xp.sqrt(xp.sum(xp.maximum(q, 0.0) ** 2, axis=-1))
        d = xp.minimum(d, xp.min(out + xp.minimum(xp.max(q, axis=-1), 0.0), axis=-1))
    return d


def static_sdf(p, scene, xp=np, room_bonus=0.0):
    """
    Signed distance from the vehicle center to the nearest obstacle surface (pillars, boxes, walls, floor, ceiling). p: (..., 3)
    room_bonus: extra amount added to the distance to walls / floor / ceiling (relaxes the safety requirement near walls during training)
    """
    d = xp.minimum(xp.min(p - scene.lo, axis=-1), xp.min(scene.hi - p, axis=-1)) + room_bonus  # inside the room, distance to the boundary
    if scene.cyl.shape[0] > 0:
        c = scene.cyl
        horiz = xp.sqrt((p[..., None, 0] - c[:, 0]) ** 2 + (p[..., None, 1] - c[:, 1]) ** 2) - c[:, 2]
        vert = xp.maximum(c[:, 3] - p[..., None, 2], p[..., None, 2] - c[:, 4])
        out = xp.sqrt(xp.maximum(horiz, 0.0) ** 2 + xp.maximum(vert, 0.0) ** 2)
        inside = xp.minimum(xp.maximum(horiz, vert), 0.0)
        d = xp.minimum(d, xp.min(out + inside, axis=-1))
    if scene.box.shape[0] > 0:
        b = scene.box
        q = xp.abs(p[..., None, :] - b[:, :3]) - b[:, 3:]
        out = xp.sqrt(xp.sum(xp.maximum(q, 0.0) ** 2, axis=-1))
        inside = xp.minimum(xp.max(q, axis=-1), 0.0)
        d = xp.minimum(d, xp.min(out + inside, axis=-1))
    return d


def double_integrator(phys, a, dt, xp=np, lo=None, hi=None):
    """
    3D double integrator: phys=[p, v], a=acceleration. The speed norm is clipped to V_MAX.
    With lo/hi (room bounds) the position is clipped to the room (as Maze clips the workspace in unicycle_step): otherwise after a violation the vehicle flies out of the room,
    the geodesic lookup is clamped to boundary cells, and going around outside the room above the goal looks "closer", a reward loophole for cutting through walls / leaving the room
    """
    p, v = phys[..., :3], phys[..., 3:6]
    v_new = v + a * dt
    n = xp.linalg.norm(v_new, axis=-1, keepdims=True)
    v_new = v_new * xp.minimum(1.0, Cfg.V_MAX / xp.maximum(n, 1e-6))
    p_new = p + 0.5 * (v + v_new) * dt
    if lo is not None:
        p_new = xp.clip(p_new, lo, hi)
    return xp.concatenate([p_new, v_new], axis=-1)


def start_ok(p, scene, xp=np):
    """Whether a random start is usable: at least robot_radius + START_CLEAR from obstacles / walls, and not inside an until-goal"""
    ok = static_sdf(p, scene, xp) > scene.robot_radius + Cfg.START_CLEAR
    for j in scene.until_idx:
        ok = ok & (goal_sdf(p, j, 0.0, scene, xp) > Cfg.UNTIL_MARGIN + Cfg.START_CLEAR)
    return ok


def is_safe_train(p, scene, xp=np):
    """Safety check in training: distance to pillars > r_safe_train, to walls / floor / ceiling > r_safe_train - WALL_BONUS_TRAIN"""
    return static_sdf(p, scene, xp, Cfg.WALL_BONUS_TRAIN) > scene.r_safe_train


def current_goal(prog, scene, xp=np):
    """Goal index of task index prog; G when prog = n_tasks (all done). Equals the number of completed goals, used for the until constraint"""
    i = prog.astype(np.int32) if xp is not np else int(prog)
    return xp.asarray(scene.task_goal_ext)[i]


def logic_update(aug, next_phys, time_vars, scene, xp=np):
    """
    Update of the logic part of the augmented state (single sample, vmap-able), as update_augmented_state in the examples.
    Returns [tau', p_prev', p', r', chi']
    Current task p has goal k = task_goal[p] and time variable t_k = round(time_vars[k]); t_k comes from the sampling window, so logical completion satisfies the STL time window:
      reach task (F, point constraint, strict time match as in the examples): inside the goal exactly at step tau' = t_k -> r' = 2, p += 1
      dwell task (G_[0,dwell_k], only for goals with dwell): inside the goal continuously from the step after arrival (only the distance to the goal, not the speed),
        r' = 1 while dwelling (being satisfied); still inside at tau' = t_k + dwell_k -> r' = 2, p += 1;
        leaving midway gives r' = 0 and the dwell cannot restart (the task can never be completed, like missing t_k)
      r = 2 is reset in the next step (as cond_reset in the examples); only a dwell task right after arrival goes from r = 2 to 1
    chi also records the until constraint: entering an until-goal too early sets chi to 0 permanently, like a collision.
    moving goals are checked at their position at time tau' (tau' * DT_RL s).
    """
    P = scene.n_tasks
    tau = aug[Cfg.IDX_TAU]
    prog = aug[Cfg.IDX_PROG]
    r = aug[Cfg.IDX_R]
    chi = aug[Cfg.IDX_CHI]
    tau_n = tau + 1.0
    t_n = tau_n * Cfg.DT_RL

    pi = xp.minimum(prog, P - 1).astype(np.int32) if xp is not np else int(min(prog, P - 1))
    ki = xp.asarray(scene.task_goal)[pi]
    is_dwell = xp.asarray(scene.task_dwell)[pi]
    D = xp.asarray(scene.task_dwell_steps)[pi]
    t_k = xp.round(time_vars[ki])
    inside = goal_sdf(next_phys[:3], ki, t_n, scene, xp) <= Cfg.GOAL_GROW_TRAIN   # goal regions enlarged during training
    active = prog < P

    reach_done = xp.logical_not(is_dwell) & (r != 2) & (tau_n == t_k) & inside
    holding = is_dwell & (r >= 1) & inside & (tau_n > t_k) & (tau_n <= t_k + D)
    done = active & (reach_done | (holding & (tau_n == t_k + D)))
    r_n = xp.where(done, 2.0, xp.where(active & holding, 1.0, 0.0))
    prog_n = xp.where(done, prog + 1.0, prog)

    safe = is_safe_train(next_phys[:3], scene, xp) & xp.logical_not(
        until_violated(next_phys[:3], current_goal(prog_n, scene, xp), scene, xp))
    chi_n = chi * safe
    return xp.stack([tau_n, prog, prog_n, r_n, xp.asarray(chi_n, dtype=xp.float32)])


def normalize_obs(aug, time_vars, scene, xp=np):
    """
    Network input (same for actor and critic), as networks.py in maze/ra/overtake_example:
      [physical state / scale, tau / T, p_prev, p, r, chi, t_vars / T]
    the logic state (p_prev, p, r, chi) is fed directly without normalization, as in the examples
    """
    p = aug[..., Cfg.IDX_P] / Cfg.POS_SCALE
    v = aug[..., Cfg.IDX_V] / Cfg.VEL_SCALE
    tau = aug[..., Cfg.IDX_TAU:Cfg.IDX_TAU + 1] / scene.T_steps
    logic = aug[..., Cfg.IDX_P_PREV:Cfg.IDX_CHI + 1]
    t = time_vars / scene.T_steps
    return xp.concatenate([p, v, tau, logic, t], axis=-1)
