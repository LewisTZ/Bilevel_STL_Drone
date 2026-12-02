"""
Reads env_room.yaml into numeric arrays, and provides geometry and logic functions that work with numpy / jax.numpy.
The xp argument is numpy or jax.numpy, so training (JAX) and deployment (numpy) share the same rules.
"""
import numpy as np
import yaml

from .config import Cfg, SCENE_FILE


class Scene:
    def __init__(self, path=SCENE_FILE, n_obstacles=None, n_moving=None):
        """
        n_obstacles: for curriculum training, load only the first n curriculum obstacles of the yaml; None loads all (real scene).
        obstacles marked fixed: true are not part of the curriculum, are loaded in every stage and do not count towards n
        n_moving: for curriculum training, enable only the first n moving obstacles of the yaml; None = all. Disabled ones are ignored in collision checks
                  (the network never sees moving obstacles, so its input is the same in every stage)
        """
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

        cyl, box = [], []
        for ob in s["obstacles"]:
            if ob["type"] == "cylinder":
                cyl.append([ob["center"][0], ob["center"][1], ob["radius"], ob["z_range"][0], ob["z_range"][1]])
            else:
                box.append(list(ob["center"]) + [v / 2.0 for v in ob["size"]])
        self.cyl = np.array(cyl, dtype=np.float32).reshape(-1, 5)   # cx, cy, r, z0, z1
        self.box = np.array(box, dtype=np.float32).reshape(-1, 6)   # cx, cy, cz, hx, hy, hz

        # moving obstacles (vertical cylinders): move back and forth along the segment path at constant speed, present in every curriculum stage
        dyn = [list(m["path"][0]) + list(m["path"][1]) + [m["speed"], m["radius"]] + list(m["z_range"])
               for m in (s.get("moving_obstacles") or [])]
        self.dyn = np.array(dyn, dtype=np.float32).reshape(-1, 8)   # x0, y0, x1, y1, speed, r, z0, z1
        self.n_dyn = len(self.dyn)
        self.dyn_len = np.linalg.norm(self.dyn[:, 2:4] - self.dyn[:, 0:2], axis=1)   # segment length L
        self.dyn_cycle = 2.0 * self.dyn_len                                            # phase period 2L
        # initial phase (as phase_offset of Maze): fixed if the yaml gives offset, otherwise random per episode (NaN = random)
        self.dyn_offset = np.array([m.get("offset", np.nan) for m in (s.get("moving_obstacles") or [])],
                                   dtype=np.float32)
        self.aug_dim = Cfg.AUG_DIM            # the phases of the moving obstacles are not part of the augmented state, see dyn_s0 in logic_update
        self.n_dyn_active = self.n_dyn if n_moving is None else min(n_moving, self.n_dyn)
        self.dyn_active = np.arange(self.n_dyn) < self.n_dyn_active

        if s.get("landing"):
            raise ValueError("landing in the yaml is no longer supported: add it as the last goal in goals with until: true")
        goals = list(s["goals"])
        self.goal_names =["G%d" % (k + 1) for k in range(len(goals))]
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
        self.windows = np.array([g["time_window"] for g in goals], dtype=np.float32)  # seconds
        self.dwell = float(s["task"]["dwell"])
        if self.dwell > 0:
            raise ValueError("the augmented state of this project is that of the example (reach tasks only, r in {0, 2}); task.dwell > 0 is not supported; "
                             "use RandA for dwelling (dwell as a separate task)")
        self.robot_radius = float(s["task"]["robot_radius"])
        self.r_safe_train = self.robot_radius - Cfg.SAFE_TRAIN_SLACK
        self.n_goals = len(self.goals)

        self._build_geodesic()

        # derived quantities (RL steps)
        self.dwell_steps = int(round(self.dwell / Cfg.DT_RL))
        self.horizon = float(s["task"].get("horizon", self.windows[-1, 1]))   # total task duration (s)
        self.T_steps = int(round(self.horizon / Cfg.DT_RL))
        # task time windows (for the STL check): the dwell must start within [a_k, b_k - dwell] (RL steps)
        self.task_windows_steps = np.stack(
            [self.windows[:, 0] / Cfg.DT_RL, (self.windows[:, 1] - self.dwell) / Cfg.DT_RL], axis=1)
        # sampling windows (for selecting arrival times t_k): sampling_window from the yaml, otherwise the task time window (as SAMPLING_WINDOWS in Maze)
        self.sampling_windows = np.array(
            [g.get("sampling_window", [w[0], w[1] - self.dwell]) for g, w in zip(goals, self.windows)],
            dtype=np.float32)
        self.time_windows_steps = self.sampling_windows / Cfg.DT_RL

    def _build_geodesic(self, res=0.1):
        """
        One 3D geodesic distance field per goal: shortest path from each point to the goal region (sphere/box) around obstacles, 0 inside the region.
        Used for RL reward shaping, the far-field MPPI funnel constraint and the arrival-time feasibility check at deployment.
          Grid res, 26-neighbor Dijkstra (scipy). Not traversable: as is_safe_train (closer than r_safe_train to obstacles; walls / floor / ceiling
          relaxed by WALL_BONUS_TRAIN), obstacles only block within their own height range; until-goals not yet due when heading to Gk (grown by UNTIL_MARGIN)
          are not traversable either. Moving obstacles are ignored. Unreachable cells (inside obstacles etc.) get straight-line distance + GEO_UNREACHABLE,
          so passing through an obstacle is never "shorter" than going around.
          Results are cached in models/geo_cache/ keyed by the scene content (without scipy the cache is read directly; it must be generated once with scipy)
        """
        import hashlib
        import os
        from .config import MODEL_DIR
        key = hashlib.sha1(b"".join(np.ascontiguousarray(np.asarray(v, np.float64)).tobytes() for v in [
            self.lo, self.hi, self.cyl, self.box, self.goals, self.goal_r, self.goal_half, self.goal_is_box,
            self.until_idx, [self.r_safe_train, res, Cfg.UNTIL_MARGIN, Cfg.WALL_BONUS_TRAIN, GEO_UNREACHABLE]])).hexdigest()[:16]
        cache = os.path.join(MODEL_DIR, "geo_cache", "geo3d_%s.npz" % key)
        axes = [np.arange(self.lo[i], self.hi[i] + 1e-6, res) for i in range(3)]
        shape = tuple(len(a) for a in axes)
        if os.path.exists(cache):
            self.geo = np.load(cache)["geo"]
        else:
            self.geo = self._dijkstra_fields(axes, shape, res)
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez_compressed(cache, geo=self.geo)
            except OSError:
                pass
        self.geo_res = res
        self.geo_n = np.array(shape)
        # geodesic length of each leg: start -> G1 region, G1 center -> G2 region, ...
        prev = np.concatenate([self.start[None], self.goals[:-1]])
        self.leg_len = np.array([float(geodesic_dist(prev[k], k, self)) for k in range(len(self.goals))])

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
        sdf_goal = [goal_sdf(P, k, self, np) for k in range(self.n_goals)]
        graphs = {}
        fields = []
        for k in range(self.n_goals):
            block = tuple(j for j in self.until_idx if j > k)      # until-goals not yet due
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
            src = np.where((sdf_goal[k] <= 0.0) & ok_node)[0]
            if len(src) == 0:                                     # region too small or touching obstacles: take the traversable cells closest to the region
                src = np.array([np.argmin(np.where(ok_node, sdf_goal[k], np.inf))])
            dist = dijkstra(g, directed=False, indices=src, min_only=True)
            eu = np.linalg.norm(P - self.goals[k], axis=1)
            fields.append(np.where(np.isfinite(dist), dist, eu + GEO_UNREACHABLE).reshape(shape).astype(np.float32))
        return np.stack(fields)                                   # (G, nx, ny, nz)


GEO_UNREACHABLE = 10.0   # unreachable cells in the geodesic table (inside obstacles etc.) = straight-line distance + this value


def geodesic_dist(p, k, scene, xp=np):
    """3D geodesic distance to the region of goal k (table lookup, 0 inside). p: (..., 3), k: integer (may be traced)"""
    ijk = xp.clip(xp.round((p[..., :3] - scene.lo) / scene.geo_res), 0, scene.geo_n - 1).astype(np.int32)
    return xp.asarray(scene.geo)[k, ijk[..., 0], ijk[..., 1], ijk[..., 2]]


def goal_sdf(p, k, scene, xp=np):
    """Signed distance from the body center to the surface of goal region k (negative inside). Sphere: |p-c| - r; box: box SDF. k may be traced"""
    d = p - xp.asarray(scene.goals)[k]
    sph = xp.linalg.norm(d, axis=-1) - xp.asarray(scene.goal_r)[k]
    q = xp.abs(d) - xp.asarray(scene.goal_half)[k]
    box = xp.linalg.norm(xp.maximum(q, 0.0), axis=-1) + xp.minimum(xp.max(q, axis=-1), 0.0)
    return xp.where(xp.asarray(scene.goal_is_box)[k], box, sph)


def until_violated(p, k, scene, xp=np):
    """Violation of the until constraint: goal Gj was entered while the current goal index k has not reached that until-goal j (k < j). Always False without until-goals"""
    v = xp.zeros(p.shape[:-1], bool)
    for j in scene.until_idx:
        v = xp.logical_or(v, xp.logical_and(k < j, goal_sdf(p, j, scene, xp) <= 0.0))
    return v


def dyn_state(t, s0, scene, xp=np):
    """
    Horizontal positions and velocities of the moving obstacles at task time t (s). s0: (..., M) phases at t=0; t and s0 broadcast.
    Phase s = (s0 + speed*t) mod 2L: from path[0] to path[1] while s < L, then back. Returns (pos (..., M, 2), vel (..., M, 2))
    """
    d = scene.dyn
    L = xp.asarray(scene.dyn_len)
    u = xp.asarray((d[:, 2:4] - d[:, 0:2]) / np.maximum(scene.dyn_len, 1e-6)[:, None])   # unit direction (M, 2)
    s = (s0 + d[:, 4] * t) % (2.0 * L)
    fwd = s < L
    pos = d[:, 0:2] + xp.where(fwd, s, 2.0 * L - s)[..., None] * u
    vel = xp.where(fwd, 1.0, -1.0)[..., None] * d[:, 4, None] * u
    return pos, vel


def dyn_init_phase(u, scene, xp=np):
    """Initial phases s0 per episode: offset if fixed in the yaml, otherwise sampled from u ~ U[0,1) (uniform position, random direction). u: (..., M)"""
    off = xp.asarray(scene.dyn_offset)
    return xp.where(xp.isnan(off), u * xp.asarray(scene.dyn_cycle), xp.nan_to_num(off) % xp.asarray(scene.dyn_cycle))


def dyn_phase_from_obs(pos, vel, t, scene):
    """Infer the phases s0 at t=0 from observed positions / velocities (M, 2) of the moving obstacles (deployment side, numpy)"""
    d = scene.dyn
    u = (d[:, 2:4] - d[:, 0:2]) / np.maximum(scene.dyn_len, 1e-6)[:, None]
    along = np.clip(np.sum((pos - d[:, 0:2]) * u, axis=1), 0.0, scene.dyn_len)
    s = np.where(np.sum(vel * u, axis=1) >= 0.0, along, scene.dyn_cycle - along)
    return (s - d[:, 4] * t) % scene.dyn_cycle


def dyn_cylinders(t, s0, scene):
    """Cylinders of the moving obstacles at time t (M, 5): cx, cy, r, z0, z1 (for plotting and the depth camera)"""
    pos, _ = dyn_state(t, np.asarray(s0), scene, np)
    return np.concatenate([pos, scene.dyn[:, 5:8]], axis=1)


def dyn_sdf(p, t, s0, scene, xp=np):
    """
    Minimum signed distance from the body center to the surface of the (enabled) moving obstacles. p: (..., 3); t: task time, broadcast to p.shape[:-1];
    s0: phases, broadcast to (..., M). Returns 1e3 without moving obstacles
    """
    if scene.n_dyn == 0:
        return xp.full(p.shape[:-1], 1e3)
    pos, _ = dyn_state(xp.asarray(t)[..., None], s0, scene, xp)                    # (..., M, 2)
    d = scene.dyn
    horiz = xp.linalg.norm(p[..., None, :2] - pos, axis=-1) - d[:, 5]
    vert = xp.maximum(d[:, 6] - p[..., None, 2], p[..., None, 2] - d[:, 7])
    out = xp.sqrt(xp.maximum(horiz, 0.0) ** 2 + xp.maximum(vert, 0.0) ** 2)
    d_each = xp.where(xp.asarray(scene.dyn_active), out + xp.minimum(xp.maximum(horiz, vert), 0.0), 1e3)
    return xp.min(d_each, axis=-1)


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


def is_safe_train(p, scene, xp=np):
    """Safety check in training: distance to pillars > r_safe_train, to walls / floor / ceiling > r_safe_train - WALL_BONUS_TRAIN"""
    return static_sdf(p, scene, xp, Cfg.WALL_BONUS_TRAIN) > scene.r_safe_train


def logic_update(aug, next_phys, time_vars, dyn_s0, scene, xp=np):
    """
    Update of the logic part of the augmented state (single sample, vmap-able), as update_augmented_state in the examples.
    Returns [tau', p_prev', p', r', chi']
    Strict time match as in the example: inside goal p exactly at step tau' = round(t_p) -> r' = 2 and p + 1; r = 2 is cleared at the next step.
    t_p comes from the sampling window (a subset of the task time window), so logical completion satisfies the STL time window.
    chi also records the until constraint: entering an until-goal too early sets chi to 0 permanently, like a collision.
    dyn_s0: initial phases of the moving obstacles in this episode (episode parameter, not part of the augmented state); collisions are checked at the positions at time tau'
    """
    G = scene.n_goals
    tau = aug[Cfg.IDX_TAU]
    prog = aug[Cfg.IDX_PROG]
    r = aug[Cfg.IDX_R]
    chi = aug[Cfg.IDX_CHI]
    tau_n = tau + 1.0

    ki = xp.minimum(prog, G - 1).astype(np.int32) if xp is not np else int(min(prog, G - 1))
    t_k = xp.round(time_vars[ki])
    inside = goal_sdf(next_phys[:3], ki, scene, xp) <= Cfg.GOAL_GROW_TRAIN       # goals enlarged during training
    done = (prog < G) & (r != 2) & (tau_n == t_k) & inside
    r_n = xp.where(done, 2.0, 0.0)
    prog_n = xp.where(done, prog + 1.0, prog)

    safe = is_safe_train(next_phys[:3], scene, xp) \
        & (dyn_sdf(next_phys[:3], tau_n * Cfg.DT_RL, dyn_s0, scene, xp) > scene.r_safe_train) \
        & xp.logical_not(until_violated(next_phys[:3], prog_n, scene, xp))
    chi_n = chi * safe
    return xp.stack([tau_n, prog, prog_n, r_n, xp.asarray(chi_n, dtype=xp.float32)])


def normalize_obs(aug, time_vars, scene, xp=np):
    """
    Network input (same for actor and critic), as networks.py in maze/ra/overtake_example:
      [physical state / scale, tau / T, p_prev, p, r, chi, t_vars / T]
    The logic state (p_prev, p, r, chi) enters directly without normalization, as in the example. No information about moving obstacles; avoidance is left to the low-level MPPI
    """
    p = aug[..., Cfg.IDX_P] / Cfg.POS_SCALE
    v = aug[..., Cfg.IDX_V] / Cfg.VEL_SCALE
    tau = aug[..., Cfg.IDX_TAU:Cfg.IDX_TAU + 1] / scene.T_steps
    logic = aug[..., Cfg.IDX_P_PREV:Cfg.IDX_CHI + 1]
    t = time_vars / scene.T_steps
    return xp.concatenate([p, v, tau, logic, t], axis=-1)
