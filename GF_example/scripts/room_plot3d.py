"""
3D plotting tools for the room scene (shared by trajectory plots, Python simulation and training results)
compatible with matplotlib 3.1 to 3.10
"""
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers the 3d projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

GOAL_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:cyan", "tab:brown", "tab:olive"]   # red is reserved for until-goals


def arrays_from_yaml(scene):
    """
    Convert the dict of env_room.yaml into arrays for plotting. GF goals (every) are expanded into several visits by common/task_spec.py
    (indices consistent with target_goal recorded by the task manager), fields as in arrays_from_scene
    """
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from common.task_spec import expand_goals    # standard library only
    room = scene["room"]
    lo = np.array([room["x"][0], room["y"][0], room["z"][0]], float)
    hi = np.array([room["x"][1], room["y"][1], room["z"][1]], float)
    cyl, box = [], []
    for ob in scene["obstacles"]:
        if ob["type"] == "cylinder":
            cyl.append([ob["center"][0], ob["center"][1], ob["radius"], ob["z_range"][0], ob["z_range"][1]])
        else:
            box.append(list(ob["center"]) + [v / 2.0 for v in ob["size"]])
    goals, _ = expand_goals(scene)
    names = [g["_name"] for g in goals]
    region = np.array([g["_region"] for g in goals])
    return dict(goal_cidx=region, goal_first=np.array([k == 0 or region[k] not in region[:k] for k in range(len(goals))]),
                goal_label=["G%d" % (r + 1) for r in region],
                lo=lo, hi=hi, cyl=np.array(cyl).reshape(-1, 5), box=np.array(box).reshape(-1, 6),
                goals=np.array([g["center"] for g in goals], float),
                goal_r=np.array([g.get("radius", 0.0) for g in goals], float),
                goal_half=np.array([[v / 2.0 for v in g["size"]] if "size" in g else [0.0] * 3 for g in goals],
                                   float).reshape(-1, 3),
                goal_is_box=np.array(["size" in g for g in goals]), goal_names=names,
                goal_until=np.array([bool(g.get("until", False)) and i > 0 for i, g in enumerate(goals)]),
                goal_orbit=np.array([[g["motion"]["radius"], g["motion"]["omega"], g["motion"].get("phase", 0.0)]
                                     if "motion" in g else [0.0] * 3 for g in goals], float).reshape(-1, 3),
                start=np.array(scene["start"], float))


def arrays_from_scene(sc):
    """
    Scene object of common/scene.py. The visits of a GF goal (G1.1, G1.2, ...) are the same region:
    colored by region (goal_cidx), only the first visit is drawn in the scene (goal_first), labeled with the region name (goal_label)
    """
    region = getattr(sc, "goal_region", np.arange(sc.n_goals))
    first = np.array([k == 0 or region[k] not in region[:k] for k in range(sc.n_goals)])
    label = ["G%d" % (r + 1) for r in region] if hasattr(sc, "goal_region") else list(sc.goal_names)
    return dict(lo=sc.lo, hi=sc.hi, cyl=sc.cyl, box=sc.box, goals=sc.goals, goal_r=sc.goal_r,
                goal_half=sc.goal_half, goal_is_box=sc.goal_is_box, goal_names=sc.goal_names,
                goal_until=sc.goal_until, goal_orbit=sc.goal_orbit, start=sc.start,
                goal_cidx=np.asarray(region), goal_first=first, goal_label=label)


def goal_moving(s, i):
    return s["goal_orbit"][i][0] > 0


def goal_center_at(s, i, t):
    """Center of goal i at time t (moving goals circle horizontally around center, as scene.goal_center)"""
    R, w, ph = s["goal_orbit"][i]
    return np.asarray(s["goals"][i], float) + R * np.array([np.cos(w * t + ph), np.sin(w * t + ph), 0.0])


def orbit_xy(s, i, n=120):
    """Orbit (horizontal circle) of a moving goal's center, returns (xs, ys)"""
    th = np.linspace(0, 2 * np.pi, n)
    R = s["goal_orbit"][i][0]
    return s["goals"][i][0] + R * np.cos(th), s["goals"][i][1] + R * np.sin(th)


def draw_cylinder(ax, cx, cy, r, z0, z1, color="purple", alpha=0.45):
    """Draw the side surface of a vertical cylinder, returns the artist (removed and redrawn every frame in videos)"""
    T, Z = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.array([z0, z1]))
    return ax.plot_surface(cx + r * np.cos(T), cy + r * np.sin(T), Z, color=color, alpha=alpha, linewidth=0)


def goal_color(s, i):
    """until-goals (must not be entered before they are due) in red, others colored by index (visits of a GF region share the region's color)"""
    c = int(s["goal_cidx"][i]) if "goal_cidx" in s else i
    return "tab:red" if s["goal_until"][i] else GOAL_COLORS[c % len(GOAL_COLORS)]


def goal_label(s, i):
    """Goal name shown in the scene: GF goals show the region name (G1), not the visit number"""
    return s["goal_label"][i] if "goal_label" in s else s["goal_names"][i]


def goal_outline_xy(s, i, n=60, t=None):
    """Horizontal outline of goal i (sphere: circle; box: rectangle), returns a closed curve (xs, ys). Moving goals need time t, otherwise drawn at the orbit center"""
    g = s["goals"][i] if t is None else goal_center_at(s, i, t)
    if s["goal_is_box"][i]:
        hx, hy = s["goal_half"][i][:2]
        return g[0] + np.array([-hx, hx, hx, -hx, -hx]), g[1] + np.array([-hy, -hy, hy, hy, -hy])
    th = np.linspace(0, 2 * np.pi, n)
    r = s["goal_r"][i]
    return g[0] + r * np.cos(th), g[1] + r * np.sin(th)


def box_faces(c, h):
    x0, x1, y0, y1, z0, z1 = c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1], c[2] - h[2], c[2] + h[2]
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    return [[v[i] for i in f] for f in [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                                        [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]]


def draw_goal_ball(ax, s, i, center, lo_z):
    """
    Draw spherical goal i at center: semi-transparent sphere + vertical line to the floor + name label (static and moving goals look the same).
    Returns the list of artists drawn (removed and redrawn every frame for moving goals)
    """
    c, r, g = goal_color(s, i), s["goal_r"][i], center
    if hasattr(ax, "set_box_aspect"):
        u, w = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, np.pi, 10))
        ball = ax.plot_surface(g[0] + r * np.cos(u) * np.sin(w), g[1] + r * np.sin(u) * np.sin(w),
                               g[2] + r * np.cos(w), color=c, alpha=0.5, linewidth=0)
    else:   # old matplotlib cannot use equal aspect ratios and would flatten the sphere, use a circle marker instead
        ball = ax.scatter(*g, s=160, color=c, alpha=0.6, depthshade=False)
    line, = ax.plot([g[0], g[0]], [g[1], g[1]], [lo_z, g[2]], color=c, ls=":", lw=1)   # vertical line marks the height
    text = ax.text(g[0], g[1], g[2] + r + 0.12, "%s (z=%.1f)" % (goal_label(s, i), g[2]), color=c, fontsize=9,
                   ha="center")
    return [ball, line, text]


def draw_scene(ax, s, moving="orbit"):
    """
    Room outline, pillars, boxes, goal regions (sphere or box, until-goals in red), start.
    moving goals: moving="orbit" draws the orbit (dashed) and labels name and angular velocity at the center (static plots);
              moving="dynamic" draws only the orbit; the goal itself is drawn by the caller at each time with draw_goal_ball (animation)
    """
    lo, hi = s["lo"], s["hi"]
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    for a in range(8):
        for b in range(a + 1, 8):
            if np.sum(corners[a] != corners[b]) == 1:
                ax.plot(*zip(corners[a], corners[b]), color="gray", lw=0.8, ls="--")

    th = np.linspace(0, 2 * np.pi, 30)
    for cx, cy, r, z0, z1 in s["cyl"]:
        zz = np.array([z0, z1])
        T, Z = np.meshgrid(th, zz)
        ax.plot_surface(cx + r * np.cos(T), cy + r * np.sin(T), Z, color="dimgray", alpha=0.45, linewidth=0)

    for b in s["box"]:
        ax.add_collection3d(Poly3DCollection(box_faces(b[:3], b[3:]), facecolor="dimgray", alpha=0.35))

    u, w = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, np.pi, 10))
    for i, (g, r) in enumerate(zip(s["goals"], s["goal_r"])):
        if "goal_first" in s and not s["goal_first"][i]:     # later visits of a GF goal are the same region as the first
            continue
        c = goal_color(s, i)
        if goal_moving(s, i):         # moving goal: draw the circular orbit of the center (dashed), label the angular velocity
            xs, ys = orbit_xy(s, i)
            ax.plot(xs, ys, np.full_like(xs, g[2]), color=c, ls="--", lw=1.5)
            if moving == "dynamic":
                continue
            ax.plot([g[0], g[0]], [g[1], g[1]], [lo[2], g[2]], color=c, ls=":", lw=1)
            ax.text(g[0], g[1], g[2] + r + 0.12, "%s (z=%.1f, %.2f rad/s)" % (goal_label(s, i), g[2],
                                                                           s["goal_orbit"][i][1]),
                    color=c, fontsize=9, ha="center")
            continue
        if not s["goal_is_box"][i]:
            draw_goal_ball(ax, s, i, g, lo[2])
            continue
        h = s["goal_half"][i]
        ax.add_collection3d(Poly3DCollection(box_faces(g, h), facecolor=c, edgecolor=c, alpha=0.25))
        ax.plot([g[0], g[0]], [g[1], g[1]], [lo[2], g[2]], color=c, ls=":", lw=1)   # vertical line marks the height
        ax.text(g[0], g[1], g[2] + h[2] + 0.12, "%s (z=%.1f)" % (goal_label(s, i), g[2]), color=c, fontsize=9,
                ha="center")
    ax.scatter(*s["start"], marker="^", color="k", s=50)
    ax.text(s["start"][0], s["start"][1], s["start"][2] + 0.15, "start", fontsize=9)


def draw_traj(ax, P, seg=None, lo_z=0.0, label_prefix="-> G", lw=2.0, s=None):
    """P: (T, 3); seg: goal index (from 1) of each point, segments colored accordingly; a gray projection is drawn on the floor as well.
    With the scene s, segments are labeled by goal name (G1.., L) and colored like the goal"""
    ax.plot(P[:, 0], P[:, 1], np.full(len(P), lo_z), color="silver", lw=1)
    if seg is None:
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color="k", lw=lw, label="trajectory")
        return
    for k in np.unique(seg):
        m = seg == k
        idx = np.where(m)[0]
        idx = np.append(idx, min(idx[-1] + 1, len(P) - 1))      # connect consecutive segments
        if s is not None and int(k) <= len(s["goal_names"]):
            c, label = goal_color(s, int(k) - 1), "-> " + s["goal_names"][int(k) - 1]
        else:
            c, label = GOAL_COLORS[(int(k) - 1) % len(GOAL_COLORS)], "%s%d" % (label_prefix, k)
        ax.plot(P[idx, 0], P[idx, 1], P[idx, 2], color=c, lw=lw, label=label)


def finish(ax, s, title="", elev=28, azim=-60):
    lo, hi = s["lo"], s["hi"]
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    if hasattr(ax, "set_box_aspect"):                       # matplotlib >= 3.3
        ax.set_box_aspect(hi - lo)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.view_init(elev=elev, azim=azim)
    if title:
        ax.set_title(title)
