"""
Expansion of the task specification: expands the goals (regions) of the yaml into an ordered sequence of visits. Standard library only,
shared by training/deployment (scene.py) and the task manager.

ordinary goal (no every): visited once, STL: F_[a, b-d] G_[0, d] (inside Gk)
GF goal (every: c): visited repeatedly, STL: G_[a, b-c] F_[0, c-d] G_[0, d] (inside Gk)
    i.e. within [a, b] (time_window, default [0, horizon]) every interval of length c contains at least one complete dwell of d seconds in Gk
    (d = dwell, default task.dwell; d = 0 means entering once). Requires c > d and b - a >= c.
    in terms of the visit (dwell start) times v_1 < ... < v_n this is implied by (sufficient condition):
        v_1 <= a + e,  v_{j+1} - v_j <= e,  v_n >= b - c,  all v_j in [a, b - d], with e = c - d
    expanded into n visits (visits, default floor((b - c - a) / e) + 1, a few more than the minimum as a margin); the time window of the j-th visit is
        [max(a, b - c - (n - j) e),  min(a + j e, b - d) + d]
    the upper bound e on the spacing of consecutive visits of the same region is guaranteed by the arrival-time constraints (see the difference-constraint closure in Scene)
Visit order: goals with every must be adjacent in the yaml (one patrol block) and are visited in turn in yaml order (G1, G2, G1, G2, ...;
    a region is skipped once its visits are used up); ordinary goals before the block are visited first, ordinary goals after the block (e.g. a landing zone, may be until) last

The recursive formula (task.formula) currently supports the executable template:
    G_[a,b] F_[0,c] (in(G1) ∧ F_[0,t] in(G2))
it is expanded into G1.1 -> G2.1 -> G1.2 -> G2.2 -> ..., enforcing both the G1 period and the maximum G1->G2 gap.
"""
import copy
import math

GF_KEYS = ("every", "visits")


def _formula_value(value, parameters, what):
    """Read a number in the formula; the strings ``"$t"`` / ``"t"`` are taken from formula_parameters."""
    if isinstance(value, str):
        key = value[1:] if value.startswith("$") else value
        if key not in parameters:
            raise ValueError("formula parameter %s is not defined (set it in task.formula_parameters)" % value)
        value = parameters[key]
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (what, value))


def _formula_interval(node, parameters, what):
    value = node.get("interval")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("%s must have interval: [lower, upper]" % what)
    lo = _formula_value(value[0], parameters, what + " lower bound")
    hi = _formula_value(value[1], parameters, what + " upper bound")
    if lo < 0 or hi < lo:
        raise ValueError("%s: interval [%g, %g] is invalid" % (what, lo, hi))
    return lo, hi


def _formula_op(node):
    if not isinstance(node, dict):
        raise ValueError("every node of task.formula must be a YAML dict")
    op = str(node.get("op", "")).lower()
    return {"g": "always", "global": "always", "always": "always",
            "f": "eventually", "find": "eventually", "eventually": "eventually",
            "in": "in", "and": "and"}.get(op, op)


def _in_goal(node, what):
    if _formula_op(node) != "in" or not isinstance(node.get("goal"), str):
        raise ValueError("%s must look like {op: in, goal: G1}" % what)
    return node["goal"]


def _parse_gf_then_formula(spec):
    """Recognize and compile the only recursive template that can be executed online.

    The supported YAML AST is::

      always_[a,b](eventually_[0,c](in(G1) and eventually_[0,t](in(G2))))

    Its exact STL is ``G_[a,b] F_[0,c] (in(G1) ∧ F_[0,t] in(G2))``.
    Returns None to keep using the goals/every specification; otherwise a dict of validated parameters.

    Formulas that look similar but have no well-defined "next goal" are deliberately rejected. The current RL/MPPI
    controller follows a single goal sequence, and this template compiles exactly into G1.1 -> G2.1 -> ....
    """
    task = spec.get("task", {})
    root = task.get("formula")
    if root is None:
        return None
    params = task.get("formula_parameters", {})
    if not isinstance(params, dict):
        raise ValueError("task.formula_parameters must be a dict")
    if _formula_op(root) != "always":
        raise ValueError("the online executor requires the root of task.formula to be always/G")
    a, b = _formula_interval(root, params, "outermost always")
    outer_arg = root.get("arg")
    if _formula_op(outer_arg) != "eventually":
        raise ValueError("the argument of the outermost always must be eventually/F")
    f_lo, c = _formula_interval(outer_arg, params, "eventually inside G")
    if abs(f_lo) > 1e-9 or c <= 0:
        raise ValueError("the eventually inside G must have interval: [0, c] with c > 0")
    pair = outer_arg.get("arg")
    if _formula_op(pair) != "and" or not isinstance(pair.get("args"), list) or len(pair["args"]) != 2:
        raise ValueError("the argument of the eventually inside G must be in(G1) and F_[0,t] in(G2)")
    first, second = pair["args"]
    g1 = _in_goal(first, "first argument of and")
    if _formula_op(second) != "eventually":
        raise ValueError("the second argument of and must be eventually/F_[0,t] in(G2)")
    t_lo, t_max = _formula_interval(second, params, "eventually of G2")
    if abs(t_lo) > 1e-9 or t_max < 0:
        raise ValueError("the eventually of G2 must have interval: [0, t] with t >= 0")
    g2 = _in_goal(second.get("arg"), "argument of the eventually of G2")
    if g1 == g2:
        raise ValueError("G1 and G2 must be two different goals")
    return dict(a=a, b=b, every=c, within=t_max, first=g1, second=g2)


def _expand_gf_then_formula(spec, f):
    """Compile G F (G1 and F G2) into bounded repeated G1 -> G2 visit pairs."""
    goals = list(spec["goals"])
    labels = {"G%d" % (i + 1): i for i in range(len(goals))}
    if f["first"] not in labels or f["second"] not in labels:
        raise ValueError("goals referenced by the formula must exist; available goals: %s" % ", ".join(labels))
    i1, i2 = labels[f["first"]], labels[f["second"]]
    if (i1, i2) != (0, 1) or len(goals) != 2:
        raise ValueError("the current G(F(G1 and F(G2))) compiler requires goals to contain only G1 and G2 of the formula, in the order G1, G2")
    for i, g in enumerate(goals):
        bad = [k for k in ("every", "visits", "until", "sampling_window") if k in g]
        if bad:
            raise ValueError("in formula mode %s cannot also have %s" % ("G%d" % (i + 1), ", ".join(bad)))
    task = spec.get("task", {})
    d_default = float(task.get("dwell", 0.0))
    d1, d2 = float(goals[i1].get("dwell", d_default)), float(goals[i2].get("dwell", d_default))
    horizon = task.get("horizon")
    # the STL atom in(G2) only has to be observed up to b+c+t; if the YAML also sets a dwell,
    # the executor needs time to complete the last dwell in G2 as well.
    required_horizon = f["b"] + f["every"] + f["within"] + d2
    if horizon is None or float(horizon) < required_horizon - 1e-9:
        raise ValueError("this formula must be observed up to %.3g s (b + c + t + G2 dwell); set task.horizon to at least this value" % required_horizon)

    # one extra visit pair leaves window margin for the time variables and flight control; the same strategy as the former every expansion.
    n = int(math.floor((f["b"] - f["a"]) / f["every"] + 1e-9) + 1)
    visits, g1_visits, relations = [], [], []
    for j in range(1, n + 1):
        # the G1 windows ensure the first visit is no later than a+c and the last one no earlier than b; the upper bound on consecutive spacing comes from the gf constraint.
        lo = max(f["a"], f["b"] - (n - j) * f["every"])
        hi = min(f["a"] + j * f["every"], f["b"] + f["every"])
        v1 = copy.deepcopy(goals[i1])
        v1["_name"], v1["_region"], v1["_gf"] = "%s.%d" % (f["first"], j), i1, 0
        v1["time_window"], v1["dwell"] = [lo, hi + d1], d1
        p = len(visits)
        visits.append(v1); g1_visits.append(p)

        v2 = copy.deepcopy(goals[i2])
        v2["_name"], v2["_region"], v2["_gf"] = "%s.%d" % (f["second"], j), i2, None
        v2["_formula_child"] = True   # G2 is only part of in(G1) ∧ F(in(G2)), no separate F sub-formula
        # this window does not replace the pair relation; it only excludes meaningless too-early / too-late samples.
        v2["time_window"], v2["dwell"] = [lo, min(hi + f["within"] + d2, float(horizon))], d2
        q = len(visits)
        visits.append(v2)
        relations.append(dict(name="%s.%d -> %s.%d" % (f["first"], j, f["second"], j),
                              before=p, after=q, max_gap=f["within"]))
    gf = [dict(name=f["first"], region=i1, visits=g1_visits, a=f["a"], b=f["b"] + f["every"],
               every=f["every"], dwell=0.0, gap=f["every"], pair_goal=relations[0]["after"],
               pair_within=f["within"])]
    return visits, gf, relations


def expand_goals(spec, with_relations=False):
    """
    spec: yaml dict (with goals, task). Returns (visits, gf) by default; with with_relations=True returns
      (visits, gf, relations), where relations are the cross-goal upper time bounds produced by compiling the formula.
      visits: visit sequence, each item a copy of the goal dict with time_window / dwell filled in, plus
              _name (ordinary goal "G3", j-th visit of a GF goal "G1.j"), _region (goal index in the yaml, from 0), _gf (index of its GF region or None)
      gf: list of GF regions, each {name, region, visits: [visit indices], a, b, every, dwell, gap} (seconds, gap = every - dwell)
    """
    formula = _parse_gf_then_formula(spec)
    if formula is not None:
        visits, gf, relations = _expand_gf_then_formula(spec, formula)
        return (visits, gf, relations) if with_relations else (visits, gf)

    goals = list(spec["goals"])
    task = spec.get("task", {})
    d_default = float(task.get("dwell", 0.0))
    horizon = task.get("horizon")
    is_gf = ["every" in g for g in goals]
    gf_idx = [i for i, f in enumerate(is_gf) if f]
    if gf_idx and gf_idx != list(range(gf_idx[0], gf_idx[-1] + 1)):
        raise ValueError("goals with every (GF) must be adjacent in goals: currently %s" % ["G%d" % (i + 1) for i in gf_idx])

    def plain(i):
        v = copy.deepcopy(goals[i])
        for k in GF_KEYS:
            v.pop(k, None)
        v["_name"], v["_region"], v["_gf"] = "G%d" % (i + 1), i, None
        return v

    gf, rounds = [], []
    for r, i in enumerate(gf_idx):
        g = goals[i]
        name = "G%d" % (i + 1)
        for k in ("sampling_window", "until"):
            if k in g:
                raise ValueError("%s: GF goals (every) do not support %s" % (name, k))
        if "time_window" not in g and horizon is None:
            raise ValueError("%s: task.horizon must be given when a GF goal has no time_window" % name)
        a, b = [float(x) for x in g.get("time_window", [0.0, horizon])]
        c, d = float(g["every"]), float(g.get("dwell", d_default))
        e = c - d
        if not (c > d >= 0.0):
            raise ValueError("%s: every (%g s) must be larger than dwell (%g s)" % (name, c, d))
        if b - a < c - 1e-9:
            raise ValueError("%s: time_window [%g, %g] is shorter than every = %g s" % (name, a, b, c))
        if horizon is not None and b > float(horizon) + 1e-9:
            raise ValueError("%s: end of time_window %g exceeds task.horizon = %g" % (name, b, float(horizon)))
        n_min = max(1, math.ceil((b - c - a) / e - 1e-9))
        n = int(g.get("visits", math.floor((b - c - a) / e + 1e-9) + 1))
        if n < n_min:
            raise ValueError("%s: visits = %d is too few, at least %d are needed" % (name, n, n_min))
        wins = []
        for j in range(1, n + 1):
            lo, hi = max(a, b - c - (n - j) * e), min(a + j * e, b - d)
            wins.append([lo, hi + d])
        gf.append(dict(name=name, region=i, visits=[], a=a, b=b, every=c, dwell=d, gap=e))
        rounds.append(wins)

    visits = []
    for i in range(len(goals)):
        if gf_idx and i == gf_idx[0]:
            for j in range(max(len(w) for w in rounds)):           # visit in turn
                for r, i_gf in enumerate(gf_idx):
                    if j >= len(rounds[r]):
                        continue
                    v = plain(i_gf)
                    v["_name"] = "%s.%d" % (gf[r]["name"], j + 1)
                    v["_gf"] = r
                    v["time_window"] = rounds[r][j]
                    v["dwell"] = gf[r]["dwell"]
                    gf[r]["visits"].append(len(visits))
                    visits.append(v)
        elif not is_gf[i]:
            visits.append(plain(i))
    relations = []
    return (visits, gf, relations) if with_relations else (visits, gf)


def gf_gap_violations(starts, gf, tol=1e-9):
    """
    Visit pairs [(p, q), ...] of a GF region whose consecutive dwell starts are more than every - dwell apart (empty means satisfied).
    starts: dwell start time of each visit (s), None if not completed (pairs with an incomplete visit also count as violations)
    """
    bad = []
    for g in gf:
        for p, q in zip(g["visits"][:-1], g["visits"][1:]):
            if starts[p] is None or starts[q] is None or starts[q] - starts[p] > g["gap"] + tol:
                bad.append((p, q))
    return bad


def temporal_relation_violations(starts, relations, tol=1e-9):
    """Check the maximum-gap constraints ``before -> after`` produced by compiling the formula.

    ``starts`` are the dwell start times of the visits. A relation is violated if either end is incomplete or after is later than before by more than
    ``max_gap``. Returns the list of violated relation dicts.
    """
    return [r for r in relations
            if starts[r["before"]] is None or starts[r["after"]] is None
            or starts[r["after"]] - starts[r["before"]] > r["max_gap"] + tol]
