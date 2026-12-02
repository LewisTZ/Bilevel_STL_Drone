"""
Model directory and scene of each curriculum stage, used by the ablation (record_sim_videos.py --ablation).
"""
import glob
import os
import shutil

import yaml

from common.config import Cfg, scene_for_model  # noqa: E402  (record_sim_videos.py puts the task folder on sys.path)


def stage_motion(s):
    """As in RLtrain/train.py: (R, omega) override of the moving goal in stage s (from 0); None = as in the yaml"""
    c = Cfg.CURRICULUM[s]
    return c[1] if len(c) >= 3 else None


def prepare_stage(s, src, out, policy=None):
    """
    Model directory of stage s (from 0): policy.npz = snapshot at the end of the stage (with policy, all stages use the single weight file src/policy);
    scene.yaml = training scene with the moving goal set to the (R, omega) of the stage
    """
    cand = [os.path.join(src, policy)] if policy else sorted(glob.glob(os.path.join(src, "policy_stage%d_*.npz" % (s + 1))))
    if policy and not os.path.exists(cand[0]):
        raise SystemExit("not found: %s" % cand[0])
    if len(cand) != 1:
        raise SystemExit("%s should contain exactly one policy_stage%d_*.npz, found %s (use --policy for a single model)" % (src, s + 1, cand))
    d = os.path.join(out, "stage%d" % (s + 1), "model")
    os.makedirs(d, exist_ok=True)
    shutil.copy(cand[0], os.path.join(d, "policy.npz"))
    shutil.copy(os.path.join(src, "meta.json"), d)
    with open(scene_for_model(src)) as f:
        sc = yaml.safe_load(f)
    m = stage_motion(s)
    if m is not None:
        for g in sc["goals"]:
            if "motion" in g:
                g["motion"]["radius"], g["motion"]["omega"] = float(m[0]), float(m[1])
    scene_file = os.path.join(d, "scene.yaml")
    with open(scene_file, "w") as f:
        yaml.safe_dump(sc, f, allow_unicode=True, sort_keys=False)
    return d, scene_file, os.path.basename(cand[0]), m
