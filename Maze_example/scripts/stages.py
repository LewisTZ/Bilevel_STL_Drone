"""
Model directory and scene of each curriculum stage, used by the ablation (record_sim_videos.py --ablation).
"""
import glob
import os
import shutil

import yaml

from common.config import Cfg, scene_for_model  # noqa: E402  (record_sim_videos.py puts the task folder on sys.path)


def prepare_stage(s, src, out):
    """
    Model directory of stage s (from 0): policy.npz = snapshot at the end of the stage; scene.yaml = training scene with only the first n moving obstacles
    (as in training with Scene(n_moving=n): disabled moving obstacles are ignored in collision checks, and the network never sees them)
    Returns (model directory, scene dict, scene file, snapshot file name, n)
    """
    cand = sorted(glob.glob(os.path.join(src, "policy_stage%d_*.npz" % (s + 1))))
    if len(cand) != 1:
        raise SystemExit("%s should contain exactly one policy_stage%d_*.npz, found %s" % (src, s + 1, cand))
    d = os.path.join(out, "stage%d" % (s + 1), "model")
    os.makedirs(d, exist_ok=True)
    shutil.copy(cand[0], os.path.join(d, "policy.npz"))
    shutil.copy(os.path.join(src, "meta.json"), d)
    with open(scene_for_model(src)) as f:
        sc = yaml.safe_load(f)
    n = Cfg.CURRICULUM[s][1]
    sc["moving_obstacles"] = (sc.get("moving_obstacles") or [])[:n]
    scene_file = os.path.join(d, "scene.yaml")
    with open(scene_file, "w") as f:
        yaml.safe_dump(sc, f, allow_unicode=True, sort_keys=False)
    return d, sc, scene_file, os.path.basename(cand[0]), len(sc["moving_obstacles"])
