# -*- coding: utf-8 -*-
"""
Success rate of an apple_grasp checkpoint over N random scenes, run like scripts/evaluate.py (README, "Evaluation
protocol"): a process pool with one simulator + policy per worker, Wilson 95 % interval, failure modes.
The controller settings come from configs/apple_grasp_110_kpts20.yaml (the best setting, 57/100 on seed 9002).

    python simulation/scripts/evaluate_apple.py --n 100 --seed 7777 --workers 8 --log apple_eval_dev
    python simulation/scripts/evaluate_apple.py --n 100 --seed 9002 --final --workers 8 --log apple_eval_final

Scenes (one random stream per --seed, so the same --seed gives the same scenes for every checkpoint):
  * the apple sits exactly at the first-frame camera-frame position (x, depth z) of a random training episode
    (data/apple_grasp_110_kpts20), on the sim table
  * box centre x, y within +-2.5 cm of the nominal (configs/apple_grasp_110_kpts20.yaml), yaw within +-10 deg
Seeds follow the serve_bread protocol: 7777 / 8888 are development sets, 9001-9099 only with --final.
Success = the apple rests inside the box after the gripper released it (runner._evaluate_box).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, SIM)

from humanego_sim.env import load_config  # noqa: E402
from humanego_sim.evaluate import evaluate  # noqa: E402
from humanego_sim.stats import check_seed, fmt_rate  # noqa: E402

CFG = os.path.join(SIM, "configs", "apple_grasp_110_kpts20.yaml")
APPLE_R = 0.0415          # apple radius (8.3 cm diameter)


TRAIN_DATA = os.path.join(os.path.dirname(SIM), "data", "apple_grasp_110_kpts20", "ego_stereo")


def train_first_frames(root: str = TRAIN_DATA):
    """Camera-frame centres (x right, y down, z depth) of the apple (obj2) and the box (obj1) on the first frame of
    every training episode, from the converted training_data.json."""
    import glob
    A, B = [], []
    for e in sorted(glob.glob(os.path.join(root, "episode_*"))):
        f = sorted(glob.glob(os.path.join(e, "preprocess", "all_data", "*", "training_data.json")))[0]
        with open(f) as fh:
            d = json.load(fh)
        w2c = np.linalg.inv(np.array(d["metadata"]["c2w"]))
        o = d["entities"]["objects"]
        A.append((w2c @ np.array(o["obj2"]["T_obj_to_world"]))[:3, 3])
        B.append((w2c @ np.array(o["obj1"]["T_obj_to_world"]))[:3, 3])
    if not A:
        raise FileNotFoundError(f"no training episodes under {root}")
    return np.array(A), np.array(B)


def sample_scenes_train(n: int, seed: int, cfg: dict, T_world_in_cam: np.ndarray, root: str = TRAIN_DATA):
    """The apple copies one random training episode's first-frame camera-frame lateral position (x) and depth (z) on
    the sim table (its camera-frame height y follows from the table). The box is placed at the nominal position
    +-2.5 cm, yaw +-10 deg: where the box is in view and in the arm's reach."""
    A, _ = train_first_frames(root)
    rng = np.random.default_rng(seed)
    R, t = T_world_in_cam[:3, :3], T_world_in_cam[:3, 3]
    box0 = np.array(cfg["scene"]["single"]["plate"][:2])

    def world_xy(cx, cz, h):            # solve cam x = cx, cam z = cz for a point at height h above the table
        M = np.array([[R[0, 0], R[0, 1]], [R[2, 0], R[2, 1]]])
        rhs = np.array([cx - t[0] - R[0, 2] * h, cz - t[2] - R[2, 2] * h])
        return np.linalg.solve(M, rhs)

    out = []
    for _ in range(n):
        j = int(rng.integers(len(A)))
        rng.uniform(0.0, 0.0, 4)        # unused draws, kept so a seed gives the same scenes as the reported runs
        bxy = box0 + rng.uniform(-0.025, 0.025, 2)
        yaw = float(rng.uniform(-10, 10))
        ax, ay = world_xy(A[j][0], A[j][2], APPLE_R)
        out.append({"bread_right": [float(ax), float(ay), 0.0], "plate": [float(bxy[0]), float(bxy[1]), yaw],
                    "_train_episode": j})
    return out


def parse_set(sets):
    ov = {}
    for s in sets:
        key, val = s.split("=", 1)
        cur = ov
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = json.loads(val)
    return ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint dir (latest.pt + config.json + dataset_stats.json) or latest.pt; "
                    "default: policy.ckpt of configs/apple_grasp_110_kpts20.yaml (epoch 400)")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", action="append", default=[], help='override, e.g. control.look_ahead_offset=12')
    ap.add_argument("--log", default=None, help="save every episode under simulation/runs/<log>/")
    ap.add_argument("--no-save", action="store_true", help="only write <log>_summary.json, not the episodes")
    ap.add_argument("--final", action="store_true", help="allow the reserved seeds 9001-9099 (final reports only)")
    args = ap.parse_args()
    check_seed([args.seed], args.final)

    if args.ckpt is None:                 # the config's path is relative to the repo root (runner.load_policy)
        ck = os.path.normpath(os.path.join(os.path.dirname(SIM), load_config(CFG)["policy"]["ckpt"]))
    else:
        ck = os.path.abspath(args.ckpt)
    if os.path.isdir(ck):
        ck = os.path.join(ck, "latest.pt")
    # evaluate on a private copy (a running training may rewrite the checkpoint), config + stats beside it
    tmp = tempfile.mkdtemp(prefix="apple_eval_")
    for f in ("config.json", "dataset_stats.json"):
        shutil.copy(os.path.join(os.path.dirname(ck), f), tmp)
    shutil.copy(ck, os.path.join(tmp, "latest.pt"))
    ov = parse_set(args.set)
    ov.setdefault("policy", {})["ckpt"] = os.path.join(tmp, "latest.pt")

    cfg = load_config(CFG, ov)
    from humanego_sim.env import ServeBreadSim
    T_wc = ServeBreadSim(cfg, seed=0, render=False).T_world_in_cam
    scenes = sample_scenes_train(args.n, args.seed, cfg, T_wc)
    log_root = os.path.join(SIM, "runs", args.log) if args.log and not args.no_save else None
    try:
        st = evaluate(ov, n_episodes=args.n, workers=args.workers, seed=args.seed, scenes=scenes,
                      log_root=log_root, cfg_path=CFG)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res = st.pop("results")
    lifted = sum(1 for r in res if "per_side" in r and r["per_side"]["right"]["bread_max_z"] > 0.06)
    print(f"[apple-eval] ckpt={ck} seed={args.seed} n={st['n']} success {fmt_rate(st['n_success'], st['n'])} "
          f"apple lifted {lifted}/{st['n']} failure modes {st['failure_modes']}", flush=True)
    summ = {k: st[k] for k in ("n", "n_success", "success_rate", "failure_modes", "ci", "wall")}
    summ.update(ckpt=ck, seed=args.seed, apple_lifted=lifted, overrides=ov)
    out = os.path.join(SIM, "runs", f"{args.log or 'apple_eval'}_summary.json")
    with open(out, "w") as f:
        json.dump({"summary": summ, "episodes": res}, f, indent=1, default=str)
    print("summary ->", out)


if __name__ == "__main__":
    main()
