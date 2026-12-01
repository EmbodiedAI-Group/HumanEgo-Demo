"""
Re-render the object keypoints of an already converted dataset (cfg.share_frames_from) with a different cfg.kpts_source,
into a separate out_root. The expensive per-frame images (rgb.png, mask_arm.png, rgb_WoArm.png) are symlinked, the JSONs
are regenerated (convert --skip_frames), and VisualKpts re-draws rgb_WArmObjKpts.png / rgb_WoArm_WArmObjKpts.png.

Usage (repo root, flora env, PYTHONPATH=$PWD):
    python lerobot2humanego/rekpts.py --cfg lerobot2humanego/cfg/apple_grasp_110_kpts20.yaml [--episodes episode_000000 ...]
"""
import os
import sys
import glob
import argparse
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.utils_io import load_cfg  # noqa: E402
from lerobot2humanego.convert import convert, list_episodes  # noqa: E402
from lerobot2humanego.visual import render  # noqa: E402

SHARED = ("rgb.png", "mask_arm.png", "rgb_WoArm.png")


def run_episode(episode: str, cfg_path: str, cfg) -> None:
    os.chdir(REPO)
    sess = convert(episode, cfg_path, skip_frames=True)
    src = os.path.abspath(os.path.join(cfg.share_frames_from, episode, "preprocess", "all_data"))
    for d in sorted(glob.glob(os.path.join(sess, "preprocess", "all_data", "*"))):
        for n in SHARED:
            link, target = os.path.join(d, n), os.path.join(src, os.path.basename(d), n)
            if os.path.lexists(link):
                os.remove(link)
            if os.path.exists(target):
                os.symlink(target, link)
    render(episode, cfg_path, skip_lama=True)
    open(os.path.join(sess, ".rekpts_done"), "w").write("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--episodes", nargs="*", default=None)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    eps = a.episodes or list_episodes(cfg.src_root, cfg.get("src_layout", "per_episode_dirs"))
    failed = []
    for i, e in enumerate(eps, 1):
        if os.path.exists(os.path.join(cfg.out_root, e, ".rekpts_done")) and not a.redo:
            continue
        print(f"===== [{i}/{len(eps)}] {e} =====", flush=True)
        try:
            run_episode(e, a.cfg, cfg)
        except Exception:
            traceback.print_exc()
            failed.append(e)
    print("failed:", failed, flush=True)
