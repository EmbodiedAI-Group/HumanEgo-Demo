"""
V4 + V5: LaMa hand removal and VisualKpts rendering.

Inputs per frame (written by convert.py / segment.py):
    rgb.png, mask_arm.png, aria_cam_rgb.json, aria_hands.json
    ../../cotracker_results.json      (V3: projected 3D bbox corners)
Outputs per frame:
    rgb_WoArm.png                      LaMa with the repo's Lama.yaml (dilation, input size)
    rgb_WArmObjKpts.png, rgb_WoArm_WArmObjKpts.png   VisualKpts (unchanged repo code)

Usage (from the repo root):
    python lerobot2humanego/visual.py --episode apple01
"""

import os
import sys
import glob
import argparse

import cv2
from tqdm import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.utils_io import load_cfg  # noqa: E402

DEFAULT_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg", "apple.yaml")


def make_lama(cfg):
    """LamaEngine from the repo, loading the local ONNX file instead of downloading it."""
    import torch  # noqa: F401  (loads the CUDA 12 / cuDNN 9 libs that onnxruntime-gpu uses)
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    import preprocess.Lama as lama_mod
    local = os.path.abspath(cfg.lama_onnx)
    lama_mod.hf_hub_download = lambda **kwargs: local
    return lama_mod.LamaEngine(cfg.lama_cfg)


def render(episode: str, cfg_path: str = DEFAULT_CFG, skip_lama: bool = False, lama=None):
    """`lama`: optional prebuilt LamaEngine, reused across episodes in batch runs."""
    os.chdir(REPO)
    cfg = load_cfg(cfg_path)
    sess_dir = os.path.join(cfg.out_root, episode)
    frame_dirs = sorted(d for d in glob.glob(os.path.join(sess_dir, "preprocess", "all_data", "*"))
                        if os.path.basename(d).isdigit())

    if not skip_lama:
        lama = lama or make_lama(cfg)
        for d in tqdm(frame_dirs, desc=f"LaMa {episode}"):
            img = cv2.imread(os.path.join(d, "rgb.png"))
            mask = cv2.imread(os.path.join(d, "mask_arm.png"), cv2.IMREAD_GRAYSCALE)
            out = lama.inpaint(img, mask) if mask is not None and mask.any() else img
            cv2.imwrite(os.path.join(d, "rgb_WoArm.png"), out)

    from preprocess.VisualKpts import VisualKptsEngine
    vk = VisualKptsEngine()
    image_paths = [os.path.join(d, "rgb.png") for d in frame_dirs]
    for i, p in enumerate(tqdm(image_paths, desc=f"VisualKpts {episode}")):
        vk.process(p, cfg.visualkpts_cfg, i, image_paths, sess_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--skip_lama", action="store_true")
    args = ap.parse_args()
    render(args.episode, args.cfg, args.skip_lama)
