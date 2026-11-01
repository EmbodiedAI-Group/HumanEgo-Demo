"""
Full apple -> HumanEgo conversion for one episode:
    convert (A1-A7, V1, V3) -> segment (V2) -> visual (V4 LaMa, V5 VisualKpts) -> check

Usage (from the repo root, flora env):
    python lerobot2humanego/run.py --episode apple01
    python lerobot2humanego/run.py --episode apple02 --skip_frames
"""

import os
import sys
import argparse

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lerobot2humanego.convert import DEFAULT_CFG, convert  # noqa: E402
from lerobot2humanego.segment import segment  # noqa: E402
from lerobot2humanego.visual import render  # noqa: E402
from lerobot2humanego.check import check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--skip_frames", action="store_true", help="reuse existing rgb.png")
    ap.add_argument("--skip_segment", action="store_true", help="reuse existing mask_arm.png")
    args = ap.parse_args()

    sess = convert(args.episode, args.cfg, skip_frames=args.skip_frames)
    if not args.skip_segment:
        valid = np.load(os.path.join(sess, "preprocess", "convert_debug.npz"))["valid"]
        segment(args.episode, args.cfg, hand_valid=valid)
    render(args.episode, args.cfg)
    check(args.episode, args.cfg)


if __name__ == "__main__":
    main()
