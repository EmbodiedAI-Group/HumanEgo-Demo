"""
V2: hand + forearm mask with GroundingDINO (text -> boxes) + SAM2 video propagation.

1. GroundingDINO on the first frames until the arm prompt is detected; the union of its boxes
   prompts a single SAM2 object (hand + forearm).
2. SAM2 video predictor propagates forward (and backward if the first detection is not frame 0).
3. Frames whose mask is empty, does not touch the image border (forearm missing), or whose area
   jumps by more than `mask_area_jump_ratio` get re-detected with GroundingDINO and added as
   extra prompts, then propagation is re-run once.
4. Mask -> all_data/<idx>/mask_arm.png (0/255). Dilation is left to LaMa.

Usage (from the repo root):
    python lerobot2humanego/segment.py --episode apple01
"""

import os
import sys
import glob
import shutil
import argparse
import tempfile

import cv2
import numpy as np
import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.utils_io import load_cfg  # noqa: E402

DEFAULT_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg", "apple.yaml")


class ArmSegmenter:
    def __init__(self, cfg, device: str = "cuda"):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from sam2.build_sam import build_sam2_video_predictor

        self.cfg = cfg
        self.device = device
        self.processor = AutoProcessor.from_pretrained(cfg.dino_model_dir)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(cfg.dino_model_dir).to(device).eval()
        self.predictor = build_sam2_video_predictor(cfg.sam2_config, cfg.sam2_checkpoint, device=device)

    @torch.no_grad()
    def detect(self, img_bgr: np.ndarray) -> np.ndarray:
        """GroundingDINO boxes [N,4] (xyxy, pixels) for the arm prompt."""
        image = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=image, text=self.cfg.arm_prompt, return_tensors="pt").to(self.device)
        outputs = self.dino(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.cfg.box_threshold,
            text_threshold=self.cfg.text_threshold, target_sizes=[image.size[::-1]])[0]
        return res["boxes"].cpu().numpy().reshape(-1, 4)

    @torch.no_grad()
    def propagate(self, jpg_dir: str, n: int, prompts: dict) -> np.ndarray:
        """prompts: frame -> boxes [N,4]. Returns union masks [n,H,W] bool."""
        state = self.predictor.init_state(video_path=jpg_dir)
        # Hand and forearm are one connected region: one SAM2 object, prompted with the union box
        for f, boxes in sorted(prompts.items()):
            box = np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])
            self.predictor.add_new_points_or_box(state, frame_idx=f, obj_id=1, box=box)
        H, W = state["video_height"], state["video_width"]
        masks = np.zeros((n, H, W), dtype=bool)
        start = min(prompts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for reverse in ([False, True] if start > 0 else [False]):
                for f, _, logits in self.predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse):
                    masks[f] |= (logits > 0.0).any(dim=0).squeeze(0).cpu().numpy()
        self.predictor.reset_state(state)
        return masks


def touches_border(m: np.ndarray) -> bool:
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def bad_frames(masks: np.ndarray, jump_ratio: float) -> list:
    area = masks.reshape(len(masks), -1).mean(1)
    bad = []
    for t in range(len(masks)):
        if area[t] == 0 or not touches_border(masks[t]):
            bad.append(t)
        elif t > 0 and area[t - 1] > 0 and abs(area[t] - area[t - 1]) / area[t - 1] > jump_ratio:
            bad.append(t)
    return bad


def segment(episode: str, cfg_path: str = DEFAULT_CFG, hand_valid=None, seg: "ArmSegmenter" = None):
    """`seg`: optional prebuilt ArmSegmenter, reused across episodes in batch runs."""
    os.chdir(REPO)
    cfg = load_cfg(cfg_path)
    all_data = os.path.join(cfg.out_root, episode, "preprocess", "all_data")
    frame_dirs = sorted(d for d in glob.glob(os.path.join(all_data, "*")) if os.path.basename(d).isdigit())
    n = len(frame_dirs)
    imgs = [cv2.imread(os.path.join(d, "rgb.png")) for d in frame_dirs]

    seg = seg or ArmSegmenter(cfg)
    tmp = tempfile.mkdtemp(prefix=f"sam2_{episode}_")
    try:
        for i, im in enumerate(imgs):
            cv2.imwrite(os.path.join(tmp, f"{i:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])

        prompts = {}
        for i in range(n):
            boxes = seg.detect(imgs[i])
            if len(boxes):
                prompts[i] = boxes
                break
        if not prompts:
            raise RuntimeError(f"{episode}: arm prompt not detected in any frame")
        masks = seg.propagate(tmp, n, prompts)

        bad = bad_frames(masks, cfg.mask_area_jump_ratio)
        # A frame without a visible hand (e.g. the hand left the view) is allowed to be empty
        if hand_valid is not None:
            bad = [t for t in bad if hand_valid[t] or masks[t].any()]
        print(f"[segment] {episode}: first prompt at {list(prompts)}, flagged {len(bad)} frames: {bad}")
        if bad:
            for t in bad:
                boxes = seg.detect(imgs[t])
                if len(boxes):
                    prompts[t] = boxes
            masks = seg.propagate(tmp, n, prompts)
            bad = bad_frames(masks, cfg.mask_area_jump_ratio)
            if hand_valid is not None:
                bad = [t for t in bad if hand_valid[t] or masks[t].any()]
            print(f"[segment] {episode}: after re-prompt ({len(prompts)} prompt frames), still flagged: {bad}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for d, m in zip(frame_dirs, masks):
        cv2.imwrite(os.path.join(d, "mask_arm.png"), (m.astype(np.uint8) * 255))
    return masks, bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    args = ap.parse_args()
    segment(args.episode, args.cfg)
