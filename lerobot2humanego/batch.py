"""
Batch conversion of every episode in a source dataset, with resume, per-episode error isolation,
a QC summary and QC-based exclusion.

Per episode: convert -> segment -> visual (LaMa + VisualKpts) -> check, then a `.done` marker.
Models (GroundingDINO + SAM2, LaMa) are loaded once and reused.

After all episodes:
    <qc_root>/summary.csv, summary.json   one row per episode: numbers, flags, exclusion reason
    <qc_root>/contact_sheet.jpg           middle-frame training image of every episode
    excluded sessions are moved from <out_root>/ to <excluded_root>/ (not deleted)

Usage (from the repo root, flora env):
    python lerobot2humanego/batch.py --cfg lerobot2humanego/cfg/apple_grasp.yaml
    python lerobot2humanego/batch.py --cfg ... --episodes episode_000000 episode_000013
    python lerobot2humanego/batch.py --cfg ... --summary_only     # rebuild summary / exclusion
"""

import os
import sys
import csv
import json
import time
import shutil
import argparse
import traceback

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.utils_io import load_cfg  # noqa: E402
from lerobot2humanego.convert import convert, list_episodes  # noqa: E402
from lerobot2humanego.check import check  # noqa: E402

DEFAULT_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg", "apple_grasp.yaml")


def _session_dir(cfg, episode: str) -> str:
    for root in (cfg.out_root, cfg.excluded_root):
        d = os.path.join(root, episode)
        if os.path.isdir(d):
            return d
    return os.path.join(cfg.out_root, episode)


def run_episode(episode: str, cfg_path: str, cfg, models: dict) -> dict:
    from lerobot2humanego.segment import ArmSegmenter, segment
    from lerobot2humanego.visual import make_lama, render

    t0 = time.time()
    sess = convert(episode, cfg_path)
    dbg = np.load(os.path.join(sess, "preprocess", "convert_debug.npz"))
    if int(dbg["valid"].sum()) == 0:
        # No hand at all: nothing to segment, the dataloader cannot draw samples from it
        status = {"stage": "convert_only", "reason": "no_hand_frames"}
    else:
        if "seg" not in models:
            models["seg"] = ArmSegmenter(cfg)
        if "lama" not in models:
            models["lama"] = make_lama(cfg)
        _, still_bad = segment(episode, cfg_path, hand_valid=dbg["valid"], seg=models["seg"])
        render(episode, cfg_path, lama=models["lama"])
        status = {"stage": "full", "mask_still_flagged": [int(dbg["frame_idx"][t]) for t in still_bad]}
    T = len(dbg["frame_idx"])
    frames = sorted({int(dbg["frame_idx"][i]) for i in (0, T // 3, (2 * T) // 3, T - 1)})
    check(episode, cfg_path, frames=frames)
    status["seconds"] = round(time.time() - t0, 1)
    return status


def qc_row(episode: str, cfg, status: dict, error: str = None) -> dict:
    if not status:  # not run yet: neither kept nor excluded
        return {"episode": episode, "status": "pending", "error": None, "exclude": "", "flags": ""}
    row = {"episode": episode, "status": "error" if error else status.get("stage"), "error": error}
    rep_path = os.path.join(cfg.qc_root, episode, "report.json")
    rep = json.load(open(rep_path)) if (not error and os.path.exists(rep_path)) else {}
    meta_path = os.path.join(_session_dir(cfg, episode), "preprocess", "session_meta.json")
    meta = json.load(open(meta_path)) if (not error and os.path.exists(meta_path)) else {}

    anchor = cfg.anchor_key
    other = [k for k in cfg.objects if k != anchor]
    row.update({
        "n_frames": rep.get("n_frames"),
        "hand_frames": rep.get("hand_valid"),
        "grasp_edges": json.dumps(rep.get("grasp_edges")),
        "latched": json.dumps([e["frame"] for e in meta.get("latch_events", []) if e.get("latched")]),
        "finished_start": meta.get("finished_start"),
        "mano_in_box": rep.get("mano_in_detector_box"),
        "hand_rot_step_max_deg": (rep.get("hand_rot_step_deg") or {}).get("max"),
        "mask_not_touching_border": len(rep.get("mask_not_touching_border", [])),
        "mask_empty": len(rep.get("mask_empty", [])),
        "mask_still_flagged": len(status.get("mask_still_flagged", [])),
        "anchor_uv_min": json.dumps(np.round((rep.get("anchor_uv") or {}).get("min", []), 3).tolist()),
        "anchor_uv_max": json.dumps(np.round((rep.get("anchor_uv") or {}).get("max", []), 3).tolist()),
        "seconds": status.get("seconds"),
    })
    for k in cfg.objects:
        row[f"{k}_missing_frames"] = rep.get(f"{k}_missing_delivered_frames")
        row[f"{k}_rot_step_max_deg"] = rep.get(f"{k}_token_rot_step_deg_max")
        row[f"{k}_dims_cm"] = json.dumps(np.round(np.array(rep.get(f"{k}_dims_m", [])) * 100, 1).tolist())
    for k in other:
        row[f"{k}_travel_m"] = rep.get(f"{k}_delivered_travel_m")
        row[f"{k}_latched_vs_delivered_med_m"] = (rep.get(f"{k}_latched_vs_delivered_m") or {}).get("median")

    # --- exclusion (training must not see these) ---
    exclude = []
    if error:
        exclude.append("conversion_error")
    elif (rep.get("hand_valid") or 0) < cfg.qc_min_hand_frames:
        exclude.append(f"hand_frames<{cfg.qc_min_hand_frames}")
    # --- flags (kept, listed for manual review) ---
    flags = []
    if not error:
        lo, hi = cfg.qc_box_longest_side_m
        dims = rep.get(f"{anchor}_dims_m")
        if dims and not (lo <= max(dims) <= hi):
            flags.append("anchor_box_size")
        if any((rep.get(f"{k}_missing_delivered_frames") or 0) > 0 for k in cfg.objects):
            flags.append("object_pose_filled")
        if row["mano_in_box"] is not None and row["mano_in_box"] < cfg.qc_min_mano_in_box:
            flags.append("mano_outside_detector_box")
        if any((rep.get(f"{k}_token_rot_step_deg_max") or 0) > cfg.qc_max_obj_rot_step_deg for k in cfg.objects):
            flags.append("object_rotation_jump")
        if row["mask_still_flagged"]:
            flags.append("arm_mask")
        if status.get("stage") == "full" and not json.loads(row["latched"]):
            flags.append("no_latch")
    row["exclude"] = ";".join(exclude)
    row["flags"] = ";".join(flags)
    return row


def contact_sheet(cfg, rows: list, cols: int = 10, w: int = 192, h: int = 144) -> None:
    tiles = []
    for r in rows:
        d = os.path.join(_session_dir(cfg, r["episode"]), "preprocess", "all_data")
        tile = np.zeros((h, w, 3), np.uint8)
        if os.path.isdir(d):
            fr = sorted(x for x in os.listdir(d) if x.isdigit())
            p = os.path.join(d, fr[len(fr) // 2], "rgb_WoArm_WArmObjKpts.png") if fr else ""
            if os.path.exists(p):
                tile = cv2.resize(cv2.imread(p), (w, h))
        col = (0, 0, 255) if r["exclude"] else ((0, 200, 255) if r["flags"] else (0, 255, 0))
        cv2.rectangle(tile, (0, 0), (w - 1, h - 1), col, 3)
        cv2.putText(tile, r["episode"].split("_")[-1][-3:], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros((h, w, 3), np.uint8))
    grid = cv2.vconcat([cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(cfg.qc_root, "contact_sheet.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def summarize(cfg, episodes: list, statuses: dict) -> list:
    rows = [qc_row(e, cfg, statuses.get(e, {}), statuses.get(e, {}).get("error")) for e in episodes]
    os.makedirs(cfg.qc_root, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(cfg.qc_root, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    # move excluded sessions out of the training search path (and back if no longer excluded)
    os.makedirs(cfg.excluded_root, exist_ok=True)
    for r in rows:
        src, dst = os.path.join(cfg.out_root, r["episode"]), os.path.join(cfg.excluded_root, r["episode"])
        if r["exclude"] and os.path.isdir(src):
            shutil.move(src, dst)
        elif not r["exclude"] and os.path.isdir(dst):
            shutil.move(dst, src)

    kept = [r for r in rows if not r["exclude"] and r["status"] != "pending"]
    summary = {
        "episodes": len(rows),
        "pending": [r["episode"] for r in rows if r["status"] == "pending"],
        "kept": len(kept),
        "excluded": {r["episode"]: r["exclude"] for r in rows if r["exclude"]},
        "flagged": {r["episode"]: r["flags"] for r in kept if r["flags"]},
        "kept_frames": int(sum(r["n_frames"] or 0 for r in kept)),
        "kept_hand_frames": int(sum(r["hand_frames"] or 0 for r in kept)),
        "eval_session": kept[0]["episode"] if kept else None,
        "out_root": cfg.out_root, "excluded_root": cfg.excluded_root,
        "object_pose_source": cfg.get("object_pose_source", "latch"),
    }
    with open(os.path.join(cfg.qc_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    contact_sheet(cfg, rows)
    print(json.dumps({k: (v if k != "pending" else len(v)) for k, v in summary.items() if k != "flagged"}, indent=2))
    print(f"flagged: {len(summary['flagged'])} episodes")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--episodes", nargs="*", default=None, help="subset (default: all)")
    ap.add_argument("--redo", action="store_true", help="ignore .done markers")
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()

    os.chdir(REPO)
    cfg = load_cfg(args.cfg)
    all_eps = list_episodes(cfg.src_root, cfg.get("src_layout", "per_episode_dirs"))
    todo = args.episodes or all_eps
    status_path = os.path.join(cfg.qc_root, "batch_status.json")
    os.makedirs(cfg.qc_root, exist_ok=True)
    statuses = json.load(open(status_path)) if os.path.exists(status_path) else {}

    if not args.summary_only:
        models = {}
        for i, ep in enumerate(todo):
            done = os.path.join(_session_dir(cfg, ep), ".done")
            if os.path.exists(done) and not args.redo and ep in statuses and "error" not in statuses[ep]:
                continue
            # an excluded session from a previous summary is re-converted in place under out_root
            old = os.path.join(cfg.excluded_root, ep)
            if os.path.isdir(old):
                shutil.move(old, os.path.join(cfg.out_root, ep))
            print(f"\n===== [{i + 1}/{len(todo)}] {ep} =====", flush=True)
            try:
                statuses[ep] = run_episode(ep, args.cfg, cfg, models)
                open(os.path.join(cfg.out_root, ep, ".done"), "w").write(json.dumps(statuses[ep]))
            except Exception as e:  # keep going; the episode is excluded in the summary
                statuses[ep] = {"error": f"{type(e).__name__}: {e}"}
                traceback.print_exc()
            with open(status_path, "w") as f:
                json.dump(statuses, f, indent=2)

    summarize(cfg, all_eps, statuses)


if __name__ == "__main__":
    main()
