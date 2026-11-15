"""
Numeric checks + visualizations for a converted apple session.

Outputs to <qc_root>/<episode>/:
    report.json            numbers for each acceptance item
    timeline.png           fingertip distance / grasp / latch / finished / mask area
    overlay_<idx>.jpg      rgb.png with MANO joints, hand frame axes, bbox corners, anchor_uv
    rendered_<idx>.jpg     rgb | mask_arm | rgb_WoArm | rgb_WoArm_WArmObjKpts (if present)

Usage (from the repo root):
    python lerobot2humanego/check.py --episode apple01
"""

import os
import sys
import json
import argparse

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.utils_io import load_cfg  # noqa: E402
from lerobot2humanego.convert import DEFAULT_CFG, project  # noqa: E402


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _anchor_uv(T_anc_w: np.ndarray, c2w: np.ndarray, K: np.ndarray):
    """Same formula as FlowMatchingDataloader.__getitem__ (orig_w = 2*cx, orig_h = 2*cy)."""
    pc = np.linalg.inv(c2w) @ np.append(T_anc_w[:3, 3], 1.0)
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]
    v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    return u / (2 * K[0, 2]), v / (2 * K[1, 2]), u, v


def _token_key(dbg: dict, k: str) -> str:
    """Pose used for the object token (convert_debug.npz from before `_T_token` only has `_T_latched`)."""
    return f"{k}_T_token" if f"{k}_T_token" in dbg else f"{k}_T_latched"


def _mano_in_detector_box(dbg: dict, hand_index: int, margin: float = 20.0):
    """Fraction of MANO joints (cam0, projected with the source K + distortion) inside the delivered
    cam0 detector box. Catches mirrored images and wrong intrinsics. None if no boxes were delivered."""
    if "det_bbox_src" not in dbg:
        return None
    hits = []
    for t in np.where(dbg["valid"] & ~np.isnan(dbg["det_bbox_src"][:, 0]))[0]:
        J = dbg["joints_w"][t]
        w2c = np.linalg.inv(dbg["c2w"][t])
        Jc = (w2c[:3, :3] @ J.T).T + w2c[:3, 3]
        uv, _ = cv2.projectPoints(Jc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), dbg["K_src"], dbg["dist_src"])
        uv = uv.reshape(-1, 2)
        x0, y0, x1, y1 = dbg["det_bbox_src"][t]
        hits.append(np.mean((uv[:, 0] > x0 - margin) & (uv[:, 0] < x1 + margin)
                            & (uv[:, 1] > y0 - margin) & (uv[:, 1] < y1 + margin)))
    return float(np.mean(hits)) if hits else None


def draw_overlay(img, t, dbg, K, objs, anchor_key):
    c2w = dbg["c2w"][t]
    J = dbg["joints_w"][t]
    if not np.isnan(J[0, 0]):
        uv, _ = project(J, c2w, K)
        for p in uv:
            if not np.isnan(p[0]):
                cv2.circle(img, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
    P = dbg["hand_pose"][t]
    if not np.isnan(P[0, 0]):
        o = P[:3, 3]
        pts = np.stack([o] + [o + 0.05 * P[:3, i] for i in range(3)])
        uv, _ = project(pts, c2w, K)
        if not np.isnan(uv).any():
            for i, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):  # x red, y green, z blue
                cv2.line(img, tuple(uv[0].astype(int)), tuple(uv[i + 1].astype(int)), col, 2)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for k in objs:
        for key, col in [(f"{k}_T_delivered", (0, 0, 255)), (_token_key(dbg, k), (0, 255, 0))]:
            Tw = dbg[key][t]
            if np.isnan(Tw).any():
                continue
            cw = (Tw[:3, :3] @ dbg[f"{k}_corners_obj"].T).T + Tw[:3, 3]
            uv, vis = project(cw, c2w, K)
            for a, b in edges:
                if vis[a] and vis[b]:
                    cv2.line(img, tuple(uv[a].astype(int)), tuple(uv[b].astype(int)), col, 1)
    _, _, u, v = _anchor_uv(dbg[_token_key(dbg, anchor_key)][t], c2w, K)
    cv2.drawMarker(img, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(img, f"{int(dbg['frame_idx'][t]):05d} g={int(dbg['grasp'][t])}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def check(episode: str, cfg_path: str = DEFAULT_CFG, frames=None):
    os.chdir(REPO)
    cfg = load_cfg(cfg_path)
    pre = os.path.join(cfg.out_root, episode, "preprocess")
    out = os.path.join(cfg.qc_root, episode)
    os.makedirs(out, exist_ok=True)
    dbg = dict(np.load(os.path.join(pre, "convert_debug.npz")))
    K = dbg["K"]
    T = len(dbg["frame_idx"])
    objs = list(cfg.objects.keys())
    anchor = cfg.anchor_key
    valid = dbg["valid"]
    vi = np.where(valid)[0]
    rep = {"episode": episode, "n_frames": T, "hand_valid": int(valid.sum())}

    # --- Action 1: midpoint-wrist distance, axis stability ---
    wrist = dbg["joints_w"][:, cfg.joint_wrist]
    mid = dbg["hand_pose"][:, :3, 3]
    rep["midpoint_to_wrist_m"] = rep["hand_rot_step_deg"] = rep["eef_vs_mano_wrist_m_max"] = None
    if len(vi):
        d_mw = np.linalg.norm(mid[vi] - wrist[vi], axis=1)
        rep["midpoint_to_wrist_m"] = {"min": float(d_mw.min()), "median": float(np.median(d_mw)),
                                      "max": float(d_mw.max())}
        steps = [_rot_angle_deg(dbg["hand_pose"][a, :3, :3], dbg["hand_pose"][b, :3, :3])
                 for a, b in zip(vi[:-1], vi[1:]) if b == a + 1]
        if steps:
            rep["hand_rot_step_deg"] = {"median": float(np.median(steps)), "max": float(np.max(steps))}

        # cross-check: delivered eef_pose wrist (cam0) == MANO wrist (cam0)
        eef_t = dbg["eef_pose"][:, cfg.hand_index, :3]
        w_c = np.stack([(np.linalg.inv(dbg["c2w"][t]) @ np.append(wrist[t], 1))[:3] if valid[t]
                        else np.full(3, np.nan) for t in range(T)])
        rep["eef_vs_mano_wrist_m_max"] = float(np.nanmax(np.linalg.norm(eef_t[vi] - w_c[vi], axis=1)))
    rep["mano_in_detector_box"] = _mano_in_detector_box(dbg, cfg.hand_index)

    # --- Action 2: grasp ---
    g = dbg["grasp"]
    edges = np.where(np.diff(g) != 0)[0] + 1
    rep["grasp_edges"] = [(int(dbg["frame_idx"][e]), int(g[e])) for e in edges]
    rep["tip_dist_m"] = ({"min": float(np.nanmin(dbg["tip_dist"])), "max": float(np.nanmax(dbg["tip_dist"]))}
                         if len(vi) else None)

    # --- Action 3: latching vs delivered ---
    for k in objs:
        dl = dbg[f"{k}_T_delivered"][:, :3, 3]
        lt = dbg[f"{k}_T_latched"][:, :3, 3]
        err = np.linalg.norm(dl - lt, axis=1)
        rep[f"{k}_latched_vs_delivered_m"] = {"median": float(np.nanmedian(err)),
                                             "p90": float(np.nanpercentile(err, 90)), "max": float(np.nanmax(err))}
        rep[f"{k}_dynamic_frames"] = int(dbg[f"{k}_is_dynamic"].sum())
        d0 = dl[np.argmax(~np.isnan(dl[:, 0]))]
        rep[f"{k}_delivered_travel_m"] = float(np.nanmax(np.linalg.norm(dl - d0, axis=1)))
        # token pose: missing delivered frames that were filled, and frame-to-frame rotation jumps
        tok = dbg[_token_key(dbg, k)]
        rep[f"{k}_missing_delivered_frames"] = int(np.isnan(dbg[f"{k}_T_delivered"][:, 0, 0]).sum())
        rot = [_rot_angle_deg(tok[t, :3, :3], tok[t + 1, :3, :3]) for t in range(T - 1)]
        rep[f"{k}_token_rot_step_deg_max"] = float(np.max(rot)) if rot else 0.0
        if f"{k}_dims" in dbg:
            rep[f"{k}_dims_m"] = np.sort(dbg[f"{k}_dims"]).tolist()

    # --- Action 5: anchor_uv inside the image / near the projected anchor ---
    ak = _token_key(dbg, anchor)
    uvs = np.array([_anchor_uv(dbg[ak][t], dbg["c2w"][t], K)[:2] for t in range(T)])
    uv_true = np.array([_anchor_uv(dbg[ak][t], dbg["c2w"][t], K)[2:] for t in range(T)])
    uv_true /= np.array([cfg.out_w, cfg.out_h])
    rep["anchor_uv"] = {"min": uvs.min(0).tolist(), "max": uvs.max(0).tolist(),
                        "offset_vs_true_max": np.abs(uvs - uv_true).max(0).tolist()}

    # --- Visual: mask area / border contact ---
    areas, touches = [], []
    for f in dbg["frame_idx"]:
        mp = os.path.join(pre, "all_data", f"{int(f):05d}", "mask_arm.png")
        if os.path.exists(mp):
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            areas.append(m.mean())
            touches.append(bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()))
        else:
            areas.append(np.nan)
            touches.append(False)
    areas = np.array(areas)
    if not np.isnan(areas).all():
        rep["mask_area_frac"] = {"min": float(np.nanmin(areas)), "max": float(np.nanmax(areas))}
        rep["mask_not_touching_border"] = [int(dbg["frame_idx"][i]) for i in range(T)
                                           if not touches[i] and not np.isnan(areas[i]) and areas[i] > 0]
        rep["mask_empty"] = [int(dbg["frame_idx"][i]) for i in range(T) if areas[i] == 0]

    # --- Timeline plot ---
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    fi = dbg["frame_idx"]
    ax[0].plot(fi, dbg["tip_dist"], label="thumb-index tip dist (m)")
    ax[0].axhline(cfg.grasp_threshold, ls="--", c="gray", label="threshold")
    ax[0].plot(fi, g * 0.05, label="grasp x0.05")
    ax[0].legend(loc="upper right")
    for k in objs:
        ax[1].plot(fi, np.linalg.norm(dbg[f"{k}_T_latched"][:, :3, 3] - dbg[f"{k}_T_delivered"][:, :3, 3], axis=1),
                   label=f"{k} |latched - delivered| (m)")
        if _token_key(dbg, k) != f"{k}_T_latched":
            ax[1].plot(fi, np.linalg.norm(dbg[_token_key(dbg, k)][:, :3, 3] - dbg[f"{k}_T_delivered"][:, :3, 3], axis=1),
                       ls="--", label=f"{k} |token - delivered| (m)")
        ax[1].plot(fi, dbg[f"{k}_is_dynamic"] * 0.02, ls=":", label=f"{k} is_dynamic x0.02")
    ax[1].plot(fi, dbg["finished"] * 0.03, label="is_finished x0.03")
    ax[1].legend(loc="upper right")
    ax[2].plot(fi, areas, label="mask_arm area fraction")
    ax[2].plot(fi, valid * 0.1, label="hand valid x0.1")
    ax[2].legend(loc="upper right")
    ax[2].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "timeline.png"), dpi=100)
    plt.close(fig)

    # --- Overlays ---
    frames = frames or [int(fi[i]) for i in np.linspace(0, T - 1, 6).astype(int)]
    for f in frames:
        t = int(np.where(fi == f)[0][0])
        fdir = os.path.join(pre, "all_data", f"{f:05d}")
        img = cv2.imread(os.path.join(fdir, "rgb.png"))
        cv2.imwrite(os.path.join(out, f"overlay_{f:05d}.jpg"), draw_overlay(img, t, dbg, K, objs, anchor))
        panels = []
        for n in ["rgb.png", "mask_arm.png", "rgb_WoArm.png", "rgb_WoArm_WArmObjKpts.png"]:
            p = os.path.join(fdir, n)
            if os.path.exists(p):
                im = cv2.imread(p)
                cv2.putText(im, n, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                panels.append(im)
        if len(panels) > 1:
            cv2.imwrite(os.path.join(out, f"rendered_{f:05d}.jpg"), cv2.hconcat(panels))

    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--frames", type=int, nargs="*", default=None)
    args = ap.parse_args()
    check(args.episode, args.cfg, args.frames)
