"""
apple (LeRobot v3.0) -> HumanEgo session conversion: action layer (A1-A7) + V1 (frames) + V3 (bbox keypoints).

Writes, per episode:
    <out_root>/<episode>/preprocess/
    ├── session_meta.json
    ├── cotracker_results.json        # projected 3D bbox corners in VisualKpts' format (V3)
    ├── convert_debug.npz             # raw arrays for check.py
    └── all_data/<frame_idx:05d>/
        ├── rgb.png                   # cam0 resized to out_w x out_h (no crop / undistort)
        ├── aria_cam_rgb.json         # k, c2w (read by VisualKpts)
        ├── aria_hands.json           # hand_r.midpoint_pose_opt_world, grasp_state (read by VisualKpts)
        └── training_data.json        # read by training/FlowMatchingDataloader.py

Usage (from the repo root):
    python lerobot2humanego/convert.py --episode apple01
"""

import os
import sys
import json
import argparse

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from preprocess.AriaHandsTypes import MidpointFrameBuilder  # noqa: E402
from utils.utils_io import load_cfg  # noqa: E402
from lerobot2humanego.latch import run_latching  # noqa: E402

DEFAULT_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg", "apple.yaml")


# ==============================================================================
# Loading
# ==============================================================================
def deep(a) -> np.ndarray:
    """Converts nested object arrays from parquet into a dense float array."""
    if isinstance(a, list) or (isinstance(a, np.ndarray) and a.dtype == object):
        return np.array([deep(x) for x in a], dtype=np.float64)
    return np.asarray(a, dtype=np.float64)


def _read_episode_table(df: pd.DataFrame, K: np.ndarray, calib: dict, objects: pd.DataFrame, video: str) -> dict:
    df = df.sort_values("frame_index").reset_index(drop=True)
    return {
        "frame_idx": df["frame_index"].to_numpy().astype(int),
        "ts_ns": df["ego.source.session_time_ns"].to_numpy().astype(np.int64),
        "c2w": np.stack([deep(x) for x in df["observation.camera_pose"]]),             # [T,4,4] T_world_cam0
        "c2w_valid": df["observation.camera_pose_valid"].to_numpy().astype(bool),
        "mano": np.stack([deep(x) for x in df["observation.mano_joints"]]),            # [T,2,21,3] cam0
        # [T,2]; v2 deliveries: observation.mano_status (0 missing, 1 observed, 2 interpolated) > 0 is valid
        "mano_valid": (np.stack([deep(x) for x in df["observation.mano_valid"]]) if "observation.mano_valid" in df
                       else (np.stack([deep(x) for x in df["observation.mano_status"]]) > 0).astype(float)),
        # [T,2,7] QC only; v2 deliveries have no eef_pose, observation.state holds the same wrist poses (cam0)
        "eef_pose": np.stack([deep(x) for x in df["observation.eef_pose" if "observation.eef_pose" in df else "observation.state"]]
                             ).reshape(len(df), 2, 7),
        "hands_json": df["ego.hands.json"].tolist(),                                   # cam0 detector boxes, QC only
        "K": K, "dist": np.array(calib.get("distortion", [0.0] * 8)[:8], dtype=np.float64),
        "src_w": int(calib["width"]), "src_h": int(calib["height"]),
        "objects": objects,
        "video": video,
    }


def load_episode(src_root: str, episode: str, layout: str = "per_episode_dirs") -> dict:
    """
    per_episode_dirs: apple_latest_20261019 delivery
        datasets/<episode>/v3.0/{data,videos,meta}, sessions/<episode>/calibration.json
    lerobot_dataset: one LeRobot dataset with one data/video file per episode (apple_grasp delivery)
        episode name = "episode_XXXXXX"; calibration under provenance/<episode>/meta/batch_input/
    """
    data_parquet = None
    if layout == "per_episode_dirs":
        ds = os.path.join(src_root, "datasets", episode, "v3.0")
        df = pd.read_parquet(os.path.join(ds, "data", "chunk-000", "file-000.parquet"))
        calib_path = os.path.join(src_root, "sessions", episode, "calibration.json")
        objects = pd.read_parquet(os.path.join(ds, "meta", "ego_objects", "objects.parquet"))
        video = os.path.join(ds, "videos", "observation.images.cam0", "chunk-000", "file-000.mp4")
    elif layout in ("lerobot_dataset", "lerobot_dataset_v2"):
        ep_idx = int(episode.split("_")[-1])
        meta = pd.read_parquet(os.path.join(src_root, "meta", "episodes", "chunk-000", "file-000.parquet"))
        row = meta[meta["episode_index"] == ep_idx].iloc[0]
        vk = "videos/observation.images.cam0/"
        if float(row[vk + "from_timestamp"]) != 0.0:
            raise ValueError(f"{episode}: video does not start at t=0 (shared video files are not supported)")
        df = pd.read_parquet(os.path.join(
            src_root, "data", f"chunk-{int(row['data/chunk_index']):03d}", f"file-{int(row['data/file_index']):03d}.parquet"))
        data_parquet = os.path.join(
            src_root, "data", f"chunk-{int(row['data/chunk_index']):03d}", f"file-{int(row['data/file_index']):03d}.parquet")
        df = df[df["episode_index"] == ep_idx]
        calib_path = (os.path.join(src_root, "provenance", episode, "meta", "batch_input", "calibration.json")
                      if layout == "lerobot_dataset" else None)
        objects = pd.read_parquet(os.path.join(src_root, "meta", "ego_objects", "objects.parquet"))
        objects = objects[objects["episode_index"] == ep_idx]
        video = os.path.join(src_root, "videos", "observation.images.cam0",
                             f"chunk-{int(row[vk + 'chunk_index']):03d}", f"file-{int(row[vk + 'file_index']):03d}.mp4")
    else:
        raise ValueError(f"Unknown src_layout: {layout}")

    if calib_path is None:
        # v2: one calibration set in meta/ego_calibrations.json, selected per episode in meta/ego_episodes.parquet
        eps = pd.read_parquet(os.path.join(src_root, "meta", "ego_episodes.parquet"))
        key = eps[eps["episode_index"] == int(episode.split("_")[-1])].iloc[0]["calibration"]
        with open(os.path.join(src_root, "meta", "ego_calibrations.json")) as f:
            calib = json.load(f)["calibrations"][key]["cameras"]["cam0"]
    else:
        with open(calib_path) as f:
            calib = json.load(f)["intrinsics"]["cam0"]
    K = np.array(calib["K"], dtype=np.float64).reshape(3, 3)
    ep = _read_episode_table(df, K, calib, objects, video)
    ep["data_parquet"] = data_parquet if layout in ("lerobot_dataset", "lerobot_dataset_v2") else None
    ep["episode_index"] = int(episode.split("_")[-1])
    return ep


def list_episodes(src_root: str, layout: str) -> list:  # layout: per_episode_dirs | lerobot_dataset | lerobot_dataset_v2
    if layout == "per_episode_dirs":
        return sorted(os.listdir(os.path.join(src_root, "datasets")))
    meta = pd.read_parquet(os.path.join(src_root, "meta", "episodes", "chunk-000", "file-000.parquet"))
    return [f"episode_{int(i):06d}" for i in sorted(meta["episode_index"])]


def object_tracks(obj_df: pd.DataFrame, object_id: str, frame_idx: np.ndarray) -> dict:
    """Per-frame delivered object pose and box corners (world), aligned to frame_idx.

    Frames with world_pose_valid=False have no pose; `valid` marks the frames that do.
    Box geometry (corners/dims) comes from the first valid frame (fixed shared model).
    """
    o = obj_df[obj_df["object_id"] == object_id].set_index("frame_index")
    T = len(frame_idx)
    valid = np.array([f in o.index and bool(o.loc[f, "world_pose_valid"]) for f in frame_idx])
    if not valid.any():
        raise ValueError(f"{object_id}: no valid world pose in this episode")
    f0 = frame_idx[np.argmax(valid)]
    T_world = np.full((T, 4, 4), np.nan)
    corners_w = np.full((T, 8, 3), np.nan)
    for t, f in enumerate(frame_idx):
        if valid[t]:
            T_world[t] = deep(o.loc[f, "T_world_object"])
            corners_w[t] = deep(o.loc[f, "corners_world_m"])
    return {"T_world": T_world, "corners_world": corners_w, "valid": valid,
            "corners_obj": deep(o.loc[f0, "corners_object_m"]),
            "first_valid": int(np.argmax(valid)),
            # oriented delivered box in the object frame: centre, rotation (box -> object), half extents
            "box_center": deep(o.loc[f0, "box_center_object_m"]),
            "box_R": deep(o.loc[f0, "T_object_box"])[:3, :3],
            "box_half": deep(o.loc[f0, "dimensions_m"]) / 2.0,
            "dims": deep(o.loc[f0, "dimensions_m"]),
            "origin": [o.loc[f, "origin"] if f in o.index else "missing" for f in frame_idx]}


def fill_object_poses(T_world: np.ndarray, valid: np.ndarray, static: bool) -> tuple:
    """Fills invalid frames. Static: the first valid pose for every frame.
    Moving: interior gaps lerp + SLERP in world, head/tail gaps hold the nearest valid pose.
    Returns (poses [T,4,4], filled mask)."""
    T = len(T_world)
    vi = np.where(valid)[0]
    if static:
        return np.repeat(T_world[vi[0]][None], T, axis=0), ~valid
    out = T_world.copy()
    for s, e in _runs(~valid):
        if s == 0 or e == T:
            out[s:e] = T_world[e] if s == 0 else T_world[s - 1]
            continue
        A, B = T_world[s - 1], T_world[e]
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([A[:3, :3], B[:3, :3]])))
        for t in range(s, e):
            a = (t - (s - 1)) / (e - (s - 1))
            out[t] = np.eye(4)
            out[t][:3, :3] = slerp(a).as_matrix()
            out[t][:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
    return out, ~valid


def detector_boxes(hands_json: list, side: str) -> np.ndarray:
    """Per-frame cam0 hand detector box [T,4] (source pixels) for `side`, NaN when absent. QC only."""
    out = np.full((len(hands_json), 4), np.nan)
    for t, s in enumerate(hands_json):
        for h in (json.loads(s) if isinstance(s, str) else s) or []:
            if h.get("camera_id") == "cam0" and h.get("handedness") == side and h.get("bbox_xyxy"):
                out[t] = h["bbox_xyxy"]
                break
    return out


# ==============================================================================
# V1: frames + intrinsics
# ==============================================================================
def scale_K(K: np.ndarray, src_w: int, src_h: int, out_w: int, out_h: int) -> np.ndarray:
    """Intrinsics after a plain cv2.resize (pixel-center convention: u' = (u + 0.5) * s - 0.5)."""
    sx, sy = out_w / src_w, out_h / src_h
    Ks = K.copy()
    Ks[0, 0] *= sx
    Ks[1, 1] *= sy
    Ks[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    Ks[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return Ks


def write_frames(video_path: str, frame_dirs: list, out_w: int, out_h: int) -> None:
    cap = cv2.VideoCapture(video_path)
    i = 0
    while i < len(frame_dirs):
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(frame_dirs[i], "rgb.png"), img)
        i += 1
    cap.release()
    if i != len(frame_dirs):
        raise RuntimeError(f"Video has {i} frames, parquet has {len(frame_dirs)}")


# ==============================================================================
# A2-A4: hand pose, grasp, gaps
# ==============================================================================
def _runs(mask: np.ndarray):
    """Yields (start, end) of consecutive True runs, end exclusive."""
    t, n = 0, len(mask)
    while t < n:
        if mask[t]:
            s = t
            while t < n and mask[t]:
                t += 1
            yield s, t
        else:
            t += 1


def _orthonormalize(Rm: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rm)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def _sg(x: np.ndarray, window: int, order: int) -> np.ndarray:
    """SG filter along axis 0, shrinking the window for short segments."""
    n = len(x)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w <= order:
        return x
    return savgol_filter(x, w, order, axis=0, mode="interp")


def build_hand_poses(ep: dict, cfg) -> dict:
    """Thumb-index midpoint frame in world (same definition as AriaHands), SG-smoothed per valid segment."""
    T = len(ep["frame_idx"])
    hi = cfg.hand_index
    valid = ep["mano_valid"][:, hi] > 0.5
    builder = MidpointFrameBuilder()

    joints_w = np.full((T, 21, 3), np.nan)
    for t in np.where(valid)[0]:
        c2w = ep["c2w"][t]
        joints_w[t] = (c2w[:3, :3] @ ep["mano"][t, hi].T).T + c2w[:3, 3]

    pos_raw = np.full((T, 3), np.nan)
    rot_raw = np.full((T, 3, 3), np.nan)
    for s, e in _runs(valid):
        prev_R = None
        for t in range(s, e):
            J = joints_w[t]
            mid = 0.5 * (J[cfg.joint_thumb_tip] + J[cfg.joint_index_tip])
            Rm = builder.build(
                thumb_w=J[cfg.joint_thumb_tip], index_w=J[cfg.joint_index_tip],
                thumb_base_w=J[cfg.joint_thumb_base], index_base_w=J[cfg.joint_index_base],
                wrist_w=J[cfg.joint_wrist], midpoint_w=mid, prev_R=prev_R)
            if Rm is None:
                continue
            pos_raw[t], rot_raw[t], prev_R = mid, Rm, Rm

    valid = valid & ~np.isnan(pos_raw[:, 0])
    pos_opt, rot_opt = pos_raw.copy(), rot_raw.copy()
    for s, e in _runs(valid):
        pos_opt[s:e] = _sg(pos_raw[s:e], cfg.smooth_sg_window, cfg.smooth_sg_polyorder)
        Rs = _sg(rot_raw[s:e].reshape(-1, 9), cfg.smooth_sg_window, cfg.smooth_sg_polyorder).reshape(-1, 3, 3)
        rot_opt[s:e] = np.stack([_orthonormalize(r) for r in Rs])

    # Grasp: fingertip distance -> moving average -> threshold -> flicker suppression (AriaHands)
    dist = np.linalg.norm(joints_w[:, cfg.joint_thumb_tip] - joints_w[:, cfg.joint_index_tip], axis=-1)
    grasp = np.zeros(T, dtype=np.int32)
    if valid.sum() >= 3:
        d_i = np.interp(np.arange(T), np.where(valid)[0], dist[valid])
        d_s = uniform_filter1d(d_i, size=cfg.grasp_smooth_win, mode="nearest")
        g = _threshold_hysteresis(d_s, cfg.grasp_threshold, cfg.get("grasp_release_threshold", None))
        grasp = _suppress_flicker_binary(g, cfg.grasp_flicker_max_len)
        grasp = _drop_short_grasps(grasp, int(cfg.get("grasp_min_len", 0)))

    poses = [None] * T
    for t in np.where(valid)[0]:
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = rot_opt[t], pos_opt[t]
        poses[t] = P
    poses_raw = [None] * T
    for t in np.where(valid)[0]:
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = rot_raw[t], pos_raw[t]
        poses_raw[t] = P

    interpolated = fill_short_gaps(poses, valid, cfg.max_interp_gap)
    no_pose = np.array([p is None for p in poses])
    grasp = np.where(no_pose, 0, grasp)
    if cfg.get("grasp_keep_longest", False):
        # pick-and-place episodes hold one grasp: of several closed runs keep the longest (the others are a
        # tracked-hand artefact at the start, or the hand relaxing after the release)
        r = np.diff(np.r_[0, grasp, 0])
        st, en = np.flatnonzero(r == 1), np.flatnonzero(r == -1)
        if len(st) > 1:
            k = int(np.argmax(en - st))
            grasp = np.zeros_like(grasp)
            grasp[st[k]:en[k]] = 1
    return {"poses": poses, "poses_raw": poses_raw, "valid": valid, "interpolated": interpolated,
            "grasp": grasp, "tip_dist": dist, "joints_w": joints_w}


def _threshold_hysteresis(x: np.ndarray, close_below: float, release_above=None) -> np.ndarray:
    """1 once x < close_below, back to 0 only when x > release_above (default close_below: a plain threshold).
    Keeps a brief widening of the grasp (hand adjusting while carrying) from splitting one grasp in two."""
    release_above = close_below if release_above is None else max(release_above, close_below)
    out = np.zeros(len(x), dtype=np.int32)
    state = 0
    for t, v in enumerate(x):
        if state == 0 and v < close_below:
            state = 1
        elif state == 1 and v > release_above:
            state = 0
        out[t] = state
    return out


def _drop_short_grasps(g: np.ndarray, min_len: int) -> np.ndarray:
    """Remove closed runs shorter than min_len frames: the hand relaxing after the release (or closing on
    the way to the object) dips under the threshold for a few frames; it is not a grasp."""
    g = g.copy()
    if min_len > 0:
        r = np.diff(np.r_[0, g, 0])
        for a, b in zip(np.flatnonzero(r == 1), np.flatnonzero(r == -1)):
            if b - a < min_len:
                g[a:b] = 0
    return g


def _suppress_flicker_binary(x: np.ndarray, max_len: int) -> np.ndarray:
    """Same rule as AriaHands._smooth_grasp_detection."""
    x = x.copy().astype(np.int32)
    start = 0
    while start < len(x):
        val, end = x[start], start + 1
        while end < len(x) and x[end] == val:
            end += 1
        if (end - start) <= max_len and start > 0 and end < len(x):
            if x[start - 1] == x[end]:
                x[start:end] = x[start - 1]
        start = end
    return x


def fill_short_gaps(poses: list, valid: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolates interior gaps of <= max_gap frames in place (lerp + SLERP). Head/tail gaps stay empty."""
    interpolated = np.zeros(len(poses), dtype=bool)
    for s, e in _runs(~valid):
        if s == 0 or e == len(poses) or (e - s) > max_gap:
            continue
        A, B = poses[s - 1], poses[e]
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([A[:3, :3], B[:3, :3]])))
        for t in range(s, e):
            a = (t - (s - 1)) / (e - (s - 1))
            P = np.eye(4)
            P[:3, :3] = slerp(a).as_matrix()
            P[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
            poses[t] = P
            interpolated[t] = True
    return interpolated


# ==============================================================================
# A6: finished flag
# ==============================================================================
def finished_flags(T: int, events: list, fallback_frames: int) -> np.ndarray:
    """1 from the release of the last latched object onward; fallback: last N frames.

    Uses latch events rather than raw grasp edges, so a pinch while the hand leaves the
    view (no object latched) does not move the finished point.
    """
    start, latched = None, False
    for ev in events:
        if ev.get("latched"):
            latched = True
        elif ev.get("release") and latched:
            start, latched = ev["frame"], False
    if start is None:
        start = max(0, T - fallback_frames)
    f = np.zeros(T, dtype=np.float32)
    f[start:] = 1.0
    return f


# ==============================================================================
# V3 (mask_contour): keypoints on the mask contour, rigid with the delivered object pose
# ==============================================================================
def read_object_mask(parquet: str, episode_index: int, object_id: str, frame_index: int,
                     out_w: int, out_h: int) -> np.ndarray:
    """Delivered SAM2 mask (cam0, binary PNG in the data parquet) of one frame, resized to the output
    resolution (nearest). uint8 0/255."""
    col = f"observation.images.cam0_{object_id}_mask"
    tbl = pq.read_table(parquet, columns=["episode_index", "frame_index", col])
    ei, fi = tbl["episode_index"].to_numpy(), tbl["frame_index"].to_numpy()
    rows = np.flatnonzero((ei == episode_index) & (fi == frame_index))
    if len(rows) == 0:
        raise ValueError(f"no {col} row for episode {episode_index} frame {frame_index}")
    img = cv2.imdecode(np.frombuffer(tbl[col][int(rows[0])].as_py()["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(((img > 127) * 255).astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST)


def lift_pixels_to_box(uv: np.ndarray, K: np.ndarray, T_cam_obj: np.ndarray, box_center, box_R, box_half) -> np.ndarray:
    """Object-frame 3D points for contour pixels `uv` (no depth in this delivery): each pixel ray is intersected
    with the delivered oriented box and the point at the middle of the chord inside the box is taken (a silhouette
    point of a convex object lies about half-way through it). A ray that just misses the box (mask slightly wider
    than the box) uses its closest approach to the box centre, clamped into the box. The point stays on its ray,
    so it projects back onto the same pixel in the frame it was taken from."""
    T_obj_cam = np.linalg.inv(T_cam_obj)
    o_obj = T_obj_cam[:3, 3]
    rays = (T_obj_cam[:3, :3] @ (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T)).T
    o_b = box_R.T @ (o_obj - box_center)
    out = []
    for r in rays:
        d_b = box_R.T @ r
        t0, t1 = -np.inf, np.inf
        with np.errstate(divide="ignore", invalid="ignore"):
            for a in range(3):
                if abs(d_b[a]) < 1e-12:
                    if abs(o_b[a]) > box_half[a]:
                        t0, t1 = np.inf, -np.inf
                    continue
                ta, tb = (-box_half[a] - o_b[a]) / d_b[a], (box_half[a] - o_b[a]) / d_b[a]
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 <= t1 and t1 > 0:
            p_b = o_b + 0.5 * (max(t0, 0.0) + t1) * d_b
        else:
            t = -(o_b @ d_b) / (d_b @ d_b)
            p_b = np.clip(o_b + t * d_b, -box_half, box_half)
        out.append(box_R @ p_b + box_center)
    return np.array(out)


def mask_contour_points(ep: dict, cfg, k: str, o: dict, K: np.ndarray, selector) -> np.ndarray:
    """N contour points (cfg KptsSelector: 20) of object `k`, in the object frame, from its mask on the first frame
    with a valid delivered pose. Same selector the simulation runs on its first-frame mask."""
    t0 = o["first_valid"]
    mask = read_object_mask(ep["data_parquet"], ep["episode_index"], cfg.objects[k], int(ep["frame_idx"][t0]),
                            cfg.out_w, cfg.out_h)
    uv = np.array(selector.select_points(mask), dtype=np.float64)
    if len(uv) == 0:
        raise ValueError(f"{k}: empty mask on frame {int(ep['frame_idx'][t0])}")
    T_cam_obj = np.linalg.inv(ep["c2w"][t0]) @ o["T_world"][t0]
    return lift_pixels_to_box(uv, K, T_cam_obj, o["box_center"], o["box_R"], o["box_half"])


# ==============================================================================
# V3: bbox corner projection
# ==============================================================================
def project(points_w: np.ndarray, c2w: np.ndarray, K: np.ndarray):
    w2c = np.linalg.inv(c2w)
    pc = (w2c[:3, :3] @ points_w.T).T + w2c[:3, 3]
    uv = (K @ pc.T).T
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uv[:, :2] / uv[:, 2:3]
    vis = z > 1e-3
    uv[~vis] = np.nan
    return uv, vis


# ==============================================================================
# Main
# ==============================================================================
def rel_repo(path: str) -> str:
    return "./" + os.path.relpath(path, REPO)


def convert(episode: str, cfg_path: str = DEFAULT_CFG, skip_frames: bool = False) -> str:
    os.chdir(REPO)
    cfg = load_cfg(cfg_path)
    ep = load_episode(cfg.src_root, episode, cfg.get("src_layout", "per_episode_dirs"))
    obj_source = cfg.get("object_pose_source", "latch")
    T = len(ep["frame_idx"])
    if not ep["c2w_valid"].all():
        raise ValueError(f"{episode}: camera_pose invalid on {int((~ep['c2w_valid']).sum())} frames")

    sess_dir = os.path.join(cfg.out_root, episode)
    pre_dir = os.path.join(sess_dir, "preprocess")
    frame_dirs = [os.path.join(pre_dir, "all_data", f"{f:05d}") for f in ep["frame_idx"]]
    for d in frame_dirs:
        os.makedirs(d, exist_ok=True)

    # --- V1 ---
    K = scale_K(ep["K"], ep["src_w"], ep["src_h"], cfg.out_w, cfg.out_h)
    if not skip_frames:
        write_frames(ep["video"], frame_dirs, cfg.out_w, cfg.out_h)

    # --- A2-A4 ---
    side = cfg.hand_side
    hand = build_hand_poses(ep, cfg)

    # --- A5 ---
    objs = {k: object_tracks(ep["objects"], oid, ep["frame_idx"]) for k, oid in cfg.objects.items()}
    obj_static = {k: v["T_world"][np.argmax(v["valid"])] for k, v in objs.items()}
    latch_poses, is_dyn, events = run_latching(
        {side: hand["poses"]}, {side: hand["grasp"].astype(float)}, obj_static,
        anchor_key=cfg.anchor_key, max_dist=cfg.latch_max_dist)
    obj_poses = latch_poses
    obj_filled = {k: ~v["valid"] for k, v in objs.items()}
    if obj_source == "delivered":
        # Object tokens / corners follow the delivered per-frame poses; the anchor is declared static.
        # Latching is still run for is_dynamic (grasp state) and the finished label.
        filled = {k: fill_object_poses(v["T_world"], v["valid"], static=(k == cfg.anchor_key))
                  for k, v in objs.items()}
        obj_filled = {k: f[1] for k, f in filled.items()}
        obj_poses = [{k: filled[k][0][t] for k in objs} for t in range(T)]
    elif obj_source != "latch":
        raise ValueError(f"Unknown object_pose_source: {obj_source}")

    # --- A6 ---
    finished = finished_flags(T, events, cfg.finished_frames)
    world_transforms = {"cam0": ep["c2w"][0].tolist(),
                        "virtual_static_anchor": obj_static[cfg.anchor_key].tolist()}

    # --- V3: keypoints follow the same pose as the object tokens ---
    # kpts_source: bbox_corners (8 projected box corners) | mask_contour (kpts_n points on the first-frame mask contour,
    # as the simulation does: KptsSelector on the mask, rigid with the object afterwards)
    kpts_source = cfg.get("kpts_source", "bbox_corners")
    if kpts_source == "bbox_corners":
        kpts_obj = {k: o["corners_obj"] for k, o in objs.items()}
    elif kpts_source == "mask_contour":
        from preprocess.KptsSelector import KeypointsSelectorEngine
        selector = KeypointsSelectorEngine(os.path.join(REPO, cfg.get("kptsselector_cfg", "cfg/preprocess/base/KptsSelector.yaml")))
        kpts_obj = {k: mask_contour_points(ep, cfg, k, o, K, selector) for k, o in objs.items()}
    else:
        raise ValueError(f"Unknown kpts_source: {kpts_source}")
    tracks = {k: np.zeros((T, len(kpts_obj[k]), 2)) for k in objs}
    vis = {k: np.zeros((T, len(kpts_obj[k]))) for k in objs}
    for t in range(T):
        for k, o in objs.items():
            Tw = obj_poses[t][k]
            cw = (Tw[:3, :3] @ kpts_obj[k].T).T + Tw[:3, 3]
            uv, v = project(cw, ep["c2w"][t], K)
            tracks[k][t], vis[k][t] = uv, v
    cotracker = {"timestamp": "", "info": f"projected object keypoints: {kpts_source} (lerobot2humanego, no CoTracker)"}
    for k in objs:
        # NaN (not null) so VisualKpts' np.isnan check skips points behind the camera
        cotracker[k] = {"tracks": tracks[k].tolist(),
                        "visibility": vis[k].astype(int).tolist()}
    with open(os.path.join(pre_dir, "cotracker_results.json"), "w") as f:
        json.dump(cotracker, f)

    # --- A7: per-frame JSONs ---
    for t, fdir in enumerate(frame_dirs):
        idx = int(ep["frame_idx"][t])
        ts = int(ep["ts_ns"][t])
        c2w = ep["c2w"][t].tolist()
        P = hand["poses"][t]

        cam_json = {"idx": idx, "ts": ts, "h": cfg.out_h, "w": cfg.out_w, "k": K.tolist(),
                    "d": [0.0] * 5, "c2w": c2w, "rgb_path": rel_repo(os.path.join(fdir, "rgb.png")),
                    "fps": 30}
        hand_json = {"idx": idx, "ts": ts, "hand_l": None, "hand_r": None}
        hands_out = {}
        if P is not None:
            h = {"c2w": c2w, "grasp_state": int(hand["grasp"][t]),
                 "midpoint_pose_opt_world": P.tolist(),
                 "interpolated": bool(hand["interpolated"][t])}
            if hand["poses_raw"][t] is not None:
                h["midpoint_pose_raw_world"] = hand["poses_raw"][t].tolist()
            hand_json["hand_r" if side == "right" else "hand_l"] = h
            hands_out[side] = {"T_hand_to_world": P.tolist(), "grasp": float(hand["grasp"][t])}
            if hand["interpolated"][t]:
                hands_out[side]["interpolated"] = True

        objects_out = {}
        objects_kpts = {}
        for k, o in objs.items():
            Tw = obj_poses[t][k]
            objects_out[k] = {"T_obj_to_world": Tw.tolist(), "is_dynamic": bool(is_dyn[t][k])}
            objects_kpts[k] = {"world": ((Tw[:3, :3] @ kpts_obj[k].T).T + Tw[:3, 3]).tolist()}

        img_keys = ["rgb", "rgb_WoArm", "rgb_WArmObjKpts", "rgb_WoArm_WArmObjKpts"]
        obs = {f"{n}_path": rel_repo(os.path.join(fdir, f"{n}.png")) for n in img_keys}
        obs["mask_arm_path"] = rel_repo(os.path.join(fdir, "mask_arm.png"))
        obs["objects_kpts"] = objects_kpts

        data = {
            "metadata": {"idx": idx, "ts": ts, "w": cfg.out_w, "h": cfg.out_h, "fps": 30,
                         "k": K.tolist(), "c2w": c2w, "anchor_key": cfg.anchor_key,
                         "is_finished": float(finished[t]), "world_transforms": world_transforms},
            "obs": obs,
            "entities": {"hands": hands_out, "objects": objects_out},
        }
        with open(os.path.join(fdir, "aria_cam_rgb.json"), "w") as f:
            json.dump(cam_json, f)
        with open(os.path.join(fdir, "aria_hands.json"), "w") as f:
            json.dump(hand_json, f)
        with open(os.path.join(fdir, "training_data.json"), "w") as f:
            json.dump(data, f)

    meta = {"source": "lerobot_v3.0", "source_type": "ego_stereo", "episode": episode,
            "w": cfg.out_w, "h": cfg.out_h, "fps": 30, "k": K.tolist(), "n_frames": T,
            "src_wh": [ep["src_w"], ep["src_h"]], "objects": dict(cfg.objects),
            "anchor_key": cfg.anchor_key, "hand_side": side,
            "latch_events": events, "object_pose_source": obj_source, "kpts_source": kpts_source,
            "object_filled_frames": {k: int(v.sum()) for k, v in obj_filled.items()},
            "object_dims_m": {k: objs[k]["dims"].tolist() for k in objs},
            "finished_start": int(np.argmax(finished > 0)) if finished.any() else None}
    with open(os.path.join(pre_dir, "session_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    np.savez_compressed(
        os.path.join(pre_dir, "convert_debug.npz"),
        frame_idx=ep["frame_idx"], K=K, c2w=ep["c2w"], valid=hand["valid"],
        interpolated=hand["interpolated"], grasp=hand["grasp"], tip_dist=hand["tip_dist"],
        joints_w=hand["joints_w"], eef_pose=ep["eef_pose"], finished=finished,
        hand_pose=np.stack([p if p is not None else np.full((4, 4), np.nan) for p in hand["poses"]]),
        **{f"{k}_T_token": np.stack([obj_poses[t][k] for t in range(T)]) for k in objs},
        **{f"{k}_T_latched": np.stack([latch_poses[t][k] for t in range(T)]) for k in objs},
        **{f"{k}_T_delivered": objs[k]["T_world"] for k in objs},
        **{f"{k}_corners_obj": objs[k]["corners_obj"] for k in objs},
        **{f"{k}_is_dynamic": np.array([is_dyn[t][k] for t in range(T)]) for k in objs},
        **{f"{k}_delivered_valid": objs[k]["valid"] for k in objs},
        **{f"{k}_dims": objs[k]["dims"] for k in objs},
        det_bbox_src=detector_boxes(ep["hands_json"], side), K_src=ep["K"], dist_src=ep["dist"],
    )
    print(f"[convert] {episode}: {T} frames, hand valid {int(hand['valid'].sum())}, "
          f"interpolated {int(hand['interpolated'].sum())}, grasp frames {int(hand['grasp'].sum())}, "
          f"latch events {events}, objects from {obj_source}")
    return sess_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--skip_frames", action="store_true", help="do not re-decode rgb.png")
    args = ap.parse_args()
    convert(args.episode, args.cfg, args.skip_frames)
