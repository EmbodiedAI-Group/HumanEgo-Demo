"""
Kinematic latching state machine, rewritten as a function.

Mirrors preprocess/DatasetGen.py (generate loop, "Multi-Object Independent Bimanual Latching"):
- On release -> grasp (and only after the hand has been seen open once), latch the closest
  non-anchor object within `max_dist` of the hand, storing T_lock = inv(T_hand) @ T_obj.
- While grasping, the latched object follows the hand: T_obj = T_hand @ T_lock.
- On grasp -> release, unlatch; the object stays where it was dropped.
The anchor (virtual static fixture) is never latched.
"""

from typing import Dict, List, Optional

import numpy as np


def run_latching(
    hand_poses: Dict[str, List[Optional[np.ndarray]]],
    grasps: Dict[str, List[float]],
    obj_static: Dict[str, np.ndarray],
    anchor_key: str,
    max_dist: float = 0.20,
    disable: Optional[Dict[str, bool]] = None,
):
    """
    Args:
        hand_poses: side -> per-frame T_hand_to_world (4x4) or None when the hand is missing.
        grasps: side -> per-frame grasp state (0/1); missing hands should be 0.
        obj_static: obj_key -> initial T_obj_to_world (4x4).
        anchor_key: key of the static anchor, skipped when choosing the object to latch.
    Returns:
        obj_poses: per-frame dict obj_key -> T_obj_to_world, taken after this frame's
                   propagation (same order as DatasetGen).
        is_dynamic: per-frame dict obj_key -> bool
        events: list of dicts describing each latch attempt (for QC)
    """
    disable = disable or {}
    sides = list(hand_poses.keys())
    n = len(next(iter(hand_poses.values())))
    states = {s: {"is_grasping": False, "latched_obj": None, "T_lock_h2obj": None, "has_released": False}
              for s in sides}
    dyn = {k: v.copy() for k, v in obj_static.items()}

    obj_poses, is_dynamic, events = [], [], []
    for t in range(n):
        for side in sides:
            st = states[side]
            is_grasp = grasps[side][t] > 0.5
            T_h2w = hand_poses[side][t]

            if not is_grasp:
                st["has_released"] = True

            if is_grasp and not st["is_grasping"] and st["has_released"] and T_h2w is not None:
                st["is_grasping"] = True
                p_hand = T_h2w[:3, 3]
                dists = {k: float(np.linalg.norm(p_hand - dyn[k][:3, 3])) for k in dyn if k != anchor_key}
                closest = min(dists, key=dists.get) if dists else None
                if closest is not None and dists[closest] < max_dist:
                    st["latched_obj"] = closest
                    st["T_lock_h2obj"] = np.linalg.inv(T_h2w) @ dyn[closest]
                else:
                    st["latched_obj"] = None
                events.append({"frame": t, "side": side, "dists": dists, "latched": st["latched_obj"]})

            elif not is_grasp and st["is_grasping"]:
                st["is_grasping"] = False
                st["latched_obj"] = None
                st["T_lock_h2obj"] = None
                events.append({"frame": t, "side": side, "release": True})

            if st["is_grasping"] and st["latched_obj"] is not None and not disable.get(side, False):
                if T_h2w is not None:
                    dyn[st["latched_obj"]] = T_h2w @ st["T_lock_h2obj"]

        # DatasetGen writes the poses after this frame's update
        obj_poses.append({k: v.copy() for k, v in dyn.items()})
        is_dynamic.append({k: any(states[s]["latched_obj"] == k and not disable.get(s, False) for s in sides)
                           for k in dyn})
    return obj_poses, is_dynamic, events
