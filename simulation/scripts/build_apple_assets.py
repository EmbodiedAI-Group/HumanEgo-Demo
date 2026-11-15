# -*- coding: utf-8 -*-
"""
Apple asset for the apple_grasp task, from the delivered reconstruction.

    python simulation/scripts/build_apple_assets.py \
        --ply data/apple_grasp_102episodes_lerobot_v3_30fps/dataset/meta/ego_objects/episodes/000006/assets/af7ec7fa....ply

The delivery stores one textured (vertex-colour) mesh per object; model af7ec7fa is used for the
apple in 20258 of 20875 frames. This script centres it on its bounding box, scales it uniformly to
the delivered dimensions (8.3 x 8.5 x 8.0 cm) and writes

    humanego_sim/assets/objects/apple/apple.obj        visual mesh
    humanego_sim/assets/objects/apple/apple_col0.obj   collision: convex hull (MuJoCo collides meshes by their hull)
    humanego_sim/assets/objects/apple/apple_meta.json  extents, mean vertex colour, source model

MuJoCo meshes cannot carry vertex colours, so the visual uses the mean colour as a flat material.
The metal box needs no asset: scene.py builds it from primitives (floor + four walls).
"""
import argparse
import json
import os

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "humanego_sim", "assets", "objects", "apple")
DIMS_M = np.array([0.083, 0.085, 0.080])     # delivered dimensions_m of apple_0 (identical in every frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--max_hull_faces", type=int, default=200)
    args = ap.parse_args()

    m = trimesh.load(args.ply, force="mesh", process=False)
    col = np.asarray(m.visual.vertex_colors)[:, :3].astype(float).mean(0) / 255.0
    V = np.asarray(m.vertices, float)
    V -= 0.5 * (V.min(0) + V.max(0))
    ext = V.max(0) - V.min(0)
    s = float(np.median(np.sort(DIMS_M) / np.sort(ext)))
    V *= s
    vis = trimesh.Trimesh(V, np.asarray(m.faces), process=True)
    hull = vis.convex_hull
    if len(hull.faces) > args.max_hull_faces:
        # coarser hull without extra dependencies: the support point of the mesh in ~N/2 evenly
        # spread directions (Fibonacci sphere), then the hull of those points
        n = args.max_hull_faces // 2
        i = np.arange(n) + 0.5
        phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
        dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
        hv = np.asarray(hull.vertices)
        hull = trimesh.Trimesh(hv[np.unique(np.argmax(dirs @ hv.T, axis=1))]).convex_hull

    os.makedirs(OUT, exist_ok=True)
    vis.export(os.path.join(OUT, "apple.obj"))
    hull.export(os.path.join(OUT, "apple_col0.obj"))
    meta = {"extents": (V.max(0) - V.min(0)).round(4).tolist(), "scale_from_source": round(s, 4),
            "rgba": [round(float(c), 3) for c in col] + [1.0], "hull_volume_m3": float(hull.volume),
            "source": os.path.basename(args.ply)}
    with open(os.path.join(OUT, "apple_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
