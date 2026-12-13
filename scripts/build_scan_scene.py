"""Build wall/obstacle colliders and a spawn point from a scanned USD/USDZ scene.

Scanned scenes such as Gaussian-splat captures come with dense triangle collision meshes (hundreds of
thousands of triangles). The robot simulation uses MuJoCo contacts, which treat a mesh as its convex
hull, so such a mesh would fill the whole room. This script rasterizes the scan's collision geometry
onto a grid instead:

* The floor is not part of the output. The flat training ground plane carries the robot, so the feet
  touch exactly the surface the policy was trained on.
* Cells with collision geometry between ``--min-height`` and ``--max-height`` are obstacles whose height
  is the highest geometry in that band. Geometry above the band (ceiling, overhangs) is ignored, so the
  robot can walk under it.
* Obstacle cells are merged into as few boxes as possible and written as static box colliders. Boxes
  have true side faces; a heightfield wall can push a body out through its top and launch it.

The spawn point is the floor cell farthest from any obstacle.

Run it with the project Python before Isaac Sim starts (it uses the pip ``pxr``, not Kit's):

    .venv/bin/python -I scripts/build_scan_scene.py ~/Downloads/scene.usdz logs/scenes/scene

``play_control.py --scene`` calls it automatically and caches the result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from scipy import ndimage

BUILDER_VERSION = 3


def _world_triangles(prim: Usd.Prim, xform_cache: UsdGeom.XformCache) -> np.ndarray:
    """Return the mesh triangles in world coordinates. Shape is (num_triangles, 3, 3)."""
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64).reshape(4, 4)
    world = points @ mat[:3, :3] + mat[3, :3]
    if np.all(counts == 3):
        tris = indices.reshape(-1, 3)
    else:
        # Fan-triangulate polygons.
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        tris = np.array(
            [
                (indices[s], indices[s + k], indices[s + k + 1])
                for s, c in zip(starts, counts, strict=True)
                for k in range(1, c - 1)
            ],
            dtype=np.int64,
        )
    return world[tris]


def _sample_triangles(tris: np.ndarray, spacing: float, rng: np.random.Generator):
    """Yield chunks of points covering the triangles with about ``spacing`` between samples."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    yield tris.reshape(-1, 3)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    counts = np.ceil(area / (spacing * spacing)).astype(np.int64)
    chunk = 2_000_000
    order = np.repeat(np.arange(len(tris)), counts)
    for start in range(0, len(order), chunk):
        ids = order[start : start + chunk]
        u = rng.random(len(ids))
        v = rng.random(len(ids))
        flip = u + v > 1.0
        u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
        yield a[ids] + u[:, None] * (b[ids] - a[ids]) + v[:, None] * (c[ids] - a[ids])


def build(
    scene_path: str,
    out_dir: str,
    resolution: float,
    min_height: float,
    max_height: float,
    margin: float,
) -> dict:
    stage = Usd.Stage.Open(scene_path)
    xform_cache = UsdGeom.XformCache()
    floor_tris, obstacle_tris = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        tris = _world_triangles(prim, xform_cache)
        # A collider named like a floor only supports the robot; everything else may block it.
        (floor_tris if "floor" in prim.GetName().lower() else obstacle_tris).append(tris)
        print(f"[scene] collider {prim.GetPath()}: {len(tris)} triangles", flush=True)
    if not floor_tris and not obstacle_tris:
        raise RuntimeError(f"No collision meshes found in {scene_path}.")
    all_tris = np.concatenate(floor_tris + obstacle_tris)
    lo = all_tris.reshape(-1, 3).min(axis=0)[:2] - margin
    hi = all_tris.reshape(-1, 3).max(axis=0)[:2] + margin
    shape = tuple(np.ceil((hi - lo) / resolution).astype(int) + 1)  # (nx, ny)
    rng = np.random.default_rng(0)

    def cells(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ij = np.floor((points[:, :2] - lo) / resolution + 0.5).astype(np.int64)
        return ij[:, 0].clip(0, shape[0] - 1), ij[:, 1].clip(0, shape[1] - 1)

    floor = np.zeros(shape, dtype=bool)
    for tris in floor_tris:
        for pts in _sample_triangles(tris, resolution * 0.5, rng):
            floor[cells(pts)] = True
    height = np.zeros(shape, dtype=np.float32)
    hits = np.zeros(shape, dtype=np.int32)
    for tris in obstacle_tris:
        for pts in _sample_triangles(tris, resolution * 0.5, rng):
            band = (pts[:, 2] >= min_height) & (pts[:, 2] <= max_height)
            if not band.any():
                continue
            i, j = cells(pts[band])
            np.maximum.at(height, (i, j), pts[band, 2].astype(np.float32))
            np.add.at(hits, (i, j), 1)
    # Drop isolated scan noise: obstacle components smaller than 2 cells.
    occupied = hits >= 2
    labels, count = ndimage.label(occupied)
    sizes = ndimage.sum(occupied, labels, index=np.arange(1, count + 1))
    occupied &= np.isin(labels, 1 + np.flatnonzero(sizes >= 2))
    height[~occupied] = 0.0

    # Spawn at the floor cell with the most clearance to obstacles.
    floor = ndimage.binary_closing(floor, iterations=2)
    clearance = ndimage.distance_transform_edt(~occupied) * resolution
    clearance[~floor | occupied] = 0.0
    si, sj = np.unravel_index(np.argmax(clearance), shape)
    spawn = [float(v) for v in lo + np.array([si, sj]) * resolution]

    os.makedirs(out_dir, exist_ok=True)
    num_boxes = _write_box_colliders(os.path.join(out_dir, "colliders.usdc"), height, lo, resolution)
    info = {
        "builder_version": BUILDER_VERSION,
        "source": os.path.abspath(scene_path),
        "source_size": os.path.getsize(scene_path),
        "source_mtime": os.path.getmtime(scene_path),
        "resolution": resolution,
        "min_height": min_height,
        "max_height": max_height,
        "grid_origin_xy": lo.tolist(),
        "grid_shape": [int(n) for n in shape],
        "obstacle_cells": int(occupied.sum()),
        "boxes": num_boxes,
        "floor_cells": int(floor.sum()),
        "spawn_xy": spawn,
        "spawn_clearance_m": float(clearance[si, sj]),
    }
    with open(os.path.join(out_dir, "scene.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


def _merge_rectangles(occupied: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Greedily cover the occupied cells with axis-aligned rectangles ``(i0, j0, i1, j1)``, inclusive."""
    remaining = occupied.copy()
    rects = []
    nx, ny = remaining.shape
    for i in range(nx):
        j = 0
        while j < ny:
            if not remaining[i, j]:
                j += 1
                continue
            j1 = j
            while j1 + 1 < ny and remaining[i, j1 + 1]:
                j1 += 1
            i1 = i
            while i1 + 1 < nx and remaining[i1 + 1, j : j1 + 1].all():
                i1 += 1
            remaining[i : i1 + 1, j : j1 + 1] = False
            rects.append((i, j, i1, j1))
            j = j1 + 1
    return rects


def _write_box_colliders(path: str, height: np.ndarray, origin: np.ndarray, resolution: float) -> int:
    """Write the obstacle cells as invisible static box colliders standing on the floor.

    Cells are pooled 2x2 first, which roughly thirds the box count at the cost of up to one fine cell of
    extra wall thickness. Each box is as tall as the tallest cell it covers.
    """
    nx, ny = height.shape
    pooled = np.zeros(((nx + 1) // 2, (ny + 1) // 2), dtype=np.float32)
    np.maximum.at(pooled, (np.arange(nx)[:, None] // 2, np.arange(ny)[None, :] // 2), height)
    cell = 2 * resolution
    # Pooled cell (i, j) spans fine-cell centres 2i - 0.5 .. 2i + 1.5 from the grid origin.
    base = origin - 0.5 * resolution
    rects = _merge_rectangles(pooled > 0.0)

    layer = Sdf.Layer.CreateNew(path)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Colliders")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Imageable(root.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    for k, (i0, j0, i1, j1) in enumerate(rects):
        top = float(pooled[i0 : i1 + 1, j0 : j1 + 1].max())
        size = ((i1 - i0 + 1) * cell, (j1 - j0 + 1) * cell, top)
        center = (base[0] + (i0 * cell) + size[0] / 2, base[1] + (j0 * cell) + size[1] / 2, top / 2)
        cube = UsdGeom.Cube.Define(stage, f"/Colliders/Box_{k}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(tuple(map(float, center)))
        cube.AddScaleOp().Set(tuple(map(float, size)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    layer.Save()
    return len(rects)


# Per-Gaussian array attributes and how many entries each Gaussian owns (SH: 16 for degree 3).
_SPLAT_ARRAYS = ("positions", "orientations", "scales", "opacities", "radiance:sphericalHarmonicsCoefficients")


def prune_splats(scene_path: str, out_dir: str, min_opacity: float, info: dict, bbox_margin: float = 2.0) -> str:
    """Write a copy of the scan's Gaussian splats without the near-transparent ones and far floaters.

    Scans typically hold many Gaussians that are almost invisible (low opacity) or float far outside the
    captured space. They still cost the renderer as much as visible ones. The result is cached next to
    the colliders and keeps the source prim names, so it can stand in for the source splats.
    """
    path = os.path.join(out_dir, f"splats_o{min_opacity:g}.usdc")
    stamp = f"v1|{info['source']}|{info['source_size']}|{info['source_mtime']}|{bbox_margin}"
    if os.path.isfile(path):
        cached = Sdf.Layer.FindOrOpen(path)
        if cached is not None and cached.customLayerData.get("source_stamp") == stamp:
            return path
        del cached
    source = Usd.Stage.Open(scene_path)
    xform_cache = UsdGeom.XformCache()
    # Keep Gaussians inside the collision geometry's box (plus a margin), from below the floor to above the ceiling.
    lo = np.array(info["grid_origin_xy"]) - bbox_margin
    hi = lo + np.array(info["grid_shape"]) * info["resolution"] + 2 * bbox_margin
    # Write next to the target and swap it in, so a stale copy that USD still holds open is not reused.
    tmp_path = path[: -len(".usdc")] + ".tmp.usdc"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    layer = Sdf.Layer.CreateNew(tmp_path)
    layer.customLayerData = {"source_stamp": stamp}
    stage = Usd.Stage.Open(layer)
    root = UsdGeom.Xform.Define(stage, "/Splats")
    stage.SetDefaultPrim(root.GetPrim())
    kept_total = total = 0
    for prim in source.Traverse():
        if not prim.GetTypeName().startswith("ParticleField"):
            continue
        spec = prim.GetPrimStack()[-1]
        dst_path = root.GetPath().AppendChild(prim.GetName())
        Sdf.CopySpec(spec.layer, spec.path, layer, dst_path)
        dst = stage.GetPrimAtPath(dst_path)
        opacity = np.asarray(prim.GetAttribute("opacities").Get(), dtype=np.float32)
        local = np.asarray(prim.GetAttribute("positions").Get(), dtype=np.float32)
        mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64).reshape(4, 4)
        world = local @ mat[:3, :3] + mat[3, :3]
        keep = (
            (opacity >= min_opacity)
            & np.all(world[:, :2] >= lo, axis=1)
            & np.all(world[:, :2] <= hi, axis=1)
            & (world[:, 2] >= -1.0)
            & (world[:, 2] <= 6.0)
        )
        n = len(opacity)
        for name in _SPLAT_ARRAYS:
            attr = prim.GetAttribute(name)
            values = attr.Get() if attr else None
            if values is None or len(values) == 0:
                continue
            array = np.asarray(values)
            per = len(array) // n
            filtered = array.reshape(n, per, *array.shape[1:])[keep].reshape(-1, *array.shape[1:])
            dst.GetAttribute(name).Set(type(values).FromNumpy(np.ascontiguousarray(filtered)))
        kept = world[keep]
        if len(kept):
            dst.GetAttribute("extent").Set(
                [tuple(map(float, local[keep].min(0))), tuple(map(float, local[keep].max(0)))]
            )
        kept_total += int(keep.sum())
        total += n
        print(f"[scene] {prim.GetName()}: kept {int(keep.sum())} of {n} Gaussians", flush=True)
    layer.Save()
    del stage, layer
    os.replace(tmp_path, path)
    print(
        f"[scene] pruned splats: kept {kept_total} of {total} ({100.0 * kept_total / max(total, 1):.0f}%)", flush=True
    )
    return path


def write_wrapper(scene_path: str, out_dir: str, splat_parts: int | None, min_opacity: float | None = None) -> str:
    """Write a scene layer that shows the scan and collides with the heightfield, centred on the spawn.

    The scan is referenced as is, with its own collision meshes and physics scenes deactivated, so only
    the heightfield reaches the physics model. ``splat_parts`` keeps only the first N Gaussian-splat prims.
    """
    with open(os.path.join(out_dir, "scene.json")) as f:
        info = json.load(f)
    source = Usd.Stage.Open(scene_path, Usd.Stage.LoadNone)
    default_prim = source.GetDefaultPrim()
    if not default_prim:
        raise RuntimeError(f"{scene_path} has no default prim.")
    disabled = []
    splats = []
    for prim in Usd.PrimRange(default_prim):
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.IsA(UsdPhysics.Scene):
            disabled.append(prim.GetPath())
        elif prim.GetTypeName().startswith("ParticleField"):
            splats.append(prim.GetPath())
    pruned = prune_splats(scene_path, out_dir, min_opacity, info) if min_opacity is not None else None
    if pruned is not None:
        # The pruned copy replaces every source splat prim.
        disabled.extend(splats)
    elif splat_parts is not None:
        disabled.extend(splats[splat_parts:])

    name = "scene"
    if splat_parts is not None:
        name += f"_splats{splat_parts}"
    if min_opacity is not None:
        name += f"_o{min_opacity:g}"
    name += ".usda"
    path = os.path.join(out_dir, name)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Scan")
    stage.SetDefaultPrim(root.GetPrim())
    # Put the spawn point at the world origin, where the single playback environment lives. The offset
    # sits on a child prim: the spawner overwrites the root prim's transform with its initial pose.
    sx, sy = info["spawn_xy"]
    content = UsdGeom.Xform.Define(stage, "/Scan/Content")
    content.AddTranslateOp().Set((-sx, -sy, 0.0))
    visual = stage.DefinePrim("/Scan/Content/Visual", "Xform")
    visual.GetReferences().AddReference(os.path.abspath(scene_path), default_prim.GetPath())
    for src in disabled:
        stage.OverridePrim(src.ReplacePrefix(default_prim.GetPath(), "/Scan/Content/Visual")).SetActive(False)
    if pruned is not None and splats:
        # Same parent as the source splats, so the scan's own transform still applies.
        parent = splats[0].GetParentPath().ReplacePrefix(default_prim.GetPath(), "/Scan/Content/Visual")
        holder = stage.DefinePrim(parent.AppendChild("PrunedSplats"), "Xform")
        holder.GetReferences().AddReference(os.path.abspath(pruned))
        if splat_parts is not None:
            for src in splats[splat_parts:]:
                stage.OverridePrim(holder.GetPath().AppendChild(src.name)).SetActive(False)
    colliders = stage.DefinePrim("/Scan/Content/Colliders")
    colliders.GetReferences().AddReference(os.path.abspath(os.path.join(out_dir, "colliders.usdc")))
    layer.Export(path)
    print(
        f"[scene] wrote {path}: {len(splats) if splat_parts is None else min(splat_parts, len(splats))}"
        f" of {len(splats)} splat prims, {len(disabled)} prims disabled",
        flush=True,
    )
    return path


def cache_is_valid(scene_path: str, out_dir: str, **params) -> bool:
    try:
        with open(os.path.join(out_dir, "scene.json")) as f:
            info = json.load(f)
    except (OSError, ValueError):
        return False
    if not os.path.isfile(os.path.join(out_dir, "colliders.usdc")):
        return False
    return (
        info.get("builder_version") == BUILDER_VERSION
        and info.get("source") == os.path.abspath(scene_path)
        and info.get("source_size") == os.path.getsize(scene_path)
        and info.get("source_mtime") == os.path.getmtime(scene_path)
        and all(info.get(k) == v for k, v in params.items())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="Scanned scene (USD/USDZ) with collision meshes.")
    parser.add_argument("out_dir", help="Output directory for colliders.usdc and scene.json.")
    parser.add_argument("--resolution", type=float, default=0.05, help="Heightfield cell size (m).")
    parser.add_argument("--min-height", type=float, default=0.04, help="Geometry below this is floor (m).")
    parser.add_argument("--max-height", type=float, default=1.2, help="Geometry above this is ignored (m).")
    parser.add_argument("--margin", type=float, default=1.0, help="Flat border around the scan (m).")
    parser.add_argument("--force", action="store_true", help="Rebuild even if the cache is valid.")
    parser.add_argument(
        "--splat-parts", type=int, default=None, help="Keep only the first N Gaussian-splat prims (default: all)."
    )
    parser.add_argument(
        "--splat-min-opacity",
        type=float,
        default=None,
        help="Drop Gaussians below this opacity and far outside the scan (cached copy). Speeds up rendering.",
    )
    args = parser.parse_args()
    scene = os.path.abspath(os.path.expanduser(args.scene))
    params = dict(resolution=args.resolution, min_height=args.min_height, max_height=args.max_height)
    if not args.force and cache_is_valid(scene, args.out_dir, **params):
        print(f"[scene] cache is up to date: {args.out_dir}", flush=True)
    else:
        info = build(scene, args.out_dir, margin=args.margin, **params)
        print(f"[scene] {json.dumps(info)}", flush=True)
    write_wrapper(scene, args.out_dir, args.splat_parts, args.splat_min_opacity)


if __name__ == "__main__":
    sys.exit(main())
