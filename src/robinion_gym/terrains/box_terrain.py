# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Uneven terrain built from static box colliders.

With MuJoCo contacts, Newton collides a triangle mesh as its convex hull, and its heightfield
contacts proved unstable for this robot: on near-flat heightfield tiles a policy that never falls
on the plane fell hundreds of times and bodies were ejected metres upward. Box contacts are
stable, so the terrain is assembled from boxes instead:

* ``flat``: one box whose top is at ``z = 0``.
* ``rough``: a grid of square blocks with random top heights (small steps and bumps).
* ``bowl``: an inverted pyramid. Four slabs tilted up toward the tile edges plus a bottom
  platform; their union is the bowl surface because the bowl height is the maximum of the four
  planes. The rim is at ``z = 0`` so neighbouring tiles meet without a step, and a robot walking
  out of the centre climbs and one walking in descends.

Rows are difficulty levels (block height and slope grow with the row), columns are terrain types,
and the per-tile spawn origins plug into the standard terrain-level curriculum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass


@dataclass
class _Box:
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    # rotation about z, then tilt about the box's local y axis (radians)
    yaw: float = 0.0
    tilt: float = 0.0


def build_box_terrain(cfg: BoxTerrainImporterCfg, seed: int = 0) -> tuple[list[_Box], np.ndarray]:
    """Lay out the terrain boxes and the per-tile spawn origins.

    Returns:
        The boxes and the spawn origins, shape ``(num_rows, num_cols, 3)``.
    """
    rng = np.random.default_rng(seed)
    size = cfg.tile_size
    half = size / 2.0
    num_cols = sum(cfg.columns.values())
    num_rows = cfg.num_rows
    origins = np.zeros((num_rows, num_cols, 3))
    boxes: list[_Box] = []
    kinds = [kind for kind, count in cfg.columns.items() for _ in range(count)]
    max_slope = math.tan(math.radians(cfg.max_slope_deg))
    thickness = cfg.thickness

    for row in range(num_rows):
        difficulty = row / max(num_rows - 1, 1)
        for col, kind in enumerate(kinds):
            cx = (row + 0.5) * size
            cy = (col + 0.5) * size
            if kind == "flat":
                boxes.append(_Box((cx, cy, -thickness / 2), (size, size, thickness)))
                origins[row, col] = (cx, cy, 0.0)
            elif kind == "rough":
                n = int(round(size / cfg.block_size))
                block = size / n
                max_height = cfg.min_block_height + difficulty * (cfg.max_block_height - cfg.min_block_height)
                heights = rng.uniform(0.0, max_height, size=(n, n))
                for i in range(n):
                    for j in range(n):
                        top = heights[i, j]
                        bx = cx - half + (i + 0.5) * block
                        by = cy - half + (j + 0.5) * block
                        boxes.append(_Box((bx, by, top - thickness / 2), (block, block, thickness)))
                mid = n // 2
                origins[row, col] = (cx, cy, float(heights[mid - 1 : mid + 1, mid - 1 : mid + 1].max()))
            elif kind == "bowl":
                slope = difficulty * max_slope
                angle = math.atan(slope)
                platform = cfg.platform_width / 2.0
                depth = slope * (half - platform)
                boxes.append(_Box((cx, cy, -depth - thickness / 2), (size, size, thickness)))
                if slope > 0.0:
                    length = size / math.cos(angle)
                    # top surface of the +x slab at the tile centre: -depth + slope * (0 - platform)
                    top_center = -depth - slope * platform
                    normal_x, normal_z = -math.sin(angle), math.cos(angle)
                    for k in range(4):
                        yaw = k * math.pi / 2.0
                        ox = -(thickness / 2) * normal_x
                        oz = top_center - (thickness / 2) * normal_z
                        wx = cx + ox * math.cos(yaw)
                        wy = cy + ox * math.sin(yaw)
                        boxes.append(_Box((wx, wy, oz), (length, size, thickness), yaw=yaw, tilt=angle))
                origins[row, col] = (cx, cy, -depth)
            else:
                raise ValueError(f"Unknown box terrain type '{kind}'.")

    # flat border around the whole grid
    total_x, total_y = num_rows * size, num_cols * size
    border = cfg.border_width
    for center, extent in (
        ((-border / 2, total_y / 2), (border, total_y + 2 * border)),
        ((total_x + border / 2, total_y / 2), (border, total_y + 2 * border)),
        ((total_x / 2, -border / 2), (total_x, border)),
        ((total_x / 2, total_y + border / 2), (total_x, border)),
    ):
        boxes.append(_Box((center[0], center[1], -thickness / 2), (extent[0], extent[1], thickness)))
    return boxes, origins


class BoxTerrainImporter(TerrainImporter):
    """Terrain importer that authors :func:`build_box_terrain` as static box colliders."""

    def __init__(self, cfg: BoxTerrainImporterCfg):
        import isaaclab.sim as sim_utils

        self.cfg = cfg
        self.device = sim_utils.SimulationContext.instance().device
        self.terrain_prim_paths = []
        self.terrain_origins = None
        self.env_origins = None
        self._terrain_flat_patches = {}

        boxes, origins = build_box_terrain(cfg, seed=cfg.seed)
        self._author_boxes(boxes)
        self.configure_env_origins(origins)
        self.set_debug_vis(self.cfg.debug_vis)

    def _author_boxes(self, boxes: list[_Box]) -> None:
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        root = f"{self.cfg.prim_path}/terrain"
        UsdGeom.Xform.Define(stage, self.cfg.prim_path)
        UsdGeom.Xform.Define(stage, root)
        material_path = f"{self.cfg.prim_path}/physicsMaterial"
        self.cfg.physics_material.func(material_path, self.cfg.physics_material)
        material = UsdShade.Material(stage.GetPrimAtPath(material_path))
        color = Gf.Vec3f(*self.cfg.color)
        for index, box in enumerate(boxes):
            cube = UsdGeom.Cube.Define(stage, Sdf.Path(f"{root}/box_{index}"))
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([color])
            xform = UsdGeom.Xformable(cube)
            xform.AddTranslateOp().Set(Gf.Vec3d(*box.center))
            xform.AddRotateZOp().Set(math.degrees(box.yaw))
            # Positive tilt raises the box's +x end: a negative rotation about local +y.
            xform.AddRotateYOp().Set(-math.degrees(box.tilt))
            xform.AddScaleOp().Set(Gf.Vec3f(*box.size))
            prim = cube.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
        self.terrain_prim_paths.append(root)

    def configure_env_origins(self, origins: np.ndarray | torch.Tensor | None = None):
        if origins is not None and isinstance(origins, np.ndarray):
            origins = torch.from_numpy(origins)
        super().configure_env_origins(origins)


@configclass
class BoxTerrainImporterCfg(TerrainImporterCfg):
    """Configuration for :class:`BoxTerrainImporter`."""

    class_type: type = BoxTerrainImporter
    terrain_type: str = "generator"
    visual_material: object = None
    tile_size: float = 6.0
    num_rows: int = 10
    # terrain type -> number of columns
    columns: dict = {"flat": 3, "rough": 5, "bowl": 8}
    border_width: float = 10.0
    thickness: float = 0.5
    block_size: float = 0.5
    min_block_height: float = 0.01
    max_block_height: float = 0.03
    max_slope_deg: float = 15.0
    platform_width: float = 1.0
    seed: int = 0
    color: tuple = (0.45, 0.45, 0.45)
