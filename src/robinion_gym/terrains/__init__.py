# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrains built from box primitives."""

from .box_terrain import BoxTerrainImporter, BoxTerrainImporterCfg, build_box_terrain

__all__ = ["BoxTerrainImporter", "BoxTerrainImporterCfg", "build_box_terrain"]
