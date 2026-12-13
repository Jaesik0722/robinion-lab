# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration tests for the rough-terrain variant and the hip-yaw penalties."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg

from robinion_gym.tasks.velocity import mdp
from robinion_gym.tasks.velocity.velocity_env_cfg import RobinionRoughEnvCfg, RobinionVelocityEnvCfg


def test_rough_terrain_is_capped_at_15_degrees_and_3_cm():
    terrain = RobinionRoughEnvCfg().scene.ground
    assert terrain.terrain_type == "generator"
    subs = terrain.terrain_generator.sub_terrains
    assert math.isclose(sum(sub.proportion for sub in subs.values()), 1.0)
    for name in ("slope_up", "slope_down"):
        assert math.degrees(math.atan(subs[name].slope_range[1])) <= 15.0 + 1.0e-6
    bumps = sorted(sub.noise_range[1] for name, sub in subs.items() if name.startswith("rough"))
    assert bumps == [0.01, 0.02, 0.03]
    assert subs["flat"].slope_range == (0.0, 0.0)


def test_rough_task_uses_newton_contacts_and_the_real_foot_mesh():
    cfg = RobinionRoughEnvCfg()
    assert cfg.scene.robot.spawn.usd_path.endswith("robonionv2_meshfeet.usda")
    for physics in (cfg.sim.physics.newton_mjwarp, cfg.sim.physics.default):
        assert physics.solver_cfg.use_mujoco_contacts is False
        assert physics.collision_cfg is not None
    # the flat-ground task keeps its MuJoCo contacts and box soles
    flat = RobinionVelocityEnvCfg()
    assert flat.sim.physics.default.solver_cfg.use_mujoco_contacts is not False
    assert flat.scene.robot.spawn.usd_path.endswith("robonionv2.usd")


def test_rough_terrain_measures_heights_above_the_terrain():
    cfg = RobinionRoughEnvCfg()
    assert cfg.scene.height_scanner is not None
    assert cfg.rewards.pen_base_height.params["sensor_cfg"].name == "height_scanner"
    assert cfg.rewards.rew_feet_clearance.params["sensor_cfg"].name == "height_scanner"
    assert cfg.terminations.term_height.func is mdp.root_height_above_terrain_below
    assert cfg.curriculum.terrain_levels is not None
    # The flat task is unchanged.
    flat = RobinionVelocityEnvCfg()
    assert flat.scene.height_scanner is None
    assert flat.curriculum.terrain_levels is None


def test_hip_yaw_penalties_are_configured():
    cfg = RobinionVelocityEnvCfg()
    for name in ("pen_hip_yaw_deviation", "pen_hip_yaw_vel"):
        term = getattr(cfg.rewards, name)
        assert term.weight < 0.0
        assert term.params["asset_cfg"].joint_names == ".*_hip_yaw_joint"


def _env(yaw_rate: float, hip_yaw: float):
    asset = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=torch.tensor([[hip_yaw, -hip_yaw]])),
            default_joint_pos=SimpleNamespace(torch=torch.zeros(1, 2)),
            joint_vel=SimpleNamespace(torch=torch.tensor([[1.0, 1.0]])),
        )
    )
    command = torch.tensor([[0.3, 0.0, yaw_rate]])
    return SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        scene={"robot": asset},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


def test_hip_yaw_penalty_fades_out_with_the_commanded_turn():
    asset_cfg = SceneEntityCfg("robot")
    asset_cfg.joint_ids = slice(None)
    straight = mdp.joint_deviation_l1_turn_gated(_env(0.0, 0.05), "base_velocity", asset_cfg, 0.3)
    half = mdp.joint_deviation_l1_turn_gated(_env(0.15, 0.05), "base_velocity", asset_cfg, 0.3)
    turning = mdp.joint_deviation_l1_turn_gated(_env(-0.5, 0.05), "base_velocity", asset_cfg, 0.3)
    assert torch.allclose(straight, torch.tensor([0.1]))
    assert torch.allclose(half, torch.tensor([0.05]))
    assert torch.allclose(turning, torch.tensor([0.0]))
    vel = mdp.joint_vel_l2_turn_gated(_env(0.0, 0.0), "base_velocity", asset_cfg, 0.3)
    assert torch.allclose(vel, torch.tensor([2.0]))
