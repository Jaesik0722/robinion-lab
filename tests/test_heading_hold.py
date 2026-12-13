# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the heading-hold reward and the yaw-rate error penalty."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg

from robinion_gym.tasks.velocity.mdp.rewards import heading_hold, yaw_rate_error_l2

DT = 0.02


class _CommandManager:
    def __init__(self, command: torch.Tensor):
        self.command = command

    def get_command(self, name: str) -> torch.Tensor:
        assert name == "base_velocity"
        return self.command


def _make(command, heading=0.0, yaw_rate=0.0):
    data = SimpleNamespace(
        heading_w=SimpleNamespace(torch=torch.tensor([heading])),
        root_ang_vel_b=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, yaw_rate]])),
    )
    asset = SimpleNamespace(data=data)
    env = SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        step_dt=DT,
        scene={"robot": asset},
        command_manager=_CommandManager(torch.tensor([command])),
    )
    return env, data


def _hold(env):
    cfg = SimpleNamespace(params={"asset_cfg": SceneEntityCfg("robot")})
    return heading_hold(cfg, env)


def _call(term, env):
    return float(term(env, command_name="base_velocity", asset_cfg=SceneEntityCfg("robot"), std=0.1)[0])


def test_heading_hold_charges_an_accumulated_slow_turn_on_a_zero_command():
    env, data = _make([0.0, 0.0, 0.0])
    term = _hold(env)
    assert _call(term, env) == 1.0
    # Turn slowly (0.08 rad/s, about 90 deg in 20 s) while the command asks for no turn.
    for _ in range(250):
        data.heading_w.torch += 0.08 * DT
        value = _call(term, env)
    assert value < 0.01


def test_heading_hold_follows_a_commanded_turn():
    env, data = _make([0.0, 0.0, 0.5])
    term = _hold(env)
    _call(term, env)
    for _ in range(250):
        data.heading_w.torch += 0.5 * DT
        value = _call(term, env)
    assert value > 0.99


def test_heading_hold_wraps_across_pi():
    env, data = _make([0.0, 0.0, 0.0], heading=math.pi - 0.01)
    term = _hold(env)
    _call(term, env)
    data.heading_w.torch[:] = -math.pi + 0.01
    assert _call(term, env) > 0.95  # 0.02 rad apart, not 2*pi


def test_heading_hold_reanchors_after_reset():
    env, data = _make([0.0, 0.0, 0.0])
    term = _hold(env)
    _call(term, env)
    data.heading_w.torch[:] = 1.0
    assert _call(term, env) < 0.01
    term.reset([0])
    assert _call(term, env) == 1.0


def test_yaw_rate_error_subtracts_the_command():
    env, _ = _make([0.0, 0.0, 0.3], yaw_rate=0.5)
    value = yaw_rate_error_l2(env, command_name="base_velocity")
    assert torch.allclose(value, torch.tensor([0.04]))
