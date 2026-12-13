# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint position action with follower joints coupled to policy-controlled joints.

Robinion's hip-pitch DOF is driven by two servos: one at the hip (``front_thigh_pitch``) and one at
the knee joint (``knee_pitch``). The leg's parallelogram fixes ``knee_pitch = -front_thigh_pitch``,
so the knee servo is not a separate DOF. The policy only outputs the hip target, and this term
writes the knee servo target as ``-hip_target``. The real-robot controller applies the same rule.

The joint targets can also pass through a first-order low-pass filter
``target = alpha * new_target + (1 - alpha) * previous_target``. At a 50 Hz policy rate the servos
follow a target change within one step, so step-to-step chatter in the policy output shakes the
whole body. The filter removes it. The real-robot controller must apply the same filter with the
same ``alpha`` at the same rate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class CoupledJointPositionAction(JointPositionAction):
    """Joint position action that also commands follower joints as ``gain * leader_target``."""

    cfg: CoupledJointPositionActionCfg

    def __init__(self, cfg: CoupledJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        leader_columns: list[int] = []
        follower_names: list[str] = []
        gains: list[float] = []
        for follower, (leader, gain) in cfg.followers.items():
            if leader not in self._joint_names:
                raise ValueError(f"Leader joint '{leader}' of follower '{follower}' is not an action joint.")
            if follower in self._joint_names:
                raise ValueError(f"Follower joint '{follower}' must not also be an action joint.")
            leader_columns.append(self._joint_names.index(leader))
            follower_names.append(follower)
            gains.append(gain)
        follower_ids, _ = self._asset.find_joints(follower_names, preserve_order=True)
        self._follower_ids = torch.tensor(follower_ids, dtype=torch.long, device=self.device)
        self._leader_columns = torch.tensor(leader_columns, dtype=torch.long, device=self.device)
        self._follower_gains = torch.tensor(gains, dtype=torch.float, device=self.device)

        if not 0.0 < cfg.filter_alpha <= 1.0:
            raise ValueError(f"filter_alpha must be in (0, 1], got {cfg.filter_alpha}.")
        self._filtered_targets = torch.zeros_like(self._processed_actions)
        # Environments whose filter starts from the next target instead of the stale one.
        self._filter_restart = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        if self.cfg.filter_alpha >= 1.0:
            return
        alpha = self.cfg.filter_alpha
        blended = alpha * self._processed_actions + (1.0 - alpha) * self._filtered_targets
        restart = self._filter_restart.unsqueeze(-1)
        self._filtered_targets = torch.where(restart, self._processed_actions, blended)
        self._filter_restart[:] = False
        self._processed_actions = self._filtered_targets.clone()

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._filter_restart[:] = True
        else:
            self._filter_restart[env_ids] = True

    def apply_actions(self):
        super().apply_actions()
        follower_targets = self.processed_actions[:, self._leader_columns] * self._follower_gains
        self._asset.set_joint_position_target_index(target=follower_targets, joint_ids=self._follower_ids)


@configclass
class CoupledJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for :class:`CoupledJointPositionAction`."""

    class_type: type[CoupledJointPositionAction] | str = CoupledJointPositionAction

    followers: dict[str, tuple[str, float]] = {}
    """Map ``follower joint name -> (leader joint name, gain)``; follower target = gain * leader target.

    Names are exact joint names. Leaders must be action joints; followers must not be.
    """

    filter_alpha: float = 1.0
    """Weight of the new target in the low-pass filter, in (0, 1]. 1.0 disables the filter.

    The cutoff is about ``-ln(1 - alpha) * f_policy / (2 * pi)``; 0.6 at 50 Hz gives roughly 7 Hz.
    """
