"""Configuration checks for the torso-locked task (v0.7)."""

from robinion_gym.tasks.velocity import mdp
from robinion_gym.tasks.velocity.velocity_env_cfg import (
    POLICY_JOINT_NAMES,
    TORSO_FIXED_POLICY_JOINT_NAMES,
    RobinionTorsoFixedEnvCfg,
)


def test_torso_fixed_policy_joints_drop_only_the_torso():
    assert "torso_pitch_joint" not in TORSO_FIXED_POLICY_JOINT_NAMES
    assert TORSO_FIXED_POLICY_JOINT_NAMES == [n for n in POLICY_JOINT_NAMES if n != "torso_pitch_joint"]
    assert len(TORSO_FIXED_POLICY_JOINT_NAMES) == 14


def test_torso_fixed_cfg_actions_observations_rewards_and_lock():
    cfg = RobinionTorsoFixedEnvCfg()

    assert cfg.actions.joint_pos.joint_names == TORSO_FIXED_POLICY_JOINT_NAMES
    for term in (cfg.observations.actor.joint_pos_rel, cfg.observations.actor.joint_vel_rel):
        assert term.params["asset_cfg"].joint_names == TORSO_FIXED_POLICY_JOINT_NAMES
        assert term.params["asset_cfg"].preserve_order
    assert cfg.rewards.pen_joint_deviation_torso is None

    lock = cfg.events.lock_torso
    assert lock.func is mdp.override_joint_pos_limits
    assert lock.mode == "startup"
    assert lock.params["asset_cfg"].joint_names == "torso_pitch_joint"
    assert 0.0 < lock.params["limit"] <= 1.0e-2
