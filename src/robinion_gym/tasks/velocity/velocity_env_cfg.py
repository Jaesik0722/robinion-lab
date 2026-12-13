# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import (
    projected_gravity,
)
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains import height_field as hf
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

from isaaclab_tasks.utils import PresetCfg

from robinion_gym.robots import ROBINION_CFG
from robinion_gym.robots.robinion import HUMANOID_ASSETS_DIR

from . import mdp

##
# Physics presets
##


@configclass
class RobinionPhysicsCfg(PresetCfg):
    """Physics backend presets for the robinion velocity environment."""

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=128,
            nconmax=32,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
        ),
        num_substeps=1,
        debug_mode=False,
    )
    # BAM actuators only run through the Newton-native path, so Newton is the default backend.
    default: NewtonCfg = newton_mjwarp


##
# Scene definition
##


@configclass
class RobinionVelocitySceneCfg(InteractiveSceneCfg):
    """Configuration for the robinion velocity scene."""

    # Ground plane. MuJoCo combines two contact friction coefficients with max(), so the ground
    # sits at the lower bound of the trained range and the foot shapes (randomized per environment)
    # set the effective friction. Keeping the ground fixed also avoids a shared, non-per-env
    # material on a single plane.
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(100.0, 100.0),
            physics_material=RigidBodyMaterialBaseCfg(
                static_friction=0.3,
                dynamic_friction=0.3,
                restitution=0.0,
            ),
        ),
    )

    # robot
    robot: ArticulationCfg = ROBINION_CFG

    # Downward ray-caster under the base; only the rough-terrain variant sets it.
    height_scanner: RayCasterCfg | None = None

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )

    # sensors
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )
    # Left-leg bodies filtered against right-leg bodies. This lets the leg termination distinguish
    # an opposite-leg hit from a leg touching the ground or torso.
    leg_contact = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/.*/"
            "(left_(hip|front_thigh|back_thigh|knee|front_shin|back_shin)[^/]*)$"
        ),
        filter_prim_paths_expr=[
            (
                "{ENV_REGEX_NS}/Robot/.*/"
                "(right_(hip|front_thigh|back_thigh|knee|front_shin|back_shin)[^/]*)$"
            )
        ],
        history_length=3,
    )


##
# MDP settings
##


# Joints the policy commands and observes, in a fixed order shared with the real-robot controller.
# Each leg has 5 DOF: hip yaw, hip roll, hip pitch (front thigh), knee bend (driven by the ankle-pitch
# servo through the shin parallelogram) and ankle roll. The knee-joint servo assists hip pitch; its
# target is coupled to the hip target by the action term. Head and elbows hold their default pose.
POLICY_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_front_thigh_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_front_thigh_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "torso_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
]

# Servo-driven joints whose targets follow a policy joint: knee_pitch = -front_thigh_pitch.
COUPLED_JOINTS = {
    "left_knee_pitch_joint": ("left_front_thigh_pitch_joint", -1.0),
    "right_knee_pitch_joint": ("right_front_thigh_pitch_joint", -1.0),
}


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.CoupledJointPositionActionCfg(
        asset_name="robot",
        joint_names=POLICY_JOINT_NAMES,
        preserve_order=True,
        followers=COUPLED_JOINTS,
        # Full normalized action range is 1.2 rad. The policy needs this range for
        # balance-recovery steps; the std cap and floor keep exploration from running away,
        # so the clip is a guardrail rather than the primary gait constraint.
        scale=1.0,
        use_default_offset=True,
        # Low-pass the joint targets (cutoff ~7 Hz at 50 Hz). Without it the 50 Hz policy learned
        # a 25 Hz step-to-step chatter while standing that the servos follow and that shakes the
        # body. The real-robot controller must apply the same filter.
        filter_alpha=0.6,
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP"""

    # One run trains all three behaviors: stand (0), walk in place (1 + zero velocity), and walk
    # (1 + nonzero velocity). The mode is resampled on the same period as the velocity command so
    # the policy sees mode changes; lengthen it to keep one mode per episode. It is declared first
    # so the command manager resamples it before the velocity command reads it in the same step.
    gait_mode = mdp.GaitModeCommandCfg(
        resampling_time_range=(10.0, 10.0),
        walk_probability=0.5,
    )

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        # A fraction of walk-mode environments gets the whole velocity command zeroed by the
        # command generator. Those environments walk in place; the rest translate. The gait mode
        # above overrides the command to zero in stand mode.
        rel_standing_envs=0.15,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        gait_command_name="gait_mode",
        push_event_name="push_robot",
        position_filter_time_constant=1.0,
        # The policy's broad tracking kernel can settle at roughly 60% of the commanded speed
        # without losing much reward. A tight threshold then lowers the level before the policy
        # ever experiences the high-speed commands, locking the curriculum near 0.3 m/s. Allow
        # more error so the level can reach the play range; pen_commanded_speed_error supplies
        # the fine-grained speed pressure.
        good_err_threshold=0.3,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.4), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.25, 0.25)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.8, 0.8), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.625, 0.625)
        ),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class ActorCfg(ObsGroup):
        """Observations for actor group."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        projected_gravity = ObsTerm(
            func=projected_gravity, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        # Only servo joints the policy commands: the passive front shin and bars have no encoder.
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINT_NAMES, preserve_order=True)},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINT_NAMES, preserve_order=True)},
            scale=0.1,
            noise=Unoise(n_min=-0.1, n_max=0.1),
        )
        gait_phase = ObsTerm(
            func=mdp.gait_phase, params={"period": 0.4, "offset": [0.0, 0.5]}
        )
        last_action = ObsTerm(func=mdp.last_action)
        gait_mode = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "gait_mode"}
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True

    # observation groups
    actor: ActorCfg = ActorCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observation for critic group."""

        base_height = ObsTerm(func=mdp.base_pos_z)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=projected_gravity)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1)
        gait_phase = ObsTerm(
            func=mdp.gait_phase, params={"period": 0.4, "offset": [0.0, 0.5]}
        )
        last_action = ObsTerm(func=mdp.last_action)
        gait_mode = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "gait_mode"}
        )
        base_lin_pos = ObsTerm(func=mdp.base_lin_pos, params={"command_name": "base_velocity"})

    # privileged observations
    critic: CriticCfg = CriticCfg()


# Push strength (base velocity change, m/s) used in training: the curriculum ramps from no push up
# to this range. The cap is the level the latest from-scratch run had reached at iteration 10k
# (0.4 m/s * 7/12); beyond it the shove overwhelmed the walking gait and survival dropped. The event
# default is kept on the same value so a rollout without the curriculum (play mode, tests) never
# shoves the robot harder than the policy was trained for. With the ~8 kg robot, 0.2333 m/s over the
# 0.2 s push is about 9 N. Note that play_control's manual push defaults to 2.5 * mass = 0.5 m/s
# (about 20 N); pass --push-force 9 to reproduce the training shove.
_PUSH_VELOCITY_RANGE: dict[str, tuple[float, float]] = {
    "x": (-0.35, 0.35),
    "y": (-0.35, 0.35),
}


@configclass
class EventCfg:
    """Configuration for events."""

    # Set the hard knee lower limit to 0 rad at startup; the zero-width range is deterministic.
    knee_pitch_lower_limit = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_pitch_joint"]),
            "lower_limit_distribution_params": (0.0, 0.0),
            "operation": "abs",
            "distribution": "uniform",
        },
    )

    reset_all = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    # Foot contact randomization. The ground plane is fixed at 0.3, so the sampled foot friction
    # is the effective foot-ground friction. Torsional/rolling friction model sole spin and roll,
    # and the stiffness/damping pair randomizes the MuJoCo contact solref.
    foot_contact = EventTerm(
        func=mdp.randomize_foot_contact,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "friction_range": (0.3, 1.2),
            "torsional_friction_range": (0.0, 0.1),
            "rolling_friction_range": (0.0, 0.1),
            "solref_time_constant_range": (0.01, 0.04),
            "solref_damping_ratio_range": (0.7, 1.3),
        },
    )

    # Mass and inertia are sampled independently so the policy sees both payload and inertia
    # mismatches. Mass stays within +-15%, inertia within +-20%.
    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "recompute_inertia": False,
        },
    )
    randomize_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "inertia_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "diagonal_only": True,
        },
    )

    # BAM strength/gain/friction randomization. Command latency and supply-voltage spread are
    # configured on the actuator groups in the robot asset (shared drive settings).
    randomize_actuator = EventTerm(
        func=mdp.randomize_bam_actuator,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "kp_scale_range": (0.8, 1.2),
            "max_effort_scale_range": (0.85, 1.15),
            "friction_scale_range": (0.85, 1.15),
        },
    )

    # force-based shove: the term runs every step and schedules its own pushes
    push_robot = EventTerm(
        func=mdp.push_robot_by_force,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": dict(_PUSH_VELOCITY_RANGE),
            "duration_s": 0.2,
            "push_interval_range_s": (4.0, 6.0),
            # Posture terms read this window and switch off while the robot is being shoved and
            # for a short settle period afterwards, so it can step instead of fighting the pose.
            "recovery_s": 1.5,
            "debug_vis": True,
            "force_arrow_scale": 0.05,
        },
    )

    reset_non_finite = EventTerm(
        func=mdp.reset_non_finite_envs,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # override_upper_arm_limits = EventTerm(
    #     func=mdp.override_joint_pos_limits,
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot", joint_names=[".*_upper_arm:0", ".*_upper_arm:2"]
    #         ),
    #         "limit": 0.3,
    #     },
    # )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    rew_track_lin_vel = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=3.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )

    rew_track_ang_vel = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )

    # The tracking kernels are broad, so persistent lateral and yaw tracking errors are cheap and
    # the policy can slowly crab or curve. These low-pass filtered penalties are active for every
    # walking command, not only pure straight commands: the error is measured relative to the
    # command, so backward, sideways, diagonal, and turning travel are all covered. Gating them to
    # pure straight commands left them inactive for ~99% of sampled commands, so drift accumulated
    # mostly untrained (backward travel was the worst because its command range is smaller).
    pen_straight_line_drift = RewTerm(
        func=mdp.straight_line_drift,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "time_constant": 1.0,
            "command_threshold": 0.05,
            "push_event_name": "push_robot",
        },
    )

    # Unlike the lateral drift term, the yaw drift term also covers walk-in-place and standing
    # commands (threshold below zero keeps it always active). Gated off below 0.05, nothing but the
    # broad yaw tracking kernel held the heading while walking in place, and the policy turned up to
    # ~170 deg in 20 s on a zero command. The commanded yaw rate is still subtracted, so commanded
    # turns are not charged.
    pen_straight_line_yaw_drift = RewTerm(
        func=mdp.straight_line_yaw_drift,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "time_constant": 1.0,
            "command_threshold": -1.0,
            "push_event_name": "push_robot",
        },
    )
    # The policy twisted the hip yaw joints back and forth every step while walking straight or in
    # place (v11: 2-3 deg std, up to 8 deg). Straight and in-place walking need no hip yaw, so hold
    # it at the default pose unless a turn is commanded; the gate fades out by 0.3 rad/s of
    # commanded yaw rate so turns keep the hip yaw they need.
    pen_hip_yaw_deviation = RewTerm(
        func=mdp.joint_deviation_l1_turn_gated,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_yaw_joint"),
            "turn_rate_scale": 0.3,
            "push_event_name": "push_robot",
        },
    )
    pen_hip_yaw_vel = RewTerm(
        func=mdp.joint_vel_l2_turn_gated,
        weight=-0.1,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_yaw_joint"),
            "turn_rate_scale": 0.3,
            "push_event_name": "push_robot",
        },
    )

    pen_commanded_speed_error = RewTerm(
        func=mdp.commanded_speed_tracking,
        weight=-2.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "time_constant": 1.0,
            "command_threshold": 0.1,
            "deadband": 0.02,
            "push_event_name": "push_robot",
        },
    )

    rew_alive = RewTerm(func=mdp.is_alive, weight=0.5)

    pen_termination = RewTerm(func=mdp.is_terminated, weight=-20.0)

    rew_stand_still = RewTerm(
        func=mdp.stand_still_drift,
        weight=0.75,
        params={
            "command_name": "base_velocity",
            "std": 0.05,
            "time_constant": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "push_event_name": "push_robot",
        },
    )

    rew_stand_init_pose = RewTerm(
        func=mdp.stand_init_pose_l1,
        weight=5.0,
        params={
            "gait_command_name": "gait_mode",
            "std": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "push_event_name": "push_robot",
        },
    )

    pen_stand_feet_air = RewTerm(
        func=mdp.stand_feet_air,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "gait_command_name": "gait_mode",
            "push_event_name": "push_robot",
        },
    )

    rew_feet_gait = RewTerm(
        func=mdp.feet_gait,
        weight=2.0,
        params={
            "period": 0.4,
            "offset": [0.0, 0.5],
            "swing_center": 0.25,
            "swing_period": 0.4,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "gait_command_name": "gait_mode",
        },
    )

    rew_feet_stance = RewTerm(
        func=mdp.feet_stance,
        weight=2.0,
        params={
            "period": 0.4,
            "offset": [0.0, 0.5],
            "swing_center": 0.25,
            "swing_period": 0.4,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "gait_command_name": "gait_mode",
        },
    )

    # Reward the swing foot for planting ahead of the base AND past the other foot, which is what
    # turns the trailing leg's "catch up" step into a real step that passes the leader. The
    # base-relative placement alone is one-sided, so a leading leg could reach far out while the
    # other only caught up under the body and both still scored full; this showed up as an
    # asymmetric stride when walking backwards. The projection on the commanded direction makes
    # the requirement identical for forward, backward, and sideways travel. A 0.04 m placement at
    # 0.4 m/s over the 0.4 s cycle gives the ~0.08 m step spacing of a symmetric walk.
    rew_feet_step_length = RewTerm(
        func=mdp.feet_step_length,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "target_offset": 0.04,
            "std": 0.02,
            "command_name": "base_velocity",
            "gait_command_name": "gait_mode",
        },
    )

    # Swing-foot lift of the sole (v0.6). The foot link origin sits ~5.5 cm above the sole when the
    # foot is planted, so it is subtracted and ``min_height`` reads directly as the lift. Before
    # v0.6 the target was 0.075 m on the origin (~2 cm of lift) with std 0.05, which barely paid
    # for a shortfall; v0.4/v0.5 lift 1.4-2.2 cm. With std 0.001 a swing foot 1 cm short costs
    # ~10% of the term and 2 cm short ~33%.
    rew_feet_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "min_height": 0.035,
            "height_offset": 0.055,
            "std": 0.001,
            "tanh_mult": 2.0,
            "gait_command_name": "gait_mode",
        },
    )

    rew_arm_swing = RewTerm(
        func=mdp.arm_swing_gait,
        weight=1.5,
        params={
            "period": 0.4,
            # The right shoulder-pitch axis is -Y and the left is +Y, so the same joint-space
            # target already produces contralateral (natural) arm swing. A 0.5 phase offset gives
            # the arms opposite joint targets and makes both arms move in the same world direction.
            "offset": [0.0, 0.0],
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*shoulder_pitch_joint"),
            "amplitude": 0.2,
            "std": 0.1,
            "phase_offset": math.pi,
            "gait_command_name": "gait_mode",
        },
    )

    pen_base_height = RewTerm(
        func=mdp.base_height_l1,
        weight=-10.0,
        params={"target_height": 0.535},
    )
    pen_lin_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    pen_ang_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.5)
    # Raised from -0.25 (tuned for 200 Hz): at 50 Hz each step-to-step change reaches the servos.
    pen_action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1.0)
    pen_joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    pen_joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    pen_ankle_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_ankle_roll_joint"]
            ),
            "push_event_name": "push_robot",
        },
    )
    pen_ankle_vel = RewTerm(
        func=mdp.joint_vel_l2_gated,
        weight=-0.01,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_ankle_roll_joint"]
            ),
            "push_event_name": "push_robot",
        },
    )
    pen_joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1_gated,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names="torso_pitch_joint"),
            "push_event_name": "push_robot",
        },
    )
    pen_arm_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*elbow.*|.*shoulder.*"),
            "push_event_name": "push_robot",
        },
    )
    pen_arm_wide = RewTerm(
        func=mdp.joint_deviation_l1_gated,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*shoulder_roll_joint"),
            "push_event_name": "push_robot",
        },
    )
    pen_dof_joint_pos = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    pen_flat_orientation = RewTerm(func=mdp.base_rp_l1, weight=-10.0)

    pen_feet_slide = RewTerm(
        func=mdp.feet_slide_gated,
        weight=-3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot.*"),
            "push_event_name": "push_robot",
        },
    )
    pen_feet_yaw_diff = RewTerm(
        func=mdp.feet_yaw_diff,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*")},
    )
    pen_feet_yaw_mean = RewTerm(
        func=mdp.feet_yaw_mean,
        weight=-4.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*")},
    )
    pen_feet_yaw_l1 = RewTerm(
        func=mdp.feet_yaw_l1,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*"),
            "command_name": "base_velocity",
            "full_gate_vel": 0.3,
        },
    )
    pen_feet_distance = RewTerm(
        func=mdp.feet_distance,
        weight=-5.0,
        params={
            "left_foot_cfg": SceneEntityCfg("robot", body_names="left_foot.*"),
            "right_foot_cfg": SceneEntityCfg("robot", body_names="right_foot.*"),
            "target_distance": 0.12,
            "command_name": "base_velocity",
            "full_gate_vel": 0.3,
            "push_event_name": "push_robot",
        },
    )

    pen_self_collision = RewTerm(
        func=mdp.is_terminated_term,
        weight=-1e6,
        params={"term_keys": ["term_upper_body_collision", "term_leg_leg_collision"]},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    term_timeout = DoneTerm(func=mdp.time_out, time_out=True)
    term_height = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.3}
    )
    term_upper_body_collision = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    ".*elbow.*",
                    ".*shoulder.*",
                    ".*gripper.*",
                    ".*upper_body.*",
                    ".*lower_body.*",
                    ".*head.*",
                ],
            ),
            "threshold": 1.0,
        },
    )
    # Legs only terminate on an opposite-leg hit; ground and torso contacts are left to the
    # height and upper-body terms.
    term_leg_leg_collision = DoneTerm(
        func=mdp.leg_leg_contact,
        params={
            "sensor_cfg": SceneEntityCfg("leg_contact"),
            "threshold": 1.0,
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # Stage the push disturbance: the full shove arrives before a from-scratch policy can recover
    # from it (every episode then ends at its first push), so start with no shove and ramp to the
    # capped range. The ramp is keyed on environment (policy) steps: 24 steps = 1 iteration at the
    # 50 Hz policy rate, so 48000 steps is ~2000 iterations of unperturbed gait learning and
    # 192000 steps is ~8000 iterations to reach the cap. v12 raised the cap from 0.23 to 0.35 m/s
    # (about 1.5x) for a sturdier gait; earlier runs lost survival at much stronger shoves.
    # Progress is logged under "Curriculum/push_velocity_ramp".
    push_velocity_ramp = CurrTerm(
        func=mdp.push_velocity_range_ramp,
        params={
            "event_name": "push_robot",
            "initial_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0)},
            "final_range": dict(_PUSH_VELOCITY_RANGE),
            "start_step": 48000,
            "end_step": 192000,
        },
    )
    # Terrain row curriculum; only the rough-terrain variant sets it.
    terrain_levels: CurrTerm | None = None


##
# Environment configuration
##


@configclass
class RobinionVelocityEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: RobinionVelocitySceneCfg = RobinionVelocitySceneCfg(
        num_envs=4096, env_spacing=4.0
    )
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # 400 Hz physics, 50 Hz policy. The low policy rate keeps the real loop latency (bus read,
        # inference, bus write) and OS jitter a small fraction of the control period for sim2real.
        self.decimation = 8
        self.episode_length_s = 30
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.sim.physics = RobinionPhysicsCfg()
        # Native BAM actuator groups replace the USD drives through Newton's actuator path.
        self.sim.use_newton_actuators = True
        # tick the contact sensors with the physics step so contacts between policy steps are kept
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.leg_contact.update_period = self.sim.dt

    def play_mode(self) -> None:
        """Play-mode overrides: play with the full velocity command range and the trained push force."""
        super().play_mode()
        # use the full command range instead of the curriculum's initial level
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        # skip the push ramp but keep the shove at the strength the curriculum reaches in training;
        # removing the term alone would leave the event at its default range, which the policy has
        # never seen
        push_ramp = self.curriculum.push_velocity_ramp
        if push_ramp is not None:
            self.events.push_robot.params["velocity_range"] = dict(
                push_ramp.params["final_range"]
            )
        self.curriculum.push_velocity_ramp = None


@configclass
class RobinionFullRangeEnvCfg(RobinionVelocityEnvCfg):
    """Fine-tuning variant that trains on the full play-mode command envelope from step one.

    The command-range level is runtime state and is not stored in the RSL-RL checkpoint, so a
    resumed run otherwise restarts at level 0 and spends hundreds of seconds re-ramping before it
    sees the 0.4-0.6 m/s commands that play mode exposes. This variant pins the sampled ranges to
    ``limit_ranges`` (the same envelope play mode uses) and sets ``initial_level`` to match.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        cmd = self.commands.base_velocity
        # Assign the same object so the level interpolation stays constant at the full range.
        cmd.ranges = cmd.limit_ranges
        cmd.initial_level = 1.0


# Policy joints with the torso locked: the same order as POLICY_JOINT_NAMES without torso pitch.
TORSO_FIXED_POLICY_JOINT_NAMES = [name for name in POLICY_JOINT_NAMES if name != "torso_pitch_joint"]


@configclass
class RobinionTorsoFixedEnvCfg(RobinionVelocityEnvCfg):
    """Base task with the torso pitch joint locked at its default pose (v0.7).

    The policy no longer commands or observes torso pitch, so it has 14 joints instead of 15. The
    joint's position limits are narrowed to +/-0.001 rad around the default at startup, which makes the
    upper body rigid on the lower body, and its servo keeps holding the default target. The torso
    deviation penalty is dropped because the joint cannot move. The real robot must hold the torso
    servo at 0 rad (or lock it mechanically) and send the policy the same 14-joint vectors.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.joint_names = TORSO_FIXED_POLICY_JOINT_NAMES
        actor = self.observations.actor
        for term in (actor.joint_pos_rel, actor.joint_vel_rel):
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=TORSO_FIXED_POLICY_JOINT_NAMES, preserve_order=True
            )
        self.rewards.pen_joint_deviation_torso = None
        self.events.lock_torso = EventTerm(
            func=mdp.override_joint_pos_limits,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="torso_pitch_joint"), "limit": 1.0e-3},
        )

@configclass
class RobinionWalkInPlaceEnvCfg(RobinionVelocityEnvCfg):
    """Zero-velocity specialization of the merged task.

    The robot never translates. The walk/stand bit selects between walking in place (1) and
    standing still (0), while the sampled velocity command stays zero in both modes. The parent
    task already contains all three behaviors; this variant is useful for training or playing the
    in-place gait without translational commands.
    """

    def __post_init__(self) -> None:
        super().__post_init__()

        # The robot never translates: the mode selects walking in place versus standing.
        cmd = self.commands.base_velocity
        cmd.ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        )
        cmd.limit_ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        )
        cmd.rel_standing_envs = 0.0


@configclass
class RobinionPushRecoveryEnvCfg(RobinionVelocityEnvCfg):
    """Push-recovery fine-tune for 99% survival in stand and walk modes.

    Play mode uses ``limit_ranges`` for velocity commands, so this variant trains at that same
    envelope instead of relying on the level curriculum to reach it. The push is held at 0.5 m/s
    (above the 0.4 m/s target) so the policy keeps a margin at the deployment strength. The base
    configuration's posture terms are gated on the push recovery mask from the event term.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        # Train on the same command envelope that play mode uses. Assigning the same object also
        # makes the level interpolation constant, so resuming cannot fall back to level 0.
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        # Constant shove; the warm-start checkpoint already trained through 1.0 m/s.
        self.curriculum.push_velocity_ramp = None
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
        }


@configclass
class RobinionRoughEnvCfg(RobinionVelocityEnvCfg):
    """Velocity task on uneven ground with the real foot shape (v12).

    * Terrain: Isaac Lab height-field generator, 10 difficulty rows x 16 columns of 6 m tiles:
      flat, random rough ground with 1, 2 and 3 cm bumps (separate columns, because the random
      uniform terrain ignores the difficulty), and pyramid slopes up and down whose angle grows with
      the row up to 15 degrees. An environment that survives its episode moves one row up and one
      that falls moves one row down.
    * Contacts: Newton's own collision pipeline instead of MuJoCo's. MuJoCo contacts against a
      height field or terrain mesh ejected the robot and collapsed training; Newton's pipeline is
      stable on both and was also faster.
    * Feet: the URDF foot mesh (convex hull) collides instead of the flat sole box of the training
      asset (``assets/robonionv2_meshfeet.usda``); every other link keeps its box.

    The base height reward, the swing-foot clearance reward, the height termination, and the
    critic's base height are measured above the terrain from a downward ray-caster under the base.
    The actor observations are unchanged, so the policy deploys without a height scan.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        max_slope = math.tan(math.radians(15.0))
        self.scene.ground = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                size=(6.0, 6.0),
                border_width=10.0,
                num_rows=10,
                num_cols=16,
                horizontal_scale=0.05,
                vertical_scale=0.005,
                slope_threshold=None,
                use_cache=False,
                curriculum=True,
                sub_terrains={
                    "flat": hf.HfPyramidSlopedTerrainCfg(proportion=0.125, slope_range=(0.0, 0.0), platform_width=1.0),
                    "rough_1cm": hf.HfRandomUniformTerrainCfg(
                        proportion=0.125, noise_range=(0.0, 0.01), noise_step=0.005, downsampled_scale=0.15
                    ),
                    "rough_2cm": hf.HfRandomUniformTerrainCfg(
                        proportion=0.125, noise_range=(0.0, 0.02), noise_step=0.005, downsampled_scale=0.15
                    ),
                    "rough_3cm": hf.HfRandomUniformTerrainCfg(
                        proportion=0.125, noise_range=(0.0, 0.03), noise_step=0.005, downsampled_scale=0.15
                    ),
                    "slope_up": hf.HfPyramidSlopedTerrainCfg(
                        proportion=0.25, slope_range=(0.0, max_slope), platform_width=1.0
                    ),
                    "slope_down": hf.HfInvertedPyramidSlopedTerrainCfg(
                        proportion=0.25, slope_range=(0.0, max_slope), platform_width=1.0
                    ),
                },
            ),
            max_init_terrain_level=2,
            collision_group=-1,
            physics_material=RigidBodyMaterialBaseCfg(static_friction=0.3, dynamic_friction=0.3, restitution=0.0),
            debug_vis=False,
        )
        self.scene.robot.spawn.usd_path = os.path.join(HUMANOID_ASSETS_DIR, "robonionv2_meshfeet.usda")
        # Feet on bumps and slope seams make more contacts than on the plane; the flat-ground
        # buffers (32 contacts, 128 constraint rows per world) overflowed on uneven ground.
        self.sim.physics = RobinionPhysicsCfg()
        for physics in (self.sim.physics.newton_mjwarp, self.sim.physics.default):
            physics.solver_cfg.nconmax = 128
            physics.solver_cfg.njmax = 512
            physics.solver_cfg.use_mujoco_contacts = False
            physics.collision_cfg = NewtonCollisionPipelineCfg()
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/lower_body_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.6, 0.6]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
            update_period=self.decimation * self.sim.dt,
        )
        scanner = SceneEntityCfg("height_scanner")
        self.rewards.pen_base_height.params["sensor_cfg"] = scanner
        self.rewards.rew_feet_clearance.params["sensor_cfg"] = scanner
        self.terminations.term_height = DoneTerm(
            func=mdp.root_height_above_terrain_below,
            params={"minimum_height": 0.3, "sensor_cfg": scanner},
        )
        self.observations.critic.base_height = ObsTerm(
            func=mdp.base_height_above_terrain, params={"sensor_cfg": scanner}
        )
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_survival)
        # Spawn on the flat platform at the centre of each terrain tile.
        self.events.reset_all.params["pose_range"]["x"] = (-0.1, 0.1)
        self.events.reset_all.params["pose_range"]["y"] = (-0.1, 0.1)


@configclass
class RobinionRoughFinetuneEnvCfg(RobinionRoughEnvCfg):
    """Rough-terrain task for fine-tuning a policy that already walks on flat ground (v12-ft).

    Training v12 from scratch on the rough terrain converged to stepping in place: the robot
    survived and climbed the terrain levels but moved at ~0.06 m/s for a 0.6 m/s command. Starting
    from the flat-ground v11 policy keeps its walking gait. v11 was trained with pushes up to
    0.233 m/s, so the push ramp starts there and reaches the v12 cap of 0.35 m/s within the first
    2,000 iterations instead of waiting 2,000 iterations and ramping over 6,000.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        ramp = self.curriculum.push_velocity_ramp.params
        ramp["initial_range"] = {"x": (-0.2333, 0.2333), "y": (-0.2333, 0.2333)}
        ramp["start_step"] = 0
        ramp["end_step"] = 24 * 2000
