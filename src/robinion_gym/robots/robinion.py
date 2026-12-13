"""Robinion v2 humanoid: mixed Dynamixel X-series servos, parallelogram legs, 14.8 V bus."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import BamActuatorCfg, BamMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

HUMANOID_ASSETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../assets"))

##
# Actuator model
##
# The robot uses Isaac Lab's Newton-native BAM servo model with the identified fits in the sibling
# ``bam-xseries`` checkout: ``params/xh540/m5.json`` for the XH540-W270 joints,
# ``params/xm540/m5.json`` for the XM540-W270 joints, and ``params/xm430/m5.json`` for the
# XM430-W350 joints. The joint-to-servo map follows ``SERVO_JOINTS`` in MPC_Humanoid's
# ``robots/robonion_params.py``.
#
# BAM computes the firmware position loop, motor torque, and gearbox friction internally, so
# stiffness and damping are not configured here. The armature (reflected rotor inertia) is still
# a solver property and is set below from each fit.
#
# The fits' ``q_offset`` is a bench calibration offset and is not part of the servo model. Their
# identified ``command_delay`` (2.46-3.08 ms) is mapped to the 1-3 physics-step lag configured
# below. The fits do not identify a firmware current limit, so ``max_current`` is zero, which
# disables the limiter as in BAM's bench model.
#
# Native BAM requires Newton's MJWarp solver and ``SimulationCfg.use_newton_actuators=True``.
# The task's physics preset therefore defaults to Newton; PhysX cannot execute these groups.

#: X-series encoder (4096 counts/rev), firmware P-gain divisor 128, and PWM limit 885 counts.
_BAM_ERROR_GAIN = (4096.0 / (2.0 * math.pi)) / (128.0 * 885.0)


_BAM_CHECKOUT_RELATIVE_PATHS = (Path("bam-xseries"), Path("move_actuator") / "bam-xseries")


def _find_bam_params(relative_path: str) -> Path:
    """Return an identified BAM parameter file from the sibling ``bam-xseries`` checkout."""
    for parent in Path(__file__).resolve().parents:
        for checkout in _BAM_CHECKOUT_RELATIVE_PATHS:
            candidate = parent / checkout / "params" / relative_path
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"BAM parameter file not found: bam-xseries/params/{relative_path}\n"
        "Make the sibling 'bam-xseries' checkout available to robinion_gym."
    )


def _load_bam_fit(relative_path: str) -> tuple[BamMotorCfg, float]:
    """Build the native BAM motor fit and returned rotor inertia from a parameter file.

    Returns:
        The motor configuration shared by the joints of an actuator group, and the reflected rotor
        inertia [kg*m^2] used as the group's joint armature.
    """
    data = json.loads(_find_bam_params(relative_path).read_text())
    motor = BamMotorCfg(
        model=data["model"],
        kt=data["kt"],
        resistance=data["R"],
        error_gain=_BAM_ERROR_GAIN,
        max_pwm=1.0,
        max_current=0.0,
        friction_base=data["friction_base"],
        friction_viscous=data["friction_viscous"],
        friction_stribeck=data.get("friction_stribeck", 0.0),
        dtheta_stribeck=data.get("dtheta_stribeck", 1.0),
        alpha=data.get("alpha", 1.0),
        load_friction_motor=data.get("load_friction_motor", 0.0),
        load_friction_external=data.get("load_friction_external", 0.0),
        load_friction_motor_stribeck=data.get("load_friction_motor_stribeck", 0.0),
        load_friction_external_stribeck=data.get("load_friction_external_stribeck", 0.0),
        load_friction_motor_quad=data.get("load_friction_motor_quad", 0.0),
        load_friction_external_quad=data.get("load_friction_external_quad", 0.0),
    )
    return motor, float(data["armature"])


_XH540_M5_MOTOR, _XH540_ARMATURE = _load_bam_fit("xh540/m5.json")
"""XH540-W270 ``m5`` fit from ``bam-xseries/params/xh540/m5.json``."""

_XM540_M5_MOTOR, _XM540_ARMATURE = _load_bam_fit("xm540/m5.json")
"""XM540-W270 ``m5`` fit from ``bam-xseries/params/xm540/m5.json``."""

_XM430_M5_MOTOR, _XM430_ARMATURE = _load_bam_fit("xm430/m5.json")
"""XM430-W350 ``m5`` fit from ``bam-xseries/params/xm430/m5.json``."""


#: Per-environment command latency and supply-voltage spread used for actuator domain randomization.
#: The identified command delays are 2.46 ms (XH540), 2.75 ms (XM540), and 3.08 ms (XM430): 0.98, 1.10,
#: and 1.23 physics steps at the task's 400 Hz rate. 1-3 steps covers the servo and bus jitter seen on
#: hardware. The lag is held for 100 physics steps (0.25 s) with a 50% resample chance, so it changes
#: on the timescale of a gait rather than every physics step.
_BAM_MIN_DELAY = 1
_BAM_MAX_DELAY = 3
_BAM_DELAY_HOLD_PROB = 0.5
_BAM_DELAY_UPDATE_PERIOD = 100
_BAM_VIN_RANGE = (14.0, 15.5)

##
# Servo peak torque
##
# Each leg is a 5-DOF double parallelogram driven by 6 servos, one per joint below [N·m at 14.8 V]:
#   XM540-W270     12.9 -> hip yaw, torso, shoulders, elbow pitch
#   XH540-W270     11.7 -> hip roll, front thigh (hip pitch), knee, ankle pitch, ankle roll
#   XM430-W350      4.8 -> elbow yaw, head
# The loops tie the links so that ``knee_pitch = -front_thigh_pitch`` and
# ``ankle_pitch = -front_shin_pitch``. The hip-pitch DOF is driven by two servos: one at the hip
# (front thigh) and one at the knee joint, whose target the action term couples to the hip target.
# The knee-bend DOF is driven by the ankle-pitch servo. The front shin and the back thigh/shin bars
# carry no servo on the real robot and must not be commanded or driven here.
#
# The converted USD carries the URDF velocity limits, so Isaac Lab reads those automatically and
# they are not repeated here. It does not expose the URDF effort limits (the PhysX drive max force
# is unset, so the joint effort limit resolves to zero), so the effort limits are declared here.
# BAM clips its computed motor torque to these same limits.

_LEG_XH540_JOINTS = [
    ".*_hip_roll_joint",
    ".*_front_thigh_pitch_joint",
    ".*_knee_pitch_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
]
_PASSIVE_LEG_JOINTS = [
    ".*_front_shin_pitch_joint",
    ".*_back_thigh_pitch_joint",
    ".*_back_shin_pitch_joint",
]

_LEG_XH540_PEAK_TORQUE = {name: 11.7 for name in _LEG_XH540_JOINTS}

# Joints of one servo type share a BAM fit, so each type forms its own actuator group.
_XM540_JOINTS = [
    ".*_hip_yaw_joint",
    "torso_pitch_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_elbow_pitch_joint",
]
_XM430_JOINTS = [
    ".*_elbow_yaw_joint",
    "head_yaw_joint",
    "head_pitch_joint",
]

_XM540_PEAK_TORQUE = {name: 12.9 for name in _XM540_JOINTS}
_XM430_PEAK_TORQUE = {name: 4.8 for name in _XM430_JOINTS}

##
# Armature
##
# Reflected rotor inertia identified with each motor fit: 0.0340, 0.0369, and 0.0088 kg·m^2 for the
# XH540-W270, XM540-W270, and XM430-W350. It is added to the joint-space inertia to stabilize the
# joint velocities. Every servo drives its own joint, so each joint carries one servo's armature.
_LEG_XH540_ARMATURE_TABLE = {name: _XH540_ARMATURE for name in _LEG_XH540_JOINTS}
_XM540_ARMATURE_TABLE = {name: _XM540_ARMATURE for name in _XM540_JOINTS}
_XM430_ARMATURE_TABLE = {name: _XM430_ARMATURE for name in _XM430_JOINTS}

# Standing crouch of the parallelogram legs. The asset closes the linkage with loop joints, so the
# back-thigh/back-shin bars follow the links they are tied to. They are passive: they are not part of
# the action space and carry no drive. Their initial angles still match the front chain so the loop
# starts closed.
_LEG_CROUCH = 0.3  # rad

ROBINION_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{HUMANOID_ASSETS_DIR}/robonionv2.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=False,
            # The asset must not author a collision group that filters itself: USD treats
            # ``physics:filteredGroups`` as a block list, which would disable self-collisions.
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.56),
        joint_pos={
            ".*_front_thigh_pitch_joint": -_LEG_CROUCH,
            ".*_back_thigh_pitch_joint": -_LEG_CROUCH,
            ".*_knee_pitch_joint": _LEG_CROUCH,
            ".*_front_shin_pitch_joint": _LEG_CROUCH,
            ".*_back_shin_pitch_joint": _LEG_CROUCH,
            ".*_ankle_pitch_joint": -_LEG_CROUCH,
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_ankle_roll_joint": 0.0,
            "torso_pitch_joint": 0.0,
            "head_.*_joint": 0.0,
            ".*_shoulder_roll_joint": -1.4,
            ".*_shoulder_pitch_joint": 0.0,
            ".*_elbow_.*_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": BamActuatorCfg(
            joint_names_expr=_LEG_XH540_JOINTS,
            motor=_XH540_M5_MOTOR,
            kp_fw=800.0,
            vin=14.8,
            vin_range=_BAM_VIN_RANGE,
            min_delay=_BAM_MIN_DELAY,
            max_delay=_BAM_MAX_DELAY,
            delay_hold_prob=_BAM_DELAY_HOLD_PROB,
            delay_update_period=_BAM_DELAY_UPDATE_PERIOD,
            actuator_effort_limit=_LEG_XH540_PEAK_TORQUE,
            joint_effort_limit=_LEG_XH540_PEAK_TORQUE,
            armature=_LEG_XH540_ARMATURE_TABLE,
        ),
        # The front shin and the parallelogram bars are unactuated on the real robot. The loop joints
        # in the USD hold them on the driven links, so they must not receive a command or drive effort.
        "passive_bars": ImplicitActuatorCfg(
            joint_names_expr=_PASSIVE_LEG_JOINTS,
            stiffness=0.0,
            damping=0.0,
            # Zero stiffness/damping leaves these joints unactuated. The effort limits must still be
            # positive: MJWarp rejects a zero-width actuator force range when importing the model.
            actuator_effort_limit=11.7,
            joint_effort_limit=11.7,
            armature=0.0,
        ),
        "xm540": BamActuatorCfg(
            joint_names_expr=_XM540_JOINTS,
            motor=_XM540_M5_MOTOR,
            kp_fw=800.0,
            vin=14.8,
            vin_range=_BAM_VIN_RANGE,
            min_delay=_BAM_MIN_DELAY,
            max_delay=_BAM_MAX_DELAY,
            delay_hold_prob=_BAM_DELAY_HOLD_PROB,
            delay_update_period=_BAM_DELAY_UPDATE_PERIOD,
            actuator_effort_limit=_XM540_PEAK_TORQUE,
            joint_effort_limit=_XM540_PEAK_TORQUE,
            armature=_XM540_ARMATURE_TABLE,
        ),
        "xm430": BamActuatorCfg(
            joint_names_expr=_XM430_JOINTS,
            motor=_XM430_M5_MOTOR,
            kp_fw=800.0,
            vin=14.8,
            vin_range=_BAM_VIN_RANGE,
            min_delay=_BAM_MIN_DELAY,
            max_delay=_BAM_MAX_DELAY,
            delay_hold_prob=_BAM_DELAY_HOLD_PROB,
            delay_update_period=_BAM_DELAY_UPDATE_PERIOD,
            actuator_effort_limit=_XM430_PEAK_TORQUE,
            joint_effort_limit=_XM430_PEAK_TORQUE,
            armature=_XM430_ARMATURE_TABLE,
        ),
    },
)
