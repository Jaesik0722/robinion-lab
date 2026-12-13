"""Run a trained Robinion walking policy in plain MuJoCo with BAM servo models (sim2sim).

The controller below is written the way the real-robot controller has to be: it rebuilds the
policy observation from raw sensor-like signals (base orientation and angular velocity, servo
encoders), runs the actor MLP at 50 Hz, low-pass filters the joint targets and couples the knee
servo to the hip servo. It does not import Isaac Lab, so a mismatch between this and the training
environment shows up as a behaviour difference here first, not on the hardware.

Usage (from the repository root)::

    .venv/bin/python -m sim2sim.run_sim2sim --checkpoint logs/rsl_rl/.../model_15998.pt
    .venv/bin/python -m sim2sim.run_sim2sim --checkpoint ... --video logs/sim2sim.mp4
    .venv/bin/python -m sim2sim.run_sim2sim --checkpoint ... --viewer      # interactive window
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import re
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from bam.model import load_model
from bam.mujoco import MujocoController

from . import robinion_mujoco as rm

#: Policy action/observation joint order (``POLICY_JOINT_NAMES`` in the task config).
POLICY_JOINTS = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_front_thigh_pitch_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_yaw_joint", "right_hip_roll_joint", "right_front_thigh_pitch_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "torso_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
]
#: Servo targets that follow a policy joint: knee_pitch = -front_thigh_pitch.
COUPLED = {"left_knee_pitch_joint": ("left_front_thigh_pitch_joint", -1.0),
           "right_knee_pitch_joint": ("right_front_thigh_pitch_joint", -1.0)}

POLICY_DT = 0.02
DECIMATION = 8
ACTION_CLIP = 1.2
ACTION_SCALE = 1.0
FILTER_ALPHA = 0.6
GAIT_PERIOD = 0.4
GAIT_OFFSETS = (0.0, 0.5)
ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.1
BAM_KP = 800.0
BAM_VIN = 14.8
BAM_ERROR_GAIN = (4096.0 / (2.0 * math.pi)) / (128.0 * 885.0)
ROOT_BODY = "lower_body_link"


@dataclass
class Segment:
    duration: float
    name: str
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    stand: bool = False
    push: tuple[float, float] | None = None
    """(time into the segment [s], force [N] towards the robot's left) or None."""


DEFAULT_SCRIPT = [
    Segment(2.0, "stand", stand=True),
    Segment(2.0, "walk in place"),
    Segment(4.0, "forward 0.3", vx=0.3),
    Segment(4.0, "forward 0.6", vx=0.6),
    Segment(4.0, "forward 0.8", vx=0.8),
    Segment(4.0, "turn left 0.5", vx=0.3, wz=0.5),
    Segment(3.0, "sidestep 0.25", vy=0.25),
    Segment(4.0, "backward 0.4", vx=-0.4),
    Segment(4.0, "backward 0.8", vx=-0.8),
    Segment(4.0, "push 15 N while walking", vx=0.3, push=(1.0, 15.0)),
    Segment(4.0, "stop and stand", stand=True),
]


class Actor(torch.nn.Module):
    def __init__(self, state_dict: dict):
        super().__init__()
        sizes = [state_dict[f"mlp.{i}.weight"].shape for i in (0, 2, 4, 6)]
        layers = []
        for i, (out_f, in_f) in enumerate(sizes):
            layers.append(torch.nn.Linear(in_f, out_f))
            if i < 3:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)
        self.mlp.load_state_dict({k[4:]: v for k, v in state_dict.items() if k.startswith("mlp.")})

    @torch.no_grad()
    def forward(self, obs: np.ndarray) -> np.ndarray:
        return self.mlp(torch.as_tensor(obs, dtype=torch.float32)).numpy()


class Sim2Sim:
    def __init__(self, checkpoint: str, foot_friction: float, delay_steps: int):
        self.model, self.data = rm.build_model(foot_friction=foot_friction)
        m = self.model
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.actor = Actor(ckpt["actor_state_dict"])
        self.stand_actor: Actor | None = None

        self.root = m.body(ROOT_BODY).id
        self.policy_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in POLICY_JOINTS])
        self.policy_dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in POLICY_JOINTS])
        self.default = np.array([rm.default_joint_pos(n) for n in POLICY_JOINTS])

        # One BAM controller per servo type, holding every actuator of that type.
        self.controllers = []
        self.servo_names = [m.actuator(i).name for i in range(m.nu)]
        for _, (pattern, fit, _) in rm.SERVO_GROUPS.items():
            names = [n for n in self.servo_names if re.fullmatch(pattern, n)]
            bam = load_model(os.path.join(rm.REPO_DIR.parent, "bam-xseries", "params", fit))
            bam.actuator.kp = BAM_KP
            bam.actuator.vin = BAM_VIN
            bam.actuator.error_gain = BAM_ERROR_GAIN
            bam.actuator.max_pwm = 1.0
            self.controllers.append(MujocoController(bam, names, m, self.data))
        # Command delay of the servo bus/firmware, in physics steps (training: 1-3).
        self.delay = collections.deque(maxlen=delay_steps + 1)
        self.push_force = np.zeros(3)
        self.push_left = 0.0

    # --- robot interface (what the real controller reads and writes) -------------------------
    def base_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Angular velocity and gravity direction in the base frame (what the IMU provides).

        Read them from the free joint state, which ``mj_step`` has just integrated. ``data.xmat`` and
        ``data.cvel`` (and so ``mj_objectVelocity``) still describe the state *before* the last step,
        and in this stiff, loop-closed model that stale angular velocity differs by more than 1 rad/s
        within one 2.5 ms step. The root link ``lower_body_link`` is welded to ``base_link`` with an
        identity transform, so the free joint frame is the policy's base frame.
        """
        quat = self.data.qpos[3:7]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        return self.data.qvel[3:6].copy(), rot.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def encoders(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[self.policy_qadr].copy(), self.data.qvel[self.policy_dadr].copy()

    def write_targets(self, policy_targets: np.ndarray) -> None:
        targets = {n: rm.default_joint_pos(n) for n in self.servo_names}
        targets.update(dict(zip(POLICY_JOINTS, policy_targets)))
        for follower, (leader, gain) in COUPLED.items():
            targets[follower] = gain * targets[leader]
        self.current_targets = targets

    # -----------------------------------------------------------------------------------------
    def reset(self) -> None:
        rm.reset_pose(self.model, self.data)
        for c in self.controllers:
            c.reset()
        self.delay.clear()
        self.last_action = np.zeros(len(POLICY_JOINTS))
        self.filtered = None
        self.step_count = 0

    def physics_step(self) -> None:
        # The servos see the target written ``delay_steps`` physics steps ago.
        self.delay.append(self.current_targets)
        targets = self.delay[0]
        for c in self.controllers:
            for name in c.actuator:
                c.set_q_target(name, targets[name])
            c.update()
        self.data.xfrc_applied[self.root, :3] = self.push_force if self.push_left > 0.0 else 0.0
        self.push_left -= self.model.opt.timestep
        mujoco.mj_step(self.model, self.data)

    def observation(self, command: np.ndarray, gait_mode: float) -> np.ndarray:
        ang_vel, gravity = self.base_state()
        q, dq = self.encoders()
        t = self.step_count * POLICY_DT
        phase = (t % GAIT_PERIOD) / GAIT_PERIOD
        gait = []
        for off in GAIT_OFFSETS:
            p = (phase + off) % 1.0
            gait += [math.sin(2 * math.pi * p), math.cos(2 * math.pi * p)]
        return np.concatenate([
            ang_vel * ANG_VEL_SCALE, gravity, command, q - self.default, dq * JOINT_VEL_SCALE,
            gait, self.last_action, [gait_mode],
        ]).astype(np.float32)

    def policy_step(self, command: np.ndarray, stand: bool) -> None:
        gait_mode = 0.0 if stand else 1.0
        if stand:
            command = np.zeros(3)
        obs = self.observation(command, gait_mode)
        actor = self.stand_actor if (stand and self.stand_actor is not None) else self.actor
        action = np.clip(actor(obs), -ACTION_CLIP, ACTION_CLIP)
        self.last_action = action
        target = self.default + ACTION_SCALE * action
        self.filtered = target if self.filtered is None else FILTER_ALPHA * target + (1 - FILTER_ALPHA) * self.filtered
        self.write_targets(self.filtered)
        for _ in range(DECIMATION):
            self.physics_step()
        self.step_count += 1

    def push(self, force_left: float, duration: float = 0.2) -> None:
        w, x, y, z = self.data.qpos[3:7]
        heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.push_force = force_left * np.array([-math.sin(heading), math.cos(heading), 0.0])
        self.push_left = duration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stand-checkpoint", default=None, help="Actor used while standing (gait mode 0).")
    parser.add_argument("--foot-friction", type=float, default=0.7)
    parser.add_argument("--delay-steps", type=int, default=2, help="Servo command delay in 400 Hz steps.")
    parser.add_argument("--video", default=None, help="Write an MP4 of the run (offscreen, MUJOCO_GL=egl).")
    parser.add_argument("--width", type=int, default=1920, help="Video width.")
    parser.add_argument("--height", type=int, default=1080, help="Video height.")
    parser.add_argument("--viewer", action="store_true", help="Show the run in the MuJoCo viewer.")
    args = parser.parse_args()

    sim = Sim2Sim(args.checkpoint, args.foot_friction, args.delay_steps)
    if args.stand_checkpoint:
        sim.stand_actor = Actor(torch.load(args.stand_checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"])
    sim.reset()
    m, d = sim.model, sim.data

    renderer = writer = viewer = None
    if args.video:
        import glob
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg") or sorted(glob.glob(str(rm.REPO_DIR / ".tools/ffmpeg/imageio_ffmpeg/binaries/ffmpeg-*")))[0]
        renderer = mujoco.Renderer(m, height=args.height, width=args.width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.root
        cam.distance, cam.elevation, cam.azimuth = 2.0, -15.0, 135.0
        writer = subprocess.Popen(
            [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{args.width}x{args.height}", "-r", "25",
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", args.video],
            stdin=subprocess.PIPE,
        )
    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(m, d)

    fell = False
    foot_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot_roll_link") for side in ("left", "right")]
    print(f"{'segment':26s} {'cmd vx vy wz':>16s} {'actual vx vy wz':>18s} {'height':>7s} {'feet_w':>7s}")
    for seg in DEFAULT_SCRIPT:
        n = int(round(seg.duration / POLICY_DT))
        vels, heights, widths = [], [], []
        for k in range(n):
            if seg.push and k == int(round(seg.push[0] / POLICY_DT)):
                sim.push(seg.push[1])
            sim.policy_step(np.array([seg.vx, seg.vy, seg.wz]), seg.stand)
            if k >= n // 2:
                w, x, y, z = d.qpos[3:7]
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                vx_w, vy_w = d.qvel[0], d.qvel[1]
                vels.append([math.cos(yaw) * vx_w + math.sin(yaw) * vy_w, -math.sin(yaw) * vx_w + math.cos(yaw) * vy_w, d.qvel[5]])
                heights.append(d.qpos[2])
                dl = d.xpos[foot_ids[0]] - d.xpos[foot_ids[1]]
                widths.append(-math.sin(yaw) * dl[0] + math.cos(yaw) * dl[1])
            if d.qpos[2] < 0.3:
                fell = True
            if renderer is not None and k % 2 == 0:
                renderer.update_scene(d, cam)
                writer.stdin.write(renderer.render().tobytes())
            if viewer is not None:
                viewer.sync()
        v = np.mean(vels, axis=0)
        print(f"{seg.name:26s} {seg.vx:+5.2f}{seg.vy:+5.2f}{seg.wz:+5.2f}  {v[0]:+5.2f} {v[1]:+5.2f} {v[2]:+5.2f}  {np.mean(heights):6.3f}  {np.mean(widths):6.3f}"
              + ("  FELL" if fell else ""))
        if fell:
            break
    if writer is not None:
        writer.stdin.close()
        writer.wait()
    print("RESULT:", "fell" if fell else "completed without falling")


if __name__ == "__main__":
    main()
