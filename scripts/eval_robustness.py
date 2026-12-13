"""Measure push robustness and combined-command tracking of a trained Robinion policy.

Two tests run headless on many robots in parallel, with the automatic push event and command
resampling turned off so every robot sees exactly the scripted condition:

* **Push sweep**: for each gait (stand, walk forward) and push size, every robot settles, is shoved
  once for ``--push-duration`` seconds and then has ``--recover-s`` seconds to recover. The push is
  sized as a base velocity change ``dv`` (m/s), the same unit as the training push range, so a
  ``dv`` maps to a force of ``mass * dv / duration`` (``robinion-play`` pushes 2.5 x mass N for
  0.2 s, i.e. dv = 0.5 m/s). The push direction is spread evenly over the robots relative to their
  heading. A robot that hits a termination (fall, self collision) counts as fallen.
* **Command tracking**: robots are split into groups, one per command (single axes and
  combinations, at full and half scale of the trained limits). After a settle period the mean
  base-frame velocity over the measuring window is compared with the command.

Results are printed and written as CSV next to ``--out`` (``<out>_push.csv`` and
``<out>_cmd.csv``).

.. code-block:: bash

    HEADLESS=1 uv run python scripts/eval_robustness.py --checkpoint models/robinion-v0.6.pt \
        --out logs/eval/v0.6
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robinion_gym.tasks  # noqa: F401

# Command set for the tracking test, as fractions of the trained (negative, positive) limits.
# Order: (forward, left, turn-left).
COMMANDS = {
    "forward": (1.0, 0.0, 0.0),
    "backward": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "turn": (0.0, 0.0, 1.0),
    "fwd+turn": (1.0, 0.0, 1.0),
    "fwd+left": (1.0, 1.0, 0.0),
    "back+turn": (-1.0, 0.0, 1.0),
    "back+left": (-1.0, 1.0, 0.0),
    "left+turn": (0.0, 1.0, 1.0),
    "fwd+left+turn": (1.0, 1.0, 1.0),
    "half fwd+turn": (0.5, 0.0, 0.5),
    "half fwd+left": (0.5, 0.5, 0.0),
    "half left+turn": (0.0, 0.5, 0.5),
    "half fwd+left+turn": (0.5, 0.5, 0.5),
    "half back+turn": (-0.5, 0.0, 0.5),
    "half back+left": (-0.5, 0.5, 0.0),
}


class Harness:
    """Drive every robot with a fixed gait and velocity command and step the policy."""

    def __init__(self, env: RslRlVecEnvWrapper, policy, robot):
        self.env = env
        self.policy = policy
        self.robot = robot
        un = env.unwrapped
        self.vel_term = un.command_manager.get_term("base_velocity")
        self.gait_term = un.command_manager.get_term("gait_mode")
        self.dt = un.step_dt
        self.n = un.num_envs
        self.device = un.device
        self.cmd = torch.zeros(self.n, 3, device=self.device)
        self.walk = torch.ones(self.n, device=self.device)
        self.obs = None
        self.body_mass = robot.data.body_mass.torch.clone()  # (n, bodies)

    def _write_commands(self) -> None:
        self.gait_term._command[:, 0] = self.walk
        self.gait_term.time_left[:] = 1.0e9
        self.vel_term.vel_command_b[:] = self.cmd
        self.vel_term.time_left[:] = 1.0e9
        self.vel_term._zero_vel_env[:] = False

    def reset(self) -> None:
        self.obs, _ = self.env.reset()
        self._write_commands()
        self.obs = self.env.get_observations()

    def step(self, num_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step ``num_steps`` policy steps.

        Returns:
            Per-robot fallen flag, summed base twist (vx, vy, wz) over the steps, and the number
            of steps each robot spent upright (the twist is summed only over those).
        """
        fallen = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        twist_sum = torch.zeros(self.n, 3, device=self.device)
        upright = torch.zeros(self.n, device=self.device)
        for _ in range(num_steps):
            self._write_commands()
            actions = self.policy(self.obs)
            self.obs, _, dones, extras = self.env.step(actions)
            time_outs = extras.get("time_outs", torch.zeros_like(dones))
            fallen |= dones.bool() & ~time_outs.bool()
            ok = ~fallen
            twist = torch.cat(
                [self.robot.data.root_lin_vel_b.torch[:, :2], self.robot.data.root_ang_vel_b.torch[:, 2:3]], dim=1
            )
            twist_sum[ok] += twist[ok]
            upright += ok.float()
        return fallen, twist_sum, upright

    def set_push(self, force_dir_w: torch.Tensor | None, dv: float, duration: float) -> None:
        """Apply (or clear, with ``None``) a per-body push force of ``mass * dv / duration``."""
        forces = torch.zeros(self.n, self.body_mass.shape[1], 3, device=self.device)
        if force_dir_w is not None:
            forces[:, :, :2] = self.body_mass.unsqueeze(-1) * (dv / duration) * force_dir_w[:, None, :]
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces,
            torques=torch.zeros_like(forces),
            body_ids=None,
            env_ids=torch.arange(self.n, dtype=torch.int32, device=self.device),
            is_global=True,
        )


def run_push_sweep(h: Harness, args) -> list[dict]:
    rows = []
    num_dirs = args.push_directions
    rel_angle = (torch.arange(h.n, device=h.device) % num_dirs).float() * (2.0 * math.pi / num_dirs)
    settle = round(args.settle_s / h.dt)
    push_steps = max(1, round(args.push_duration / h.dt))
    recover = round(args.recover_s / h.dt)
    gaits = {"stand": (0.0, 0.0), "walk": (1.0, args.walk_speed)}
    for gait, (walk, speed) in gaits.items():
        for dv in args.push_dv:
            h.walk[:] = walk
            h.cmd[:] = 0.0
            h.cmd[:, 0] = speed
            h.reset()
            pre_fallen, _, _ = h.step(settle)
            heading = h.robot.data.heading_w.torch
            ang = heading + rel_angle
            direction = torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
            h.set_push(direction, dv, push_steps * h.dt)
            f1, _, _ = h.step(push_steps)
            h.set_push(None, dv, push_steps * h.dt)
            f2, _, _ = h.step(recover)
            valid = ~pre_fallen
            fallen = (f1 | f2) & valid
            # per direction class: front (0), side (90/270), back (180) and the diagonals
            deg = torch.round(torch.rad2deg(rel_angle)).long() % 360
            row = {
                "gait": gait,
                "dv_mps": dv,
                "force_N": round(float(h.body_mass[0].sum()) * dv / (push_steps * h.dt), 1),
                "robots": int(valid.sum()),
                "fall_rate": round(float(fallen.sum()) / max(1, int(valid.sum())), 3),
            }
            for name, sel in {
                "front": deg == 0,
                "back": deg == 180,
                "side": (deg == 90) | (deg == 270),
                "diag": (deg % 90) != 0,
            }.items():
                m = sel & valid
                row[f"fall_{name}"] = round(float((fallen & m).sum()) / max(1, int(m.sum())), 3)
            row["pre_push_falls"] = int(pre_fallen.sum())
            rows.append(row)
            print(
                f"[PUSH] {gait:5s} dv={dv:.2f} m/s ({row['force_N']:.1f} N): fall {row['fall_rate']:.1%} "
                f"(front {row['fall_front']:.0%}, back {row['fall_back']:.0%}, side {row['fall_side']:.0%}, "
                f"diag {row['fall_diag']:.0%})",
                flush=True,
            )
    h.set_push(None, 0.0, 1.0)
    return rows


def run_command_sweep(h: Harness, args) -> list[dict]:
    lim = h.vel_term.cfg.limit_ranges
    neg = torch.tensor([lim.lin_vel_x[0], lim.lin_vel_y[0], lim.ang_vel_z[0]], device=h.device)
    pos = torch.tensor([lim.lin_vel_x[1], lim.lin_vel_y[1], lim.ang_vel_z[1]], device=h.device)
    names = list(COMMANDS)
    group = torch.arange(h.n, device=h.device) % len(names)
    frac = torch.tensor([COMMANDS[k] for k in names], device=h.device)[group]
    cmd = torch.where(frac >= 0.0, frac * pos, -frac * neg)
    h.walk[:] = 1.0
    h.cmd[:] = cmd
    h.reset()
    f0, _, _ = h.step(round(args.cmd_settle_s / h.dt))
    f1, twist_sum, upright = h.step(round(args.cmd_measure_s / h.dt))
    fallen = f0 | f1
    mean_twist = twist_sum / upright.clamp(min=1.0).unsqueeze(1)
    rows = []
    for i, name in enumerate(names):
        m = group == i
        ok = m & ~fallen
        c = cmd[m][0]
        a = mean_twist[ok].mean(dim=0) if ok.any() else torch.full((3,), float("nan"), device=h.device)
        row = {
            "command": name,
            "cmd_vx": round(float(c[0]), 3),
            "cmd_vy": round(float(c[1]), 3),
            "cmd_wz": round(float(c[2]), 3),
            "act_vx": round(float(a[0]), 3),
            "act_vy": round(float(a[1]), 3),
            "act_wz": round(float(a[2]), 3),
            "robots": int(m.sum()),
            "fall_rate": round(float((fallen & m).sum()) / int(m.sum()), 3),
        }
        for axis in ("vx", "vy", "wz"):
            cv = row[f"cmd_{axis}"]
            row[f"ratio_{axis}"] = round(row[f"act_{axis}"] / cv, 2) if abs(cv) > 1e-6 else ""
        rows.append(row)
        print(
            f"[CMD] {name:20s} cmd ({row['cmd_vx']:+.2f}, {row['cmd_vy']:+.2f}, {row['cmd_wz']:+.2f}) -> "
            f"act ({row['act_vx']:+.2f}, {row['act_vy']:+.2f}, {row['act_wz']:+.2f})  fall {row['fall_rate']:.0%}",
            flush=True,
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] Wrote {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Push robustness and command tracking evaluation.")
    parser.add_argument("--task", type=str, default="RobinionGym-Velocity-Robinion")
    parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint file.")
    parser.add_argument("--out", type=str, required=True, help="Output prefix for the CSV files.")
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--mesh-feet", action=argparse.BooleanOptionalAction, default=True,
                        help="Collide the feet with the URDF foot mesh, as robinion-play does.")
    parser.add_argument("--push-dv", type=float, nargs="+", default=[0.2, 0.35, 0.5, 0.65, 0.8],
                        help="Push sizes as base velocity change in m/s.")
    parser.add_argument("--push-duration", type=float, default=0.2)
    parser.add_argument("--push-directions", type=int, default=8)
    parser.add_argument("--walk-speed", type=float, default=0.3, help="Forward command during walking pushes.")
    parser.add_argument("--settle-s", type=float, default=3.0)
    parser.add_argument("--recover-s", type=float, default=3.0)
    parser.add_argument("--cmd-settle-s", type=float, default=2.0)
    parser.add_argument("--cmd-measure-s", type=float, default=6.0)
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument("--skip-cmd", action="store_true")
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)

    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=True, overrides=hydra_args)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 1.0e4
    env_cfg.rewards = None
    if getattr(env_cfg, "events", None) is not None and hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    for term_cfg in vars(env_cfg.commands).values():
        if hasattr(term_cfg, "debug_vis"):
            term_cfg.debug_vis = False
    if args.mesh_feet:
        from robinion_gym.robots.robinion import HUMANOID_ASSETS_DIR

        env_cfg.scene.robot.spawn.usd_path = os.path.join(HUMANOID_ASSETS_DIR, "robonionv2_meshfeet.usda")

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(os.path.abspath(args.checkpoint))
        policy = runner.get_inference_policy(device=str(env.unwrapped.device))
        robot = env.unwrapped.scene["robot"]
        print(f"[INFO] Checkpoint: {args.checkpoint}  robots: {args.num_envs}  "
              f"mass {float(robot.data.body_mass.torch[0].sum()):.2f} kg", flush=True)
        h = Harness(env, policy, robot)
        out = Path(args.out)
        with torch.inference_mode():
            if not args.skip_push:
                _write_csv(out.with_name(out.name + "_push.csv"), run_push_sweep(h, args))
            if not args.skip_cmd:
                _write_csv(out.with_name(out.name + "_cmd.csv"), run_command_sweep(h, args))
        env.close()


if __name__ == "__main__":
    main()
