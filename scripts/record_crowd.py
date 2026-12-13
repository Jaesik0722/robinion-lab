"""Record a "training scene" clip: many robots running one policy on the training terrain.

The clip shows the parallel-simulation side of training for a talk: a few hundred robots spread
over the rough-terrain grid (flat, bumps, slopes), each following its own random velocity
command and getting the random training pushes, while the camera pans slowly over the grid.

Usage (headless):
    HEADLESS=1 uv run python scripts/record_crowd.py --checkpoint <model.pt> --output crowd.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--task", default="RobinionGym-Velocity-Robinion-Rough-Finetune")
parser.add_argument("--rows", type=int, default=5, help="Terrain rows (difficulty levels).")
parser.add_argument("--cols", type=int, default=8, help="Terrain columns (terrain types).")
parser.add_argument("--per-tile", type=int, default=4, help="Robots per 6 m tile.")
parser.add_argument("--duration", type=float, default=20.0, help="Clip length in seconds.")
parser.add_argument("--warmup", type=float, default=2.0, help="Seconds simulated before recording.")
parser.add_argument("--push-interval", type=float, default=4.0, help="Mean seconds between random pushes.")
parser.add_argument("--fps", type=float, default=25.0)
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--title", default="")
parser.add_argument("--caption", default="")
parser.add_argument("--seed", type=int, default=3)
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.visualizer = ["kit"]
sys.argv = [sys.argv[0]]  # later imports parse sys.argv (Hydra); our options are already read

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import robinion_gym.tasks  # noqa: E402, F401

import demo_tools  # noqa: E402
import play_control  # noqa: E402


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    ground = env_cfg.scene.ground
    gen = ground.terrain_generator
    gen.num_rows = args.rows
    gen.num_cols = args.cols
    gen.border_width = 3.0
    ground.debug_vis = False
    # A light, matte surface so the bumps and slopes read through their shading on video.
    import isaaclab.sim as sim_utils

    ground.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.58, 0.52), roughness=0.9)
    env_cfg.scene.num_envs = args.rows * args.cols * args.per_tile
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = 1.0e4
    # Spread the robots by hand below; a curriculum update on reset would pull them back together.
    env_cfg.curriculum.terrain_levels = None
    env_cfg.events.push_robot.interval_range_s = (0.5 * args.push_interval, 1.5 * args.push_interval)
    ranges = env_cfg.commands.base_velocity.ranges
    ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (-0.2, 0.5), (-0.15, 0.15), (-0.4, 0.4)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.05
    env_cfg.commands.base_velocity.resampling_time_range = (4.0, 6.0)
    for term_cfg in vars(env_cfg.commands).values():
        if hasattr(term_cfg, "debug_vis"):
            term_cfg.debug_vis = False
    from isaaclab_visualizers.kit.kit_visualizer_cfg import KitVisualizerCfg

    from isaaclab.visualizers.visualizer_cfg import WindowCfg

    env_cfg.sim.visualizer_cfgs = KitVisualizerCfg(window=WindowCfg(size=(args.width, args.height)))

    with launch_simulation(env_cfg, args):
        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped
        policy = play_control._create_runner(env, agent_cfg, args.checkpoint)
        terrain = u.scene.terrain
        gait = u.command_manager.get_term("gait_mode") if "gait_mode" in u.command_manager.active_terms else None

        # Row r = difficulty level r, column c = terrain type c; place per_tile robots on a small
        # square around each tile centre so they do not overlap.
        n = u.num_envs
        idx = torch.arange(n, device=u.device)
        tile = idx // args.per_tile
        rows, cols = tile // args.cols, tile % args.cols
        terrain.terrain_levels[:] = rows
        terrain.terrain_types[:] = cols
        origins = terrain.terrain_origins[rows, cols].clone()
        k = idx % args.per_tile
        side = math.ceil(math.sqrt(args.per_tile))
        spacing = 1.6
        origins[:, 0] += (k % side - (side - 1) / 2) * spacing
        origins[:, 1] += (k // side - (side - 1) / 2) * spacing
        terrain.env_origins[:] = origins
        obs, _ = env.reset()

        viz = next(v for v in u.sim.visualizers if v.cfg.backend.visualizer_type == "kit")
        record_every = max(1, round(1.0 / (args.fps * u.step_dt)))
        recorder = demo_tools.VideoRecorder(
            args.output, args.width, args.height, 1.0 / (record_every * u.step_dt), title=args.title
        )
        # Camera: slow pan along the terrain columns from a raised oblique view.
        all_origins = terrain.terrain_origins.reshape(-1, 3)
        x_lo, x_hi = float(all_origins[:, 0].min()), float(all_origins[:, 0].max())
        y_lo, y_hi = float(all_origins[:, 1].min()), float(all_origins[:, 1].max())
        print(f"[crowd] {n} robots, grid x {x_lo:.1f}..{x_hi:.1f} y {y_lo:.1f}..{y_hi:.1f}", flush=True)

        warm = int(args.warmup / u.step_dt)
        total = int(args.duration / u.step_dt)
        torch.set_grad_enabled(False)
        for i in range(warm + total):
            if gait is not None:
                gait._command[:] = 1.0
            obs, _, _, _ = env.step(policy(obs))
            if i < warm:
                continue
            a = (i - warm) / max(1, total - 1)
            # Pan along y (terrain types) while slowly pushing in.
            ty = y_lo + (y_hi - y_lo) * (0.1 + 0.8 * a)
            tx = 0.5 * (x_lo + x_hi)
            eye = (tx - (x_hi - x_lo) * 0.55 - 6.0 + 4.0 * a, ty - 6.0, 9.0 - 2.5 * a)
            target = (tx - 2.0, ty, 0.0)
            u.sim.set_camera_view(eye, target)
            if (i - warm) % record_every == 0:
                recorder.write(viz.render_rgb_array(), args.caption)
        recorder.close()
        print(f"[crowd] wrote {args.output}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
