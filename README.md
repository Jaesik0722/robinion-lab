# robinion_gym

Isaac Lab RL tasks for the **Robinion v2** humanoid (DYNAMIXEL X-series servos, parallelogram legs).
One PPO policy learns to stand, walk in place, and follow velocity commands.
Physics runs on Newton (MJWarp) with the identified [BAM](https://github.com/Mobilizes/bam-xseries/tree/xseries) servo model.

Detailed design notes (rewards, drift fixes, push recovery, ROS 2 / IMU demos, troubleshooting): [docs/notes.md](docs/notes.md).

## Workspace layout

The project expects these sibling checkouts:

```
<workspace>/
├── robinion-lab/            # this repo
├── bam-xseries/             # branch `xseries`: servo fits in params/{xh540,xm540,xm430}
├── robinion_description/    # URDF + meshes (only needed to rebuild the USD)
└── ../IsaacLab/             # Isaac Lab with Newton + native BAM actuators
```

Isaac Lab is the upstream `isaac-sim/IsaacLab` repository at commit `9860e2bd`, which ships the
native Newton BAM actuators.

## Getting the code (Git LFS)

The robot USD assets and the trained policies (`models/*.pt`) are stored with
[Git LFS](https://git-lfs.com). Install Git LFS **before cloning**, and the files are downloaded
automatically by `git clone` and `git pull`:

```bash
sudo apt install git-lfs      # once per machine
git lfs install               # once per user
git clone https://github.com/Jaesik0722/robinion-lab.git
```

If you cloned without Git LFS, the `.usd` and `.pt` files are small text pointers (about 130 bytes)
and loading them fails. Install Git LFS as above, then run `git lfs pull` inside the repository.
"Download ZIP" on GitHub does not contain the real files either, so clone the repository instead.

## Setup

```bash
uv sync
```

Requires Linux x86_64, Python 3.12 and an NVIDIA driver `>= 595.58`.

## Tasks

| Task | Purpose |
| --- | --- |
| `RobinionGym-Velocity-Robinion` | Main task: stand / walk in place / walk (v0.6) |
| `RobinionGym-Velocity-Robinion-TorsoFixed` | Main task with the torso pitch joint locked, 14 policy joints (v0.7) |
| `RobinionGym-Velocity-Robinion-FullRange` | Fine-tune on the full command range |
| `RobinionGym-Velocity-Robinion-PushRecovery` | Fine-tune for ±0.5 m/s pushes |
| `RobinionGym-Velocity-Robinion-Rough` | Uneven terrain with the mesh foot collider |
| `RobinionGym-Velocity-Robinion-Rough-Finetune` | Rough terrain, fine-tuned from a flat-ground policy |
| `RobinionGym-WalkInPlace-Robinion` | Zero-velocity variant |

## Trained policies

| File | Task | Description |
| --- | --- | --- |
| `models/robinion-v0.6.pt` | `RobinionGym-Velocity-Robinion` | Flat ground, 3.5 cm swing-foot lift, 15 joints |
| `models/robinion-v0.7.pt` | `RobinionGym-Velocity-Robinion-TorsoFixed` | v0.6 with the torso locked, 14 joints |

Both are final RSL-RL checkpoints (iteration 11999, optimizer state included, so training can resume
from them). They are stored with Git LFS (see [Getting the code](#getting-the-code-git-lfs)).
Always play a checkpoint with its own task; the two policies have different input and output sizes.

```bash
uv run python scripts/play_control.py --checkpoint models/robinion-v0.6.pt
```

## v0.7: torso locked

v0.7 is the main task with `torso_pitch_joint` held at 0 rad. Its position limits are narrowed to
±0.001 rad at startup, so the upper body is rigid on the lower body. The policy commands and observes
14 joints instead of 15 (actor observation 56 instead of 59), and the torso deviation penalty is
dropped. Everything else is the v0.6 configuration (flat ground, 3.5 cm swing-foot lift).

```bash
# Train from scratch (about 7.5 h for 12,000 iterations on one GPU)
HEADLESS=1 uv run isaaclab train --rl_library rsl_rl --task RobinionGym-Velocity-Robinion-TorsoFixed \
    --num_envs 4096 --run_name v0.7-torso-fixed --max_iterations 12000

# Drive the trained v0.7 policy with keyboard or gamepad
uv run python scripts/play_control.py --task RobinionGym-Velocity-Robinion-TorsoFixed \
    --checkpoint models/robinion-v0.7.pt

# Push and command-tracking sweeps (CSV in logs/eval/)
HEADLESS=1 uv run python scripts/eval_robustness.py --task RobinionGym-Velocity-Robinion-TorsoFixed \
    --checkpoint models/robinion-v0.7.pt --out logs/eval/v0.7
```

On the real robot, hold the torso servo at 0 rad (or lock it mechanically) and send the policy the
14-joint vectors in the order of `TORSO_FIXED_POLICY_JOINT_NAMES` in `velocity_env_cfg.py`.

Measured against v0.6 with `eval_robustness.py` (512 robots per push size):

| | v0.6 | v0.7 |
| --- | --- | --- |
| Falls, walking, 0.5 m/s push | 0% | 0% |
| Falls, standing, 0.5 m/s push | 2.5% | 3.7% |
| Falls, standing, 0.65 m/s push | 34.6% | 31.2% |
| Top speed forward / backward / sideways (m/s) | 0.60 / 0.47 / 0.16 | 0.59 / 0.47 / 0.20 |
| Turn rate, fraction of the command | 0.96 | 0.94 |

## Train and play (main task)

```bash
HEADLESS=1 uv run isaaclab train --rl_library rsl_rl --task RobinionGym-Velocity-Robinion --num_envs 4096
uv run isaaclab play --rl_library rsl_rl --task RobinionGym-Velocity-Robinion --checkpoint latest

# Drive with keyboard / gamepad (WASD, QE turn, G stand/walk, F push, R reset)
uv run python scripts/play_control.py --checkpoint logs/rsl_rl/robinion_velocity/<run>/model_11999.pt
```

If ROS 2 is sourced in your shell, strip its environment first:
`env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= uv run ...`.

Logs and checkpoints go to `logs/rsl_rl/robinion_velocity/`.

## Scripts

| Script | Purpose |
| --- | --- |
| `play_control.py` | Teleoperate one robot with keyboard or gamepad; scripted demos, recording, scanned scenes |
| `demo_tools.py` | Scripted demo runs and MP4 recording used by `play_control.py` |
| `eval_robustness.py` | Headless push and command-tracking sweeps written to CSV |
| `build_scan_scene.py` | Build colliders and a spawn point from a scanned USD/USDZ scene |
| `record_crowd.py` | Record many robots running one policy on the training terrain |
| `view_usd.py` | Open a USD/USDZ file in the Isaac Sim GUI |
| `play_ros2.py` | Publish policy joint targets over ROS 2 |
| `play_real_imu.py` | Feed a real IMU into the policy (robot fixed in the air) |
| `test.py` | Hang the robot and move joints with sliders |
| `prepare_asset.py` | Rebuild `assets/robonionv2.usd` from the URDF |
| `pad_checkpoint_obs.py` | Widen an old checkpoint's input layer / reset its std |
| `watch_timeout_retrain.py` | Watchdog that retrains with weaker pushes |
| `sim2sim/run_sim2sim.py` | Run a policy in plain MuJoCo with Python BAM servo models |

## Code map

```
src/robinion_gym/
├── robots/robinion.py                 # articulation, BAM actuator groups, init pose
└── tasks/velocity/
    ├── velocity_env_cfg.py            # scene, obs, actions, rewards, events, curriculum
    ├── config/robinion/               # gym registration + PPO config
    └── mdp/                           # custom actions, rewards, commands, events, symmetry
sim2sim/                               # standalone MuJoCo cross-check
```

## Development

```bash
uv run pytest
uv run pre-commit run --all-files
```
