"""Scripted demo runs and MP4 recording for ``play_control.py``.

A demo replaces the keyboard/gamepad with a fixed timeline of velocity commands, so the same
showcase can be recorded again with another checkpoint or scene. ``VideoRecorder`` pipes the
viewport frames to an ffmpeg H.264 encoder and draws a caption box (title + current action) on
every frame. Frames are taken in simulation time, so the video plays at real speed even when the
recording itself runs slower than real time.
"""

from __future__ import annotations

import glob
import math
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Segment:
    """One timeline step: hold a command (m/s, rad/s) for ``duration`` seconds of simulation time."""

    duration: float
    caption: str
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    stand: bool = False
    push_at: float | None = None
    """Seconds into the segment at which a push is triggered, or ``None``."""
    push_dir: str | None = None
    """Push direction relative to the heading (forward/backward/left/right); ``None`` keeps the CLI one."""
    turn_deg: float | None = None
    """Turn in place by this many degrees with heading feedback (``wz`` is the max rate), or ``None``."""


PUSH_CAPTION = "옆에서 밀기 (외력 15 N, 0.2 s)"


def _flat_script() -> list[Segment]:
    # Speed up step by step to the 0.8 m/s limit, mix in sidesteps and turns at speed, then walk
    # backward up to 0.8 m/s. Pushes (PUSH_FORCE_N for 0.2 s) come from every side along the way.
    return [
        Segment(2.0, "서기", stand=True),
        Segment(1.5, "제자리 걷기"),
        Segment(2.5, "전진 0.2 m/s", vx=0.2),
        Segment(2.5, "전진 0.4 m/s", vx=0.4),
        Segment(2.5, "전진 0.6 m/s", vx=0.6),
        Segment(3.0, "전진 0.8 m/s", vx=0.8),
        Segment(3.0, "전진 0.8 m/s + 왼쪽에서 밀기", vx=0.8, push_at=1.0, push_dir="right"),
        Segment(3.5, "전진 0.8 m/s + 왼쪽으로 회전", vx=0.8, wz=0.5),
        Segment(3.0, "전진 0.6 m/s + 옆걸음", vx=0.6, vy=0.25),
        Segment(3.5, "전진 0.8 m/s + 오른쪽으로 회전", vx=0.8, wz=-0.5),
        Segment(3.0, "전진 0.8 m/s + 뒤에서 밀기", vx=0.8, push_at=1.0, push_dir="forward"),
        Segment(2.0, "후진 0.2 m/s", vx=-0.2),
        Segment(2.0, "후진 0.4 m/s", vx=-0.4),
        Segment(2.0, "후진 0.6 m/s", vx=-0.6),
        Segment(3.0, "후진 0.8 m/s + 오른쪽에서 밀기", vx=-0.8, push_at=1.2, push_dir="left"),
        Segment(3.0, "옆걸음 0.3 m/s + 앞에서 밀기", vy=0.3, push_at=1.0, push_dir="backward"),
        Segment(2.5, "정지 후 서기", stand=True),
    ]


def _scene_script() -> list[Segment]:
    # Out, turn around and back along the scanned corridor. The U-turn tracks the robot heading,
    # because a fixed-rate turn command under-rotates and leaves the camera facing a wall.
    return [
        Segment(2.0, "서기", stand=True),
        Segment(2.0, "제자리 걷기"),
        Segment(6.0, "전진 0.4 m/s", vx=0.4),
        Segment(4.0, f"걷는 중 {PUSH_CAPTION}", vx=0.2, push_at=1.0),
        Segment(5.0, "제자리에서 뒤로 돌기 (180°)", wz=0.6, turn_deg=180.0),
        Segment(8.0, "출발점으로 돌아오기 0.4 m/s", vx=0.4),
        Segment(2.0, "정지 후 서기", stand=True),
    ]


def _terrain_script(speed: float, length_m: float) -> list[Segment]:
    # On bumps the policy walks at roughly 2/3 of the commanded speed, so leave time to finish.
    walk_time = length_m / (0.65 * speed)
    push_t = 0.55 * walk_time
    return [
        Segment(2.0, "서기", stand=True),
        Segment(2.0, "제자리 걷기"),
        Segment(push_t, f"전진 {speed:.2f} m/s", vx=speed),
        Segment(4.0, f"전진 중 {PUSH_CAPTION}", vx=speed, push_at=1.0),
        Segment(walk_time - push_t - 4.0, f"전진 {speed:.2f} m/s", vx=speed),
        Segment(3.0, "정지 후 서기", stand=True),
    ]


# English captions (DEMO_CAPTION_LANG=en). Applied longest phrase first to the Korean captions.
_EN_CAPTIONS = (
    (" + 왼쪽에서 밀기", " + push from the left"),
    (" + 오른쪽에서 밀기", " + push from the right"),
    (" + 뒤에서 밀기", " + push from behind"),
    (" + 앞에서 밀기", " + push from the front"),
    (" + 왼쪽으로 회전", " + turn left"),
    (" + 오른쪽으로 회전", " + turn right"),
    (" + 옆걸음", " + sidestep"),
    (f"걷는 중 {PUSH_CAPTION}", "Side push while walking (15 N, 0.2 s)"),
    (f"전진 중 {PUSH_CAPTION}", "Side push while walking (15 N, 0.2 s)"),
    ("전진하며 왼쪽으로 회전", "Walk forward, turning left"),
    ("제자리에서 뒤로 돌기 (180°)", "Turn around in place (180°)"),
    ("맵 한 바퀴 돌기", "Walking a full lap of the scanned floor"),
    ("출발점 도착, 정지 후 서기", "Back at the start: stop and stand"),
    ("출발점으로 돌아오기", "Walk back to the start"),
    ("정지 후 서기", "Stop and stand"),
    ("제자리 걷기", "Walk in place"),
    ("옆걸음", "Sidestep"),
    ("후진", "Walk backward"),
    ("전진", "Walk forward"),
    ("서기", "Stand"),
    ("지형: ", "Terrain: "),
    ("요철", "Bumps"),
    ("평지", "Flat"),
)


def localize(text: str) -> str:
    """Return ``text`` in the caption language chosen by the ``DEMO_CAPTION_LANG`` variable."""
    if os.environ.get("DEMO_CAPTION_LANG", "ko") != "en":
        return text
    for ko, en in _EN_CAPTIONS:
        text = text.replace(ko, en)
    return text


# Demo terrain: one row of 6 m tiles crossed in a straight line along +y.
TERRAIN_TILE = 3.0
TERRAIN_COLUMNS = (
    ("flat", "평지"),
    ("rough_1cm", "요철 1 cm"),
    ("rough_15mm", "요철 1.5 cm"),
)


def demo_terrain_cfg(difficulty: float):
    """Return a terrain importer config with the demo tiles at a fixed difficulty in ``[0, 1]``."""
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
    from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
    from isaaclab.terrains import height_field as hf

    share = 1.0 / len(TERRAIN_COLUMNS)
    flat = dict(proportion=share, slope_range=(0.0, 0.0), platform_width=1.0)
    subs = {
        "flat": hf.HfPyramidSlopedTerrainCfg(**flat),
        "rough_1cm": hf.HfRandomUniformTerrainCfg(
            proportion=share, noise_range=(0.0, 0.01), noise_step=0.005, downsampled_scale=0.15
        ),
        "rough_15mm": hf.HfRandomUniformTerrainCfg(
            proportion=share, noise_range=(0.0, 0.015), noise_step=0.005, downsampled_scale=0.15
        ),
    }
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(TERRAIN_TILE, TERRAIN_TILE),
            border_width=4.0,
            num_rows=1,
            num_cols=len(TERRAIN_COLUMNS),
            horizontal_scale=0.05,
            vertical_scale=0.005,
            slope_threshold=None,
            use_cache=False,
            curriculum=True,
            difficulty_range=(difficulty, difficulty),
            sub_terrains=subs,
            seed=1,
        ),
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=RigidBodyMaterialBaseCfg(static_friction=0.3, dynamic_friction=0.3, restitution=0.0),
        # A light, matte surface so the slopes and bumps read through their shading on video.
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.58, 0.52), roughness=0.9),
        debug_vis=False,
    )


class ScriptedInput:
    """Feed a fixed command timeline into the play loop in place of the keyboard/gamepad."""

    def __init__(
        self,
        segments: list[Segment],
        limits,
        step_dt: float,
        state_cls,
        robot=None,
        terrain_start_y: float | None = None,
    ):
        self._state_cls = state_cls
        self._segments = segments
        self._limits = limits.detach().cpu().numpy()
        self._dt = step_dt
        self._t = 0.0
        self._robot = robot
        self._terrain_start_y = terrain_start_y
        self.total_time = sum(seg.duration for seg in segments)
        self.finished = False
        self._turn_seg: Segment | None = None
        self._turn_target = 0.0

    def _segment(self) -> tuple[Segment, float]:
        t = self._t
        for seg in self._segments:
            if t < seg.duration:
                return seg, t
            t -= seg.duration
        self.finished = True
        return self._segments[-1], self._segments[-1].duration

    def _normalize(self, value: float, axis: int) -> float:
        bound = self._limits[axis, 1] if value >= 0.0 else -self._limits[axis, 0]
        return float(np.clip(value / bound, -1.0, 1.0)) if bound > 0.0 else 0.0

    def advance(self):
        seg, t_in = self._segment()
        wz = seg.wz
        if seg.turn_deg is not None and self._robot is not None:
            yaw = float(self._robot.data.heading_w.torch[0])
            if self._turn_seg is not seg:
                self._turn_seg = seg
                self._turn_target = yaw + math.radians(seg.turn_deg)
            err = math.atan2(math.sin(self._turn_target - yaw), math.cos(self._turn_target - yaw))
            wz = float(np.clip(2.0 * err, -abs(seg.wz), abs(seg.wz)))
        state = self._state_cls(
            lin_x=self._normalize(seg.vx, 0),
            lin_y=self._normalize(seg.vy, 1),
            ang_z=self._normalize(wz, 2),
        )
        state.stand = seg.stand
        state.push = seg.push_at is not None and t_in <= seg.push_at < t_in + self._dt
        state.push_dir = seg.push_dir if state.push else None
        self._t += self._dt
        return state

    def caption(self) -> str:
        seg, _ = self._segment()
        text = seg.caption
        if self._terrain_start_y is not None and self._robot is not None:
            y = float(self._robot.data.root_pos_w.torch[0, 1]) - self._terrain_start_y
            col = int(np.clip(math.floor(y / TERRAIN_TILE + 0.5), 0, len(TERRAIN_COLUMNS) - 1))
            text = f"{text}  |  지형: {TERRAIN_COLUMNS[col][1]}"
        return localize(text)

    def debug_state(self) -> str:
        text = f"script t={self._t:.2f}s"
        if self._robot is not None:
            pos = self._robot.data.root_pos_w.torch[0].tolist()
            yaw = math.degrees(float(self._robot.data.heading_w.torch[0]))
            text += f" pos=({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}) yaw={yaw:+.0f}deg"
        return text


class PathTourInput:
    """Walk the robot along a closed route (pure pursuit) through a scanned scene, then stand.

    ``path`` holds (x, y) points in the world frame, about 0.1 m apart, starting at the robot spawn.
    The robot walks forward and steers towards a point ``lookahead`` metres ahead on the route; at
    sharp corners it turns in place first, so it never cuts a corner into a wall.
    """

    def __init__(
        self,
        path: np.ndarray,
        limits,
        step_dt: float,
        state_cls,
        robot,
        speed: float = 0.5,
        lookahead: float = 0.6,
        max_turn_rate: float = 0.8,
        stand_before: float = 2.0,
        stand_after: float = 3.0,
        caption: str = "맵 한 바퀴 돌기",
    ):
        self._path = np.asarray(path, dtype=float)
        seg = np.linalg.norm(np.diff(self._path, axis=0), axis=1)
        self._arc = np.concatenate([[0.0], np.cumsum(seg)])
        self._limits = limits.detach().cpu().numpy()
        self._dt = step_dt
        self._state_cls = state_cls
        self._robot = robot
        self._speed = speed
        self._lookahead = lookahead
        self._max_rate = max_turn_rate
        self._stand_before = stand_before
        self._stand_after = stand_after
        self._caption = caption
        self._t = 0.0
        self._idx = 0
        self._done_t: float | None = None
        self.total_time = stand_before + self._arc[-1] / (0.8 * speed) + stand_after
        self.finished = False

    def _normalize(self, value: float, axis: int) -> float:
        bound = self._limits[axis, 1] if value >= 0.0 else -self._limits[axis, 0]
        return float(np.clip(value / bound, -1.0, 1.0)) if bound > 0.0 else 0.0

    def advance(self):
        self._t += self._dt
        state = self._state_cls()
        if self._t < self._stand_before:
            state.stand = True
            return state
        if self._done_t is not None:
            state.stand = True
            self.finished = self._t - self._done_t >= self._stand_after
            return state
        pos = self._robot.data.root_pos_w.torch[0, :2].cpu().numpy()
        yaw = float(self._robot.data.heading_w.torch[0])
        # Progress only forward along the route, within a short window, so the closed loop's end
        # (which lies next to its start) is not picked up early.
        window = self._path[self._idx : self._idx + 40]
        self._idx += int(np.argmin(np.linalg.norm(window - pos, axis=1)))
        if self._idx >= len(self._path) - 3:
            self._done_t = self._t
            state.stand = True
            return state
        goal_arc = self._arc[self._idx] + self._lookahead
        goal = self._path[min(int(np.searchsorted(self._arc, goal_arc)), len(self._path) - 1)]
        err = math.atan2(goal[1] - pos[1], goal[0] - pos[0]) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        wz = float(np.clip(2.0 * err, -self._max_rate, self._max_rate))
        vx = self._speed * max(0.0, math.cos(err)) if abs(err) < math.radians(50.0) else 0.0
        # Slow down for the last metre so the robot stops on the start point.
        vx *= float(np.clip((self._arc[-1] - self._arc[self._idx]) / 1.0, 0.3, 1.0))
        state = self._state_cls(lin_x=self._normalize(vx, 0), lin_y=0.0, ang_z=self._normalize(wz, 2))
        state.stand = False
        return state

    def progress(self) -> float:
        return float(self._arc[self._idx])

    def caption(self) -> str:
        if self._t < self._stand_before:
            text = "서기"
        elif self._done_t is not None:
            text = "출발점 도착, 정지 후 서기"
        else:
            text = self._caption
        return localize(f"{text}  |  {self.progress():.0f} / {self._arc[-1]:.0f} m")

    def debug_state(self) -> str:
        pos = self._robot.data.root_pos_w.torch[0].tolist()
        yaw = math.degrees(float(self._robot.data.heading_w.torch[0]))
        return f"tour t={self._t:.2f}s s={self.progress():.1f}m pos=({pos[0]:+.2f},{pos[1]:+.2f}) yaw={yaw:+.0f}deg"


def find_ffmpeg() -> str:
    """Return an ffmpeg executable: the system one, or the copy bundled under ``.tools/ffmpeg``."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    bundled = sorted(glob.glob(os.path.join(_REPO_DIR, ".tools", "ffmpeg", "imageio_ffmpeg", "binaries", "ffmpeg-*")))
    if bundled:
        return bundled[0]
    raise FileNotFoundError(
        "ffmpeg not found. Install it with 'sudo apt install ffmpeg' or "
        "'uv pip install --target .tools/ffmpeg imageio-ffmpeg'."
    )


def _find_font() -> str | None:
    for pattern in (
        "/usr/share/fonts/**/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/**/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/**/NanumGothicBold.ttf",
        "/usr/share/fonts/**/NanumGothic.ttf",
    ):
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return hits[0]
    return None


class VideoRecorder:
    """Encode RGB frames to an H.264 MP4 with a caption box in the lower-left corner."""

    def __init__(self, path: str, width: int, height: int, fps: float, title: str = ""):
        from PIL import ImageFont

        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.path = path
        self._size = (width, height)
        self._title = title
        font_path = _find_font()
        scale = height / 1080.0
        if font_path:
            self._font_title = ImageFont.truetype(font_path, int(30 * scale))
            self._font_caption = ImageFont.truetype(font_path, int(40 * scale))
        else:
            self._font_title = self._font_caption = ImageFont.load_default()
        self._margin = int(36 * scale)
        cmd = [
            find_ffmpeg(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", path,
        ]  # fmt: skip
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, rgb: np.ndarray, caption: str = "") -> None:
        from PIL import Image, ImageDraw

        img = Image.fromarray(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8))
        if img.size != self._size:
            img = img.resize(self._size)
        if self._title or caption:
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            m = self._margin
            lines = [
                (self._title, self._font_title, (220, 220, 220, 255)),
                (caption, self._font_caption, (255, 255, 255, 255)),
            ]
            lines = [line for line in lines if line[0]]
            boxes = [draw.textbbox((0, 0), text, font=font) for text, font, _ in lines]
            width = max(b[2] - b[0] for b in boxes) + 2 * m
            height = sum(b[3] - b[1] for b in boxes) + int(m * (0.6 * (len(lines) - 1) + 1.6))
            top = img.size[1] - m - height
            draw.rounded_rectangle((m, top, m + width, top + height), radius=m // 2, fill=(0, 0, 0, 150))
            y = top + int(0.8 * m)
            for (text, font, color), box in zip(lines, boxes, strict=True):
                draw.text((2 * m, y - box[1]), text, font=font, fill=color)
                y += box[3] - box[1] + int(0.6 * m)
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        self._proc.stdin.write(img.tobytes())
        self.frames += 1

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            self._proc.stdin.close()
        self._proc.wait()
        print(f"[INFO] Video saved: {self.path} ({self.frames} frames)", flush=True)


def demo_segments(name: str, terrain_speed: float = 0.45) -> list[Segment]:
    if name == "flat":
        return _flat_script()
    if name == "scene":
        return _scene_script()
    if name == "terrain":
        # From the centre of the first tile to the centre of the last one.
        return _terrain_script(terrain_speed, TERRAIN_TILE * (len(TERRAIN_COLUMNS) - 1))
    raise ValueError(f"Unknown demo '{name}'.")
