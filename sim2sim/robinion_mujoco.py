"""Build a plain MuJoCo model of Robinion v2 from the robot's URDF (``robinion_description``).

This is the sim2sim counterpart of ``scripts/prepare_asset.py``: it starts from the same URDF the
training USD was converted from, but builds the model with MuJoCo's own URDF importer and adds what
the URDF cannot express, the same way the USD fix-ups do:

* a free joint on the root (``base_link``, welded to ``lower_body_link``),
* the four parallelogram loop closures as stiff ``connect`` equalities,
* a flat box sole under each foot in place of the rounded foot mesh,
* one torque motor per servo; the servo itself (firmware P loop, motor, gearbox friction) is
  simulated by the BAM model in :mod:`sim2sim.run_sim2sim`, with the identified armature.

Nothing here imports Isaac Lab, so the model and the controller can be checked independently of
the training code.
"""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
DESCRIPTION_DIR = REPO_DIR.parent / "robinion_description"
URDF_PATH = DESCRIPTION_DIR / "urdf" / "robinion2.urdf"

#: Servo groups, as in ``robinion_gym/robots/robinion.py`` (joint-name regex -> BAM fit).
SERVO_GROUPS = {
    "xh540": (
        r".*_(hip_roll|front_thigh_pitch|knee_pitch|ankle_pitch|ankle_roll)_joint",
        "xh540/m5.json",
        11.7,
    ),
    "xm540": (r".*_hip_yaw_joint|torso_pitch_joint|.*_shoulder_(pitch|roll)_joint|.*_elbow_pitch_joint", "xm540/m5.json", 12.9),
    "xm430": (r".*_elbow_yaw_joint|head_(yaw|pitch)_joint", "xm430/m5.json", 4.8),
}
#: Unactuated joints: the front shin and the back thigh/shin bars of the parallelogram legs.
PASSIVE_JOINTS = r".*_(front_shin|back_thigh|back_shin)_pitch_joint"

#: Loop closures from ``scripts/prepare_asset.py``: bar link, driven link, anchor in both frames.
LOOP_JOINTS = (
    ("right_back_thigh_pitch_link", "right_knee_pitch_link", (0.0, 0.0, -0.2), (-0.04125, 0.0, 0.0)),
    ("right_back_shin_pitch_link", "right_ankle_roll_pitch_link", (0.0, 0.0, -0.2), (-0.04125, 0.0, 0.0)),
    ("left_back_thigh_pitch_link", "left_knee_pitch_link", (0.0, 0.0, -0.2), (-0.04125, 0.0, 0.0)),
    ("left_back_shin_pitch_link", "left_ankle_roll_pitch_link", (0.0, 0.0, -0.2), (-0.04125, 0.0, 0.0)),
)
LOOP_SOLREF = (0.002, 1.0)
LOOP_SOLIMP = (0.99, 0.999, 0.001, 0.5, 2.0)

FOOT_LINKS = ("right_foot_roll_link", "left_foot_roll_link")
FOOT_SOLE_COVERAGE = 0.9
FOOT_SOLE_THICKNESS = 0.006

#: Initial pose (``ROBINION_CFG.init_state``); also the policy's default joint positions.
LEG_CROUCH = 0.3
INIT_BASE_HEIGHT = 0.56
INIT_JOINT_POS = {
    r".*_front_thigh_pitch_joint": -LEG_CROUCH,
    r".*_back_thigh_pitch_joint": -LEG_CROUCH,
    r".*_knee_pitch_joint": LEG_CROUCH,
    r".*_front_shin_pitch_joint": LEG_CROUCH,
    r".*_back_shin_pitch_joint": LEG_CROUCH,
    r".*_ankle_pitch_joint": -LEG_CROUCH,
    r".*_shoulder_roll_joint": -1.4,
}


def default_joint_pos(name: str) -> float:
    for pattern, value in INIT_JOINT_POS.items():
        if re.fullmatch(pattern, name):
            return value
    return 0.0


#: MuJoCo's STL decoder accepts at most 200k faces per mesh.
MAX_STL_FACES = 200_000
MESH_CACHE_DIR = REPO_DIR / "logs" / "sim2sim_meshes"


def _decimated_stl(path: Path, cell: float = 0.0008) -> Path:
    """Return ``path``, or a vertex-clustered copy of it when it has too many faces for MuJoCo."""
    import struct

    with open(path, "rb") as f:
        f.seek(80)
        num_faces = struct.unpack("<I", f.read(4))[0]
    if num_faces <= MAX_STL_FACES:
        return path
    out = MESH_CACHE_DIR / path.name
    if out.is_file() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    data = np.fromfile(path, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    tris = data["v"].astype(np.float64)
    while True:
        keys = np.floor(tris / cell).astype(np.int64)
        _, inv = np.unique(keys.reshape(-1, 3), axis=0, return_inverse=True)
        ids = inv.reshape(-1, 3)
        keep = (ids[:, 0] != ids[:, 1]) & (ids[:, 1] != ids[:, 2]) & (ids[:, 0] != ids[:, 2])
        _, first = np.unique(np.sort(ids[keep], axis=1), axis=0, return_index=True)
        if len(first) <= MAX_STL_FACES:
            break
        cell *= 1.5
    kept = tris[keep][first]
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = np.zeros(len(kept), dtype=data.dtype)
    rec["v"] = kept
    with open(out, "wb") as f:
        f.write(b"decimated for MuJoCo".ljust(80, b" "))
        f.write(np.uint32(len(kept)).tobytes())
        rec.tofile(f)
    return out


def _load_urdf_spec() -> mujoco.MjSpec:
    text = URDF_PATH.read_text()
    text = text.replace("package://robinion_description/", f"{DESCRIPTION_DIR}/")
    for mesh in set(re.findall(r'filename="([^"]+\.stl)"', text)):
        replacement = _decimated_stl(Path(mesh))
        if replacement != Path(mesh):
            text = text.replace(f'filename="{mesh}"', f'filename="{replacement}"')
    # Keep every link as its own body (names are needed for the loops, feet and IMU).
    text = re.sub(
        r"(<robot[^>]*>)",
        r'\1<mujoco><compiler discardvisual="false" fusestatic="false" balanceinertia="true" strippath="false"/></mujoco>',
        text,
        count=1,
    )
    return mujoco.MjSpec.from_string(text)


def _foot_sole_boxes(spec: mujoco.MjSpec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return per foot the (center, size) of the flat sole box in the foot link frame."""
    model = spec.compile()
    out = {}
    for link in FOOT_LINKS:
        body = model.body(link).id
        verts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            verts.append(v @ rot.reshape(3, 3).T + model.geom_pos[g])
        verts = np.concatenate(verts)
        lo, hi = verts.min(0), verts.max(0)
        center = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2] + 0.5 * FOOT_SOLE_THICKNESS])
        half = 0.5 * np.array([FOOT_SOLE_COVERAGE * (hi[0] - lo[0]), FOOT_SOLE_COVERAGE * (hi[1] - lo[1]), FOOT_SOLE_THICKNESS])
        out[link] = (center, half)
    return out


def build_spec(foot_friction: float = 0.7, ground_friction: float = 0.3) -> mujoco.MjSpec:
    spec = _load_urdf_spec()
    soles = _foot_sole_boxes(spec)

    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.offsamples = 8  # MSAA for the offscreen video
    spec.visual.quality.shadowsize = 8192
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]

    opt = spec.option
    opt.timestep = 1.0 / 400.0
    opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    opt.impratio = 1.0

    spec.body("base_link").add_freejoint(name="root")

    # Ground and light.
    world = spec.worldbody
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.7, 0.7, 0.7], rgb2=[0.5, 0.5, 0.5], width=512, height=512,
    )
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.0)
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], material="grid",
        friction=[ground_friction, 0.005, 0.0001],
    )

    # Every robot collision mesh collides with the ground and with non-adjacent links (self-collision
    # is on in training). The foot meshes are replaced by flat soles.
    # The URDF importer puts visual meshes in group 1 (no contacts) and collision shapes in group 0.
    # Render the visual meshes and hide the collision shapes in group 3.
    for geom in spec.geoms:
        if geom.name == "floor":
            continue
        if geom.group == 1:
            geom.contype, geom.conaffinity = 0, 0
            geom.rgba = [0.55, 0.57, 0.6, 1.0]
            geom.density = 0.0
            continue
        geom.contype, geom.conaffinity = 1, 1
        geom.friction = [foot_friction, 0.005, 0.0001]
        geom.group = 3
    for link, (center, half) in soles.items():
        body = spec.body(link)
        for geom in body.geoms:
            if geom.group != 1:
                geom.contype, geom.conaffinity = 0, 0
        body.add_geom(
            name=f"{link}_sole", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=center,
            friction=[foot_friction, 0.005, 0.0001], rgba=[0.2, 0.2, 0.2, 1.0], group=3,
        )

    # Parallelogram loop closures; the bars and the links they close on must not collide.
    for bar, driven, bar_anchor, _ in LOOP_JOINTS:
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_CONNECT, name1=bar, name2=driven, objtype=mujoco.mjtObj.mjOBJ_BODY,
            data=list(bar_anchor) + [0.0] * 8, solref=list(LOOP_SOLREF), solimp=list(LOOP_SOLIMP),
        )
        spec.add_exclude(bodyname1=bar, bodyname2=driven)
    # Bars run alongside the front links of the same leg: exclude contacts inside each leg.
    for side in ("left", "right"):
        leg = [b.name for b in spec.bodies if b.name.startswith(side) and any(
            k in b.name for k in ("thigh", "knee", "shin", "ankle", "foot", "hip"))]
        for i, a in enumerate(leg):
            for b in leg[i + 1 :]:
                spec.add_exclude(bodyname1=a, bodyname2=b)

    # The training sets the knee's lower limit to 0 rad at startup (``knee_pitch_lower_limit`` event).
    # (Look the joints up by exact name: ``spec.joint()`` returned the wrong joint here.)
    for joint in spec.joints:
        if joint.name.endswith("_knee_pitch_joint"):
            joint.range = [0.0, joint.range[1]]

    # Torque motors driven by BAM.
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = joint.name
        if re.fullmatch(PASSIVE_JOINTS, name):
            # Unactuated, but they keep the URDF joint damping/friction (as the training USD does:
            # ``newton:damping`` / ``newton:friction``). The front shin's 2.464 N.m.s/rad sits on
            # the knee-bend DOF that the ankle-pitch servo drives through the parallelogram.
            continue
        for group, (pattern, _, peak) in SERVO_GROUPS.items():
            if re.fullmatch(pattern, name):
                spec.add_actuator(
                    name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    forcerange=[-peak, peak], forcelimited=1, ctrlrange=[-peak, peak], ctrllimited=1,
                )
                break
        else:
            raise RuntimeError(f"joint '{name}' is neither a servo nor passive")
    return spec


def build_model(**kwargs) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = build_spec(**kwargs).compile()
    data = mujoco.MjData(model)
    return model, data


def reset_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, INIT_BASE_HEIGHT]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            data.qpos[model.jnt_qposadr[j]] = default_joint_pos(model.joint(j).name)
    mujoco.mj_forward(model, data)


if __name__ == "__main__":
    m, d = build_model()
    reset_pose(m, d)
    print(f"bodies {m.nbody} joints {m.njnt} dofs {m.nv} actuators {m.nu} equalities {m.neq}")
    print(f"total mass {sum(m.body_mass):.3f} kg")
    print("loop errors [mm]:", [round(float(np.linalg.norm(d.efc_pos[i])) * 1000, 2) for i in range(min(d.nefc, 12)) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY])
