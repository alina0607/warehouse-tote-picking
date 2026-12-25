"""The picking cell in MuJoCo: a UR10e with a suction cup, a full tote, a bin and a camera above."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from tote_picking.cell.items import Item, random_item

ROBOT = Path("data/robot/universal_robots_ur10e/ur10e.xml")
TOTE = np.array([0.78, 0.0])  # centre on the bench, metres from the robot
TOTE_HALF = np.array([0.19, 0.28, 0.11])  # inside
BIN = np.array([0.1, 0.8])
BIN_HALF = np.array([0.22, 0.3, 0.12])
WALL = 0.006
PEDESTAL = 0.15  # height of the robot above the bench
CAMERA_HEIGHT = 1.9  # clear of the arm
PICTURE = (1024, 1224)  # height and width, as in ARMBench
TOOL_LENGTH = 0.26
CUP_RADIUS = 0.018
VISIBLE, SOLID = 2, 3  # geom groups: what cameras see and what collides


@dataclass
class Cell:
    model: mujoco.MjModel
    data: mujoco.MjData
    items: list[Item]

    def body(self, k: int) -> int:
        return self.model.body(f"item{k}").id


def add_container(
    spec: mujoco.MjSpec, name: str, centre: np.ndarray, half: np.ndarray, rgba: list[float]
) -> None:
    body = spec.worldbody.add_body(name=name, pos=[*centre, 0])
    x, y, z = half
    walls = {
        # Reaches into the bench: falling items can end up inside a floor as thin as a real one.
        "floor": ([0, 0, WALL - 0.05], [x + WALL, y + WALL, 0.05]),
        "front": ([-x - WALL / 2, 0, z], [WALL / 2, y + WALL, z]),
        "back": ([x + WALL / 2, 0, z], [WALL / 2, y + WALL, z]),
        "right": ([0, -y - WALL / 2, z], [x, WALL / 2, z]),
        "left": ([0, y + WALL / 2, z], [x, WALL / 2, z]),
    }
    for side, (pos, size) in walls.items():
        body.add_geom(name=f"{name}_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
                      friction=[0.5, 0.005, 0.0001])  # fmt: skip
    # The rim that a tote is lifted by, seen from above as a frame.
    for side, (pos, size) in walls.items():
        if side != "floor":
            rim = [size[0] + 0.012, size[1] + 0.012, 0.006]
            body.add_geom(name=f"{name}_rim_{side}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=[pos[0] + np.sign(pos[0]) * 0.012, pos[1] + np.sign(pos[1]) * 0.012, 2 * z],
                          size=rim, rgba=[c * 0.85 for c in rgba[:3]] + [1])  # fmt: skip


def add_item(spec: mujoco.MjSpec, k: int, item: Item, pos: np.ndarray, quat: np.ndarray) -> None:
    height, width, _ = item.texture.shape
    texture = spec.add_texture(name=f"print{k}", type=mujoco.mjtTexture.mjTEXTURE_2D, width=width,
                               height=height, nchannel=3)  # fmt: skip
    texture.data = item.texture.tobytes()
    shine = 0.5 if item.kind in ("bag", "bottle") else 0.15
    material = spec.add_material(name=f"print{k}", specular=shine, shininess=0.5)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"print{k}"
    spec.add_mesh(name=f"item{k}", uservert=item.mesh.vertices.ravel(), userface=item.mesh.faces.ravel(),
                  usertexcoord=item.mesh.texcoords.ravel(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)  # fmt: skip
    body = spec.worldbody.add_body(name=f"item{k}", pos=pos, quat=quat)
    body.add_freejoint(name=f"item{k}")
    body.add_geom(name=f"seen{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"item{k}", material=f"print{k}",
                  contype=0, conaffinity=0, group=VISIBLE, mass=0)  # fmt: skip
    solid = {"mass": item.mass, "group": SOLID, "friction": [0.45, 0.005, 0.0002], "condim": 4}
    if item.kind == "bag":
        # A thin mesh can slip through the floor of the tote, a box cannot.
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=item.half_size * [0.9, 0.9, 1], **solid)
    elif item.kind == "carton":
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=item.half_size, **solid)
    else:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[*item.half_size[1:], 0], **solid)


def add_tool(spec: mujoco.MjSpec) -> None:
    """A suction cup on a rod. The cup sits on a spring, like bellows, so it touches gently."""
    wrist = next(b for b in spec.bodies if b.name == "wrist_3_link")
    tool = wrist.add_body(name="tool", pos=[0, 0.1, 0], quat=[-1, 1, 0, 0])
    tool.add_geom(name="rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.011, TOOL_LENGTH / 2 - 0.02, 0],
                  pos=[0, 0, TOOL_LENGTH / 2 - 0.02], rgba=[0.6, 0.62, 0.65, 1], mass=0.25)  # fmt: skip
    cup = tool.add_body(name="cup", pos=[0, 0, TOOL_LENGTH])
    cup.add_joint(name="bellows", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, -1], range=[0, 0.025],
                  stiffness=300, damping=8, armature=0.01, limited=True)  # fmt: skip
    cup.add_geom(name="cup", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CUP_RADIUS, 0.012, 0],
                 pos=[0, 0, -0.012], rgba=[0.12, 0.12, 0.13, 1], mass=0.03,
                 friction=[1.0, 0.005, 0.0001])  # fmt: skip
    cup.add_site(name="tip", pos=[0, 0, 0], size=[0.003, 0, 0], group=4)


def drop_poses(items: list[Item], rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Items start stacked in the air above the tote and fall in."""
    poses = []
    for k, item in enumerate(items):
        room = np.maximum(TOTE_HALF[:2] - np.sort(item.half_size)[-1] * 0.9, 0.01)
        quat = rng.normal(size=4) * [1, 0.35, 0.35, 1]
        poses.append(
            (np.array([*(TOTE + rng.uniform(-room, room)), 0.3 + 0.13 * k]), quat / np.linalg.norm(quat))
        )
    return poses


def build(seed: int, count: int) -> Cell:
    """A cell with `count` random items that have come to rest in the tote."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(ROBOT))
    spec.option.timestep = 0.002
    spec.option.impratio = 5
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.visual.global_.offheight, spec.visual.global_.offwidth = PICTURE
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.15, 0.15, 0.15]
    spec.visual.map.znear = 0.01
    for key in list(spec.keys):
        spec.delete(key)  # its joint list no longer fits once the items are added

    world = spec.worldbody
    world.add_geom(name="bench", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.2, 1.4, 0.02], pos=[0.4, 0, -0.02],
                   rgba=[0.16, 0.17, 0.2, 1])  # fmt: skip
    world.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.1, PEDESTAL / 2, 0],
                   pos=[0, 0, PEDESTAL / 2], rgba=[0.3, 0.3, 0.32, 1])  # fmt: skip
    for x, y in ((0.3, -0.7), (1.3, 0.6)):
        light = [x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2), 2.0]
        world.add_light(pos=light, dir=np.array([*TOTE, 0]) - light, diffuse=[0.45] * 3,
                        specular=[0.25] * 3, castshadow=True, cutoff=60,
                        type=mujoco.mjtLightType.mjLIGHT_SPOT)  # fmt: skip
    world.add_camera(
        name="above", pos=[*TOTE, CAMERA_HEIGHT], quat=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)], fovy=20.5
    )
    world.add_camera(name="side", pos=[1.9, -1.3, 1.2], xyaxes=[0.62, 0.78, 0, -0.42, 0.33, 0.85], fovy=48)
    next(b for b in spec.bodies if b.name == "base").pos = [0, 0, PEDESTAL]
    add_tool(spec)
    for body in spec.bodies:
        if body.name not in ("world", "base"):
            body.gravcomp = 1  # the real controller carries the weight of the arm as well
    add_container(spec, "tote", TOTE, TOTE_HALF, [0.1, 0.25, 0.62, 1])
    add_container(spec, "bin", BIN, BIN_HALF, [0.55, 0.55, 0.57, 1])
    items = [random_item(rng) for _ in range(count)]
    for k, (item, (pos, quat)) in enumerate(zip(items, drop_poses(items, rng), strict=True)):
        add_item(spec, k, item, pos, quat)
        grip = spec.add_equality(name=f"grip{k}", type=mujoco.mjtEq.mjEQ_WELD,
                                 objtype=mujoco.mjtObj.mjOBJ_BODY, name1="cup", name2=f"item{k}",
                                 active=False)  # fmt: skip
        grip.data[10] = 1.0
        grip.solref = [0.03, 1.0]  # rubber, not steel
    model = spec.compile()
    return Cell(model, mujoco.MjData(model), items)
