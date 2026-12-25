"""Moves the arm and works the suction cup. It feels its joints and the vacuum, but does not see items."""

from collections.abc import Callable

import mujoco
import numpy as np

from tote_picking.cell.scene import BIN, CUP_RADIUS, Cell

DOWN = np.array([0.0, 0.0, -1.0])
JOINT_SPEED = 1.6  # rad/s, half of what a UR10e can do
LINE_SPEED = 0.5  # m/s
TOUCH_SPEED = 0.08
TOUCHED = 0.004  # metres the bellows give in before the arm stops
TRAVEL = 0.58  # height of the cup between tote and bin
READY = np.array([1.35, -1.45, 1.75, -1.87, -1.5708, 0.0])

VACUUM = 60e3  # pascal below the air around it
FULL_PULL = VACUUM * np.pi * CUP_RADIUS**2  # newton
FRICTION = 0.5
BELLOWS_REACH = 0.006  # metres of unevenness the lip can follow
RING = np.linspace(0, 2 * np.pi, 12, endpoint=False)
PEEL_STEPS = 20  # simulation steps of overload before the cup lets go


class Unreachable(Exception):
    pass


class Robot:
    def __init__(self, cell: Cell, on_step: Callable[[], None] | None = None):
        self.cell, self.model, self.data = cell, cell.model, cell.data
        self.on_step = on_step
        self.plan = mujoco.MjData(self.model)  # for calculations only, never simulated
        self.tip = self.model.site("tip").id
        self.cup = self.model.body("cup").id
        self.bellows = self.model.joint("bellows").qposadr[0]
        self.low, self.high = self.model.jnt_range[:6].T
        self.held: int | None = None
        self._overload = 0
        self.data.qpos[:6] = self.data.ctrl[:6] = READY
        self.home = self.solve(np.array([*BIN, TRAVEL]), DOWN, READY)
        self.data.qpos[:6] = self.data.ctrl[:6] = self.home
        mujoco.mj_forward(self.model, self.data)

    # Motion

    def solve(self, position: np.ndarray, axis: np.ndarray, start: np.ndarray) -> np.ndarray:
        """Joint angles that put the cup at `position`, pointing along `axis`, turned any way around it."""
        plan = self.plan
        plan.qpos[:] = self.data.qpos
        plan.qpos[:6], plan.qpos[self.bellows] = start, 0
        jac_p, jac_r = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(100):
            mujoco.mj_kinematics(self.model, plan)
            mujoco.mj_comPos(self.model, plan)
            pointing = plan.site_xmat[self.tip].reshape(3, 3)[:, 2]
            error = np.concatenate([position - plan.site_xpos[self.tip], np.cross(pointing, axis)])
            if pointing @ axis > 0 and np.linalg.norm(error[:3]) < 5e-4 and np.linalg.norm(error[3:]) < 5e-3:
                return plan.qpos[:6].copy()
            mujoco.mj_jacSite(self.model, plan, jac_p, jac_r, self.tip)
            jac = np.concatenate([jac_p[:, :6], jac_r[:, :6]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            plan.qpos[:6] = np.clip(plan.qpos[:6] + np.clip(step, -0.2, 0.2), self.low, self.high)
        raise Unreachable(f"no joint angles for {np.round(position, 3)}")

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        if self.held is not None and self._load(self.held) > 1:
            self._overload += 1
            if self._overload >= PEEL_STEPS:
                self.release()
        else:
            self._overload = 0
        if self.on_step:
            self.on_step()

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.step()

    def follow(self, path: list[np.ndarray], seconds: float, stop: Callable[[], bool] | None = None) -> bool:
        """Runs through joint positions with a soft start and end. Returns True if `stop` ended it early."""
        steps = max(round(seconds / self.model.opt.timestep), 2)
        points = np.array(path)
        for s in np.linspace(0, 1, steps):
            at = (len(points) - 1) * (3 * s**2 - 2 * s**3)
            k = min(int(at), len(points) - 2)
            self.data.ctrl[:6] = points[k] + (at - k) * (points[k + 1] - points[k])
            self.step()
            if stop and stop():
                self.data.ctrl[:6] = self.data.qpos[:6]
                return True
        return False

    def turn_to(self, joints: np.ndarray) -> None:
        now = self.data.ctrl[:6].copy()
        self.follow([now, joints], max(np.abs(joints - now).max() * 1.5 / JOINT_SPEED, 0.2))
        self.wait(0.1)

    def line(
        self,
        start: np.ndarray,
        end: np.ndarray,
        axis: np.ndarray,
        joints: np.ndarray,
        last_axis: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Joint positions along a straight line of the cup, turning evenly from `axis` to `last_axis`."""
        last_axis = axis if last_axis is None else last_axis
        count = max(int(np.linalg.norm(end - start) / 0.02), 1) + 1
        path = []
        for s in np.linspace(0, 1, count + 1):
            pointing = (1 - s) * axis + s * last_axis
            joints = self.solve(start + s * (end - start), pointing / np.linalg.norm(pointing), joints)
            path.append(joints)
        return path

    def hits_container(self, joints: np.ndarray) -> bool:
        """Would the arm or the rod touch a tote, the bin or the bench there?"""
        plan = self.plan
        plan.qpos[:] = self.data.qpos
        plan.qpos[:6], plan.qpos[self.bellows] = joints, 0
        mujoco.mj_kinematics(self.model, plan)
        mujoco.mj_comPos(self.model, plan)
        mujoco.mj_collision(self.model, plan)
        names = {"tote", "bin", "world"}
        for contact in plan.contact[: plan.ncon]:
            owners = [self.model.body(self.model.geom_bodyid[g]).name for g in contact.geom]
            items = [name.startswith("item") for name in owners]
            if not any(items) and any(name in names for name in owners):
                return True
        return False

    # Suction

    @property
    def tip_position(self) -> np.ndarray:
        return self.data.site_xpos[self.tip].copy()

    @property
    def touching(self) -> bool:
        return bool(self.data.qpos[self.bellows] > TOUCHED)

    @property
    def vacuum(self) -> bool:
        """What the pressure sensor in the hose says."""
        return self.held is not None

    def _load(self, k: int) -> float:
        """Load on the cup as a share of what it can hold: pull, sideways force and leverage together."""
        rows = (self.data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (
            self.data.efc_id == self.model.equality(f"grip{k}").id
        )
        force = self.data.efc_force[rows][:3]
        if len(force) < 3:
            return 0.0
        axis = self.data.site_xmat[self.tip].reshape(3, 3)[:, 2]
        pull = abs(force @ axis)
        sideways = np.linalg.norm(force - (force @ axis) * axis)
        lever = np.cross(self.data.xipos[self.cell.body(k)] - self.data.site_xpos[self.tip], force)
        limit = FULL_PULL * self.cell.items[k].seal + 1e-6
        return (pull + sideways / FRICTION + np.linalg.norm(lever) / CUP_RADIUS) / limit

    def _sealed_item(self) -> int | None:
        """The lip seals if all of it lies on one item and the surface is even enough."""
        frame = self.data.site_xmat[self.tip].reshape(3, 3)
        geom, normal = np.zeros(1, np.int32), np.zeros(3)
        groups = np.array([0, 0, 1, 0, 0, 0], np.uint8)
        distances, bodies = [], set()
        for angle in RING:
            lip = 0.9 * CUP_RADIUS * (np.cos(angle) * frame[:, 0] + np.sin(angle) * frame[:, 1])
            start = self.data.site_xpos[self.tip] + lip - 0.01 * frame[:, 2]
            distance = mujoco.mj_ray(
                self.model, self.data, start, frame[:, 2], groups, 1, self.cup, geom, normal
            )
            if distance < 0:
                return None
            distances.append(distance)
            bodies.add(self.model.body(self.model.geom_bodyid[geom[0]]).name)
        name = bodies.pop()
        if bodies or not name.startswith("item") or np.ptp(distances) > BELLOWS_REACH:
            return None
        return int(name.removeprefix("item"))

    def suck(self) -> bool:
        """Switches the vacuum on and says whether pressure built up."""
        k = self._sealed_item()
        if k is None or self.cell.items[k].seal < 0.1:
            return False
        grip, item = self.model.equality(f"grip{k}").id, self.cell.body(k)
        inverse, relative = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(inverse, self.data.xquat[self.cup])
        mujoco.mju_mulQuat(relative, inverse, self.data.xquat[item])
        settings = self.model.eq_data[grip]
        settings[:3] = self.data.xmat[item].reshape(3, 3).T @ (self.tip_position - self.data.xpos[item])
        settings[3:6], settings[6:10] = 0, relative
        self.data.eq_active[grip] = 1
        self.held, self._overload = k, 0
        return True

    def release(self) -> None:
        if self.held is not None:
            self.data.eq_active[self.model.equality(f"grip{self.held}").id] = 0
        self.held = None
