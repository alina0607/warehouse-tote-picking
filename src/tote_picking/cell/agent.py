"""Empties a tote: look, choose, pick, check, try again elsewhere, place."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from tote_picking.cell.camera import Camera
from tote_picking.cell.grasps import Grasp, Rules
from tote_picking.cell.planners import SAME_PLACE, Planner
from tote_picking.cell.robot import DOWN, LINE_SPEED, TOUCH_SPEED, TRAVEL, Robot, Unreachable
from tote_picking.cell.scene import BIN
from tote_picking.cell.topple import Push, pushes

APPROACH = 0.05  # metres above the surface where the slow part starts
PRESS = 0.014  # how far the arm goes past the expected surface to find it
CLEARANCE = 0.003  # metres above the surface where collisions are checked
AVOID = 0.03  # metres around a place that failed, twice that if it fails again
NEARBY = 0.08  # a successful pick changes the pile this far around
LIFT_SPEED = 0.12  # m/s, until the item is clear of its neighbours
TURN = 1.2  # seconds from there to the travelling height, while the item turns upright
PUSH_SPEED = 0.12  # m/s
SAME_ITEM = 0.05  # metres between two pushes on the same item
PATIENCE = 12  # failures in a row before giving up
PLACES = [np.array([x, y]) for x in (-0.09, 0.09) for y in (-0.17, 0.0, 0.17)]

Path = list[np.ndarray]  # joint positions, one after the other


@dataclass
class Report:
    attempts: int = 0
    claimed: int = 0
    no_seal: int = 0
    lost: int = 0
    unreachable: int = 0
    pushed: int = 0
    seconds: float = 0.0
    gave_up: bool = False
    log: list[str] = field(default_factory=list)


def on_item(grasp: Grasp, place: np.ndarray) -> bool:
    """Does the outline under this grasp contain the place? Without an outline nobody knows."""
    if grasp.item is None:
        return False
    return bool(np.linalg.norm(grasp.item - place[:2], axis=1).min() < SAME_PLACE)


class Agent:
    """`checks=False` skips the vacuum sensor and the memory of failed places, as a fixed programme would."""

    def __init__(
        self,
        robot: Robot,
        camera: Camera,
        planner: Planner,
        seed: int,
        rules: Rules,
        checks: bool = True,
        after_attempt: Callable[[bool], None] | None = None,
    ):
        self.after_attempt = after_attempt
        self.robot, self.camera, self.planner, self.checks = robot, camera, planner, checks
        self.rules = rules
        self.trouble: list[np.ndarray] = []  # places that failed, kept until their item is picked
        self.rng = np.random.default_rng([seed, 1])
        self.pushed: list[np.ndarray] = []  # where items stood that were pushed
        self.failed: list[tuple[np.ndarray, float]] = []  # place and distance to keep
        self.report = Report()

    def run(self, most_attempts: int) -> Report:
        """Picks until nothing is left to try, too many picks fail in a row, or the attempts run out."""
        report, misses = self.report, 0
        start = self.robot.data.time
        while report.attempts < most_attempts:
            view = self.camera.look(self.rng)
            plan = self._first_reachable(self._without_hopeless(self.planner(view)))
            if plan is None:
                if self.checks and self._push_over(view.points):
                    continue
                break
            report.attempts += 1
            claimed = self._pick_and_place(*plan)
            if self.after_attempt:
                self.after_attempt(claimed)
            self._remember(plan[0], claimed)
            misses = 0 if claimed else misses + 1
            if self.checks and misses >= PATIENCE:
                report.gave_up = True
                break
        report.seconds = self.robot.data.time - start
        return report

    def _remember(self, grasp: Grasp, claimed: bool) -> None:
        """A failure is kept until something near it is picked, or for an item until that item is."""
        near = [np.linalg.norm(grasp.position - place) < NEARBY for place, _ in self.failed]
        if claimed:
            self.report.claimed += 1
            self.failed = [f for f, close in zip(self.failed, near, strict=True) if not close]
            self.trouble = [place for place in self.trouble if not on_item(grasp, place)]
        else:
            self.failed.append((grasp.position, AVOID * (2 if any(near) else 1)))
            self.trouble.append(grasp.position)

    def _without_hopeless(self, grasps: list[Grasp]) -> list[Grasp]:
        """Tries items that failed after the others, and leaves those that failed too often for a person."""
        if not self.checks or self.rules.chances is None:
            return grasps
        failures = [sum(on_item(grasp, place) for place in self.trouble) for grasp in grasps]
        ranked = sorted(zip(failures, grasps, strict=True), key=lambda pair: pair[0] - pair[1].score)
        return [grasp for count, grasp in ranked if count < self.rules.chances]

    def _first_reachable(self, grasps: list[Grasp]) -> tuple[Grasp, Path, Path] | None:
        robot = self.robot
        for grasp in grasps:
            if self.checks and any(np.linalg.norm(grasp.position - p) < keep for p, keep in self.failed):
                continue
            near = grasp.position - APPROACH * grasp.axis
            above = np.array([*near[:2], TRAVEL])
            try:
                joints = robot.solve(above, DOWN, robot.home)
                down = robot.line(above, near, DOWN, joints, grasp.axis)
                touch = robot.line(near, grasp.position + PRESS * grasp.axis, grasp.axis, down[-1])
            except Unreachable:
                self.report.unreachable += 1
                continue
            surface = robot.solve(grasp.position - CLEARANCE * grasp.axis, grasp.axis, down[-1])
            if any(robot.hits_container(q) for q in (down[len(down) // 2], down[-1], surface)):
                self.report.unreachable += 1
                continue
            return grasp, down, touch
        return None

    def _push_over(self, points: np.ndarray) -> bool:
        """Pushes one standing item over, at most `rules.pushes` times each. It counts as an attempt."""
        robot, down = self.robot, None
        for push in pushes(points):
            before, failures = (
                sum(np.linalg.norm(push.top[:2] - p[:2]) < SAME_ITEM for p in places)
                for places in (self.pushed, self.trouble)
            )
            if before >= self.rules.pushes or failures >= (self.rules.chances or np.inf):
                continue
            down = self._way_to(push)
            if down:
                break
        if not down:
            return False
        self.report.attempts += 1
        self.report.pushed += 1
        self.report.log.append("pushed over")
        self.pushed.append(push.top)
        there, across = down
        robot.turn_to(there[0])
        robot.follow(there, 1.5 * (TRAVEL - push.start[2]) / LINE_SPEED)
        robot.follow(across, np.linalg.norm(push.end - push.start) / PUSH_SPEED)
        self._lift(robot.line(np.array([*push.end[:2], TRAVEL]), push.end, DOWN, across[-1]))
        robot.turn_to(robot.home)
        robot.wait(0.5)
        # The item lies somewhere else now, so what failed around it no longer counts.
        self.failed = [f for f in self.failed if np.linalg.norm(f[0][:2] - push.top[:2]) > NEARBY]
        if self.after_attempt:
            self.after_attempt(False)
        return True

    def _way_to(self, push: Push) -> tuple[Path, Path] | None:
        robot = self.robot
        try:
            joints = robot.solve(np.array([*push.start[:2], TRAVEL]), DOWN, robot.home)
            down = robot.line(np.array([*push.start[:2], TRAVEL]), push.start, DOWN, joints)
            across = robot.line(push.start, push.end, DOWN, down[-1])
        except Unreachable:
            return None
        if any(robot.hits_container(q) for q in (down[-1], across[-1])):
            return None
        return down, across

    def _pick_and_place(self, grasp: Grasp, down: Path, touch: Path) -> bool:
        robot, report = self.robot, self.report
        robot.turn_to(down[0])
        robot.follow(down, 1.5 * (TRAVEL - grasp.position[2]) / LINE_SPEED)
        robot.follow(touch, (APPROACH + PRESS) / TOUCH_SPEED, lambda: robot.touching)
        robot.wait(0.15)  # come to rest first, or the arm drags on the seal
        robot.suck()
        robot.wait(0.15)
        if self.checks and not robot.vacuum:
            report.no_seal += 1
            report.log.append("no seal")
            self._lift(down)
            robot.turn_to(robot.home)  # out of the picture
            return False
        leaning = np.degrees(np.arccos(np.clip(grasp.axis @ DOWN, -1, 1)))
        self._lift(down, TURN * (2 if leaning > self.rules.gentle else 1))
        if self.checks and not robot.vacuum:
            report.lost += 1
            report.log.append("lost while lifting")
            robot.release()
            robot.turn_to(robot.home)
            return False
        robot.turn_to(robot.home)
        place = BIN + PLACES[report.claimed % len(PLACES)]
        lower = robot.line(np.array([*BIN, TRAVEL]), np.array([*place, 0.3]), DOWN, robot.home)
        robot.follow(lower, 0.8)
        arrived = robot.vacuum
        robot.release()
        robot.wait(0.2)
        robot.follow(lower[::-1], 0.6)
        if self.checks and not arrived:
            report.lost += 1
            report.log.append("lost on the way")
            return False
        report.log.append("placed")
        return True

    def _lift(self, down: Path, seconds: float = TURN) -> None:
        now = self.robot.data.ctrl[:6].copy()
        self.robot.follow([now, down[-1]], APPROACH / LIFT_SPEED)
        self.robot.follow(down[::-1], seconds)
