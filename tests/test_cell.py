import numpy as np
import pytest

from tote_picking.cell import scene
from tote_picking.cell.agent import Agent, on_item
from tote_picking.cell.camera import Camera
from tote_picking.cell.grasps import Rules, on_depth, on_outlines
from tote_picking.cell.planners import from_depth, length
from tote_picking.cell.robot import DOWN, TRAVEL, Robot, Unreachable
from tote_picking.cell.topple import pushes

needs_robot = pytest.mark.skipif(not scene.ROBOT.exists(), reason="run scripts/fetch_robot.py first")


def picture_of_a_box():
    """A flat box, 12 x 12 cm and 10 cm high, on the floor of the tote."""
    y, x = np.mgrid[-0.15:0.15:0.001, -0.15:0.15:0.001]
    mask = (np.abs(x) < 0.06) & (np.abs(y) < 0.06)
    points = np.stack([x + scene.TOTE[0], y + scene.TOTE[1], np.where(mask, 0.1, 0.006)], axis=-1)
    return points, mask


def test_cup_goes_to_the_middle_of_an_outline():
    points, mask = picture_of_a_box()
    best = on_outlines(points, mask[None], np.ones(1), Rules())[0]
    np.testing.assert_allclose(best.position, [*scene.TOTE, 0.1], atol=0.005)
    np.testing.assert_allclose(best.axis, DOWN, atol=1e-6)


def test_depth_alone_stays_on_the_box_and_off_the_floor():
    points, _ = picture_of_a_box()
    grasps = on_depth(points, Rules())
    assert grasps
    assert all(g.position[2] > 0.09 for g in grasps)


def test_no_outlines_no_grasps():
    points, mask = picture_of_a_box()
    assert on_outlines(points, np.zeros((0, *mask.shape), bool), np.zeros(0), Rules()) == []


def test_a_failed_place_counts_for_the_whole_item():
    points, mask = picture_of_a_box()
    grasp = on_outlines(points, mask[None], np.ones(1), Rules())[0]
    assert on_item(grasp, np.array([scene.TOTE[0] + 0.05, scene.TOTE[1] - 0.05, 0.1]))
    assert not on_item(grasp, np.array([scene.TOTE[0] + 0.09, scene.TOTE[1], 0.1]))


def test_an_outline_around_everything_is_too_long_for_an_item():
    points, mask = picture_of_a_box()
    assert length(points[mask]) < Rules().longest
    wide = np.random.default_rng(0).uniform([0, 0, 0], [0.38, 0.56, 0.1], (5000, 3))
    assert length(wide) > Rules().longest


def standing_plate(y: float):
    """Seen from above: 10 cm long, 3 cm thick, 12 cm high."""
    rows, columns = np.mgrid[-0.27:0.27:0.001, -0.18:0.18:0.001]
    top = (np.abs(columns) < 0.05) & (np.abs(rows - y) < 0.015)
    height = np.where(top, 0.12, 0.006)
    return np.stack([columns + scene.TOTE[0], rows + scene.TOTE[1], height], axis=-1)


def test_a_standing_item_is_pushed_across_its_thin_side_and_away_from_the_wall():
    push = pushes(standing_plate(0.2))[0]
    way = (push.end - push.start) / np.linalg.norm(push.end - push.start)
    np.testing.assert_allclose(way, [0, -1, 0], atol=0.01)
    assert push.start[1] - scene.TOTE[1] > 0.215 + scene.CUP_RADIUS


def test_a_lying_item_is_not_pushed():
    points = standing_plate(0.0)
    points[..., 2] = np.minimum(points[..., 2], 0.04)
    assert pushes(points) == []


@needs_robot
def test_a_rolling_can_comes_to_rest():
    seed = next(s for s in range(50) if scene.build(s, 1).items[0].kind == "can")
    cell = scene.build(seed, 1)
    robot = Robot(cell)
    robot.wait(1)
    address = cell.model.joint("item0").qposadr[0]
    speed = cell.model.joint("item0").dofadr[0]
    radius = cell.items[0].half_size[0]
    cell.data.qpos[address : address + 3] = [*scene.TOTE, scene.WALL + radius + 0.005]
    cell.data.qpos[address + 3 : address + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]  # on its side
    cell.data.qvel[speed : speed + 6] = 0
    robot.wait(0.5)
    cell.data.qvel[speed] = 0.05
    robot.wait(3)
    assert np.linalg.norm(cell.data.qvel[speed : speed + 3]) < 5e-4


@needs_robot
def test_pick_lift_and_release_one_item():
    seed = next(s for s in range(50) if is_easy(scene.build(s, 1).items[0]))
    cell = scene.build(seed, 1)
    robot = Robot(cell)
    robot.wait(2)
    place = cell.data.xpos[cell.body(0)].copy()
    top = place + [0, 0, cell.items[0].half_size[2]]
    above = np.array([*top[:2], TRAVEL])
    down = robot.line(above, top - [0, 0, 0.012], DOWN, robot.solve(above, DOWN, robot.home))
    robot.turn_to(down[0])
    robot.follow(down, 3, lambda: robot.touching)
    robot.wait(0.15)
    assert robot.suck()
    robot.follow([robot.data.ctrl[:6].copy(), *down[::-1]], 2)
    assert robot.vacuum
    assert cell.data.xpos[cell.body(0)][2] > 0.3
    robot.release()
    robot.wait(1)
    assert cell.data.xpos[cell.body(0)][2] < 0.1


@needs_robot
def test_a_standing_bottle_is_pushed_over():
    seed = next(s for s in range(50) if scene.build(s, 1).items[0].kind == "bottle")
    cell = scene.build(seed, 1)
    robot = Robot(cell)
    robot.wait(1)
    address = cell.model.joint("item0").qposadr[0]
    cell.data.qpos[address : address + 7] = [*scene.TOTE, scene.WALL + cell.items[0].half_size[2], 1, 0, 0, 0]
    cell.data.qvel[:] = 0
    robot.wait(1)
    camera = Camera(cell)
    agent = Agent(robot, camera, from_depth(Rules()), 0, Rules())
    assert agent._push_over(camera.look(agent.rng).points)
    camera.close()
    assert abs(cell.data.xmat[cell.body(0)].reshape(3, 3)[2, 2]) < 0.2  # its long axis is level


def is_easy(item) -> bool:
    return item.kind == "bag" and item.seal > 0.7


@needs_robot
def test_far_away_is_unreachable():
    robot = Robot(scene.build(0, 1))
    with pytest.raises(Unreachable):
        robot.solve(np.array([3.0, 0, 0.5]), DOWN, robot.home)
