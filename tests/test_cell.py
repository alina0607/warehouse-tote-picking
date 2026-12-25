import numpy as np
import pytest

from tote_picking.cell import scene
from tote_picking.cell.grasps import on_depth, on_outlines
from tote_picking.cell.robot import DOWN, TRAVEL, Robot, Unreachable

needs_robot = pytest.mark.skipif(not scene.ROBOT.exists(), reason="run scripts/fetch_robot.py first")


def picture_of_a_box():
    """A flat box, 12 x 12 cm and 10 cm high, on the floor of the tote."""
    y, x = np.mgrid[-0.15:0.15:0.001, -0.15:0.15:0.001]
    mask = (np.abs(x) < 0.06) & (np.abs(y) < 0.06)
    points = np.stack([x + scene.TOTE[0], y + scene.TOTE[1], np.where(mask, 0.1, 0.006)], axis=-1)
    return points, mask


def test_cup_goes_to_the_middle_of_an_outline():
    points, mask = picture_of_a_box()
    best = on_outlines(points, mask[None], np.ones(1))[0]
    np.testing.assert_allclose(best.position, [*scene.TOTE, 0.1], atol=0.005)
    np.testing.assert_allclose(best.axis, DOWN, atol=1e-6)


def test_depth_alone_stays_on_the_box_and_off_the_floor():
    points, _ = picture_of_a_box()
    grasps = on_depth(points)
    assert grasps
    assert all(g.position[2] > 0.09 for g in grasps)


def test_no_outlines_no_grasps():
    points, mask = picture_of_a_box()
    assert on_outlines(points, np.zeros((0, *mask.shape), bool), np.zeros(0)) == []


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


def is_easy(item) -> bool:
    return item.kind == "bag" and item.seal > 0.7


@needs_robot
def test_far_away_is_unreachable():
    robot = Robot(scene.build(0, 1))
    with pytest.raises(Unreachable):
        robot.solve(np.array([3.0, 0, 0.5]), DOWN, robot.home)
