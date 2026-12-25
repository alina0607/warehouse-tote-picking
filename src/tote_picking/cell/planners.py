"""Ways to choose the next pick from one look at the tote."""

from collections.abc import Callable

import numpy as np

from tote_picking.cell.camera import SMALLEST, Camera, View
from tote_picking.cell.grasps import Grasp, on_depth, on_outlines
from tote_picking.perception.models import Prediction

OBJECT = 1  # index of the object class in both kinds of model
LEAST_SURE = 0.15  # the models are less sure about simulated pictures than about real ones

Planner = Callable[[View], list[Grasp]]


def from_depth(view: View) -> list[Grasp]:
    return on_depth(view.points)


def from_model(model: Callable[..., Prediction]) -> Planner:
    """Outlines of a trained model first. Flat places without an outline are the last resort."""

    def plan(view: View) -> list[Grasp]:
        found = model(view.image, LEAST_SURE)
        keep = (found.labels == OBJECT) & (found.masks.sum((1, 2)) >= SMALLEST)
        return on_outlines(view.points, found.masks[keep], found.scores[keep]) + on_depth(view.points)

    return plan


def from_truth(camera: Camera) -> Planner:
    """Knows every outline from the simulator: the best that better perception could do for this arm."""

    def plan(view: View) -> list[Grasp]:
        masks = np.array(list(camera.true_outlines().values()))
        return on_outlines(view.points, masks, np.ones(len(masks))) + on_depth(view.points)

    return plan
