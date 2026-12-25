"""Ways to choose the next pick from one look at the tote."""

from collections.abc import Callable

import numpy as np

from tote_picking.cell.camera import SMALLEST, Camera, View
from tote_picking.cell.grasps import STRIDE, Grasp, Rules, on_depth, on_outlines
from tote_picking.perception.models import Prediction

OBJECT = 1  # index of the object class in both kinds of model
LEAST_SURE = 0.15  # the models are less sure about simulated pictures than about real ones
LAST_RESORT = 100.0  # keeps places without an outline behind all others
SAME_PLACE = 0.005  # metres between a point and an outline that contains it

Planner = Callable[[View], list[Grasp]]


def from_depth(rules: Rules) -> Planner:
    return lambda view: on_depth(view.points, rules)


def with_last_resort(view: View, masks: np.ndarray, scores: np.ndarray, rules: Rules) -> list[Grasp]:
    """Places on outlines first, then flat places anywhere, with the item they are on if an outline has it."""
    others = on_depth(view.points, rules)
    for grasp in others:
        grasp.score -= LAST_RESORT
        for mask in masks[:, ::STRIDE, ::STRIDE]:
            item = view.points[::STRIDE, ::STRIDE][mask][:, :2]
            if len(item) and np.linalg.norm(item - grasp.position[:2], axis=1).min() < SAME_PLACE:
                grasp.item = item
                break
    return on_outlines(view.points, masks, scores, rules) + others


def length(points: np.ndarray) -> float:
    """Longer side of the area that an outline covers, without stray pixels."""
    if not len(points):
        return 0.0
    low, high = np.percentile(points[::7, :2], [2, 98], axis=0)
    return float((high - low).max())


def from_model(model: Callable[..., Prediction], rules: Rules) -> Planner:
    """Outlines of a trained model."""

    def plan(view: View) -> list[Grasp]:
        found = model(view.image, LEAST_SURE)
        keep = (found.labels == OBJECT) & (found.masks.sum((1, 2)) >= SMALLEST)
        keep &= [length(view.points[mask]) < rules.longest for mask in found.masks]
        return with_last_resort(view, found.masks[keep], found.scores[keep], rules)

    return plan


def from_truth(camera: Camera, rules: Rules) -> Planner:
    """Knows every outline from the simulator: the best that better perception could do for this arm."""

    def plan(view: View) -> list[Grasp]:
        masks = np.array(list(camera.true_outlines().values()))
        return with_last_resort(view, masks, np.ones(len(masks)), rules)

    return plan
