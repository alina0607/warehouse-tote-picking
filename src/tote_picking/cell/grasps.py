"""Where to put the suction cup, from outlines and depth. Everything here works on what the camera saw."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, maximum_filter, uniform_filter

from tote_picking.cell.scene import CUP_RADIUS, TOTE, TOTE_HALF

STRIDE = 3  # looks at every third pixel
LOWEST = 0.012  # metres above the bench: anything lower is the floor of the tote
WALL_MARGIN = 0.02
STEP = 0.008  # metres: a neighbour this much higher at the border lies on top
PER_OUTLINE = 4  # different places to try on one item


@dataclass(frozen=True)
class Rules:
    """What counts as a place to try, and what to remember when it fails."""

    steepest: float = 60.0  # degrees
    roughest: float = 0.0035  # metres, root mean square distance from a plane under the cup
    rough_cost: float = 200.0  # lost score per metre of roughness
    chances: int | None = 2  # failures before an item is left for a person; None remembers only places
    longest: float = 0.3  # metres: a longer outline covers several items and is ignored
    gentle: float = 15.0  # degrees: an item that leans more is turned upright slowly
    pushes: int = 2  # tries to push over an item that stands, when nothing can be picked


EARLIER_RULES = Rules(chances=3, longest=np.inf, gentle=90.0, pushes=0)  # before the arm pushed items over
THREE_CHANCES = Rules(chances=3)
NO_PUSHES = Rules(pushes=0)


@dataclass
class Grasp:
    position: np.ndarray
    axis: np.ndarray  # direction in which the cup moves
    score: float
    outline: int  # -1 without outlines
    item: np.ndarray | None = None  # x and y of the points in the outline


@dataclass
class Surface:
    """The scene seen through a window as large as the cup."""

    points: np.ndarray
    axis: np.ndarray
    usable: np.ndarray
    rough: np.ndarray
    inside: np.ndarray  # not on or beyond a wall
    height: np.ndarray
    pixel: float  # metres between two neighbours


def surface(points: np.ndarray, rules: Rules) -> Surface:
    points = uniform_filter(points, (STRIDE, STRIDE, 0))[::STRIDE, ::STRIDE]
    pixel = float(np.median(np.linalg.norm(np.diff(points[:, :, :2], axis=1), axis=-1)))
    window = 2 * round(CUP_RADIUS / pixel) + 1
    mean = uniform_filter(points, (window, window, 0))
    offset = points[..., None, :] * points[..., :, None]
    spread = uniform_filter(offset, (window, window, 0, 0)) - mean[..., None, :] * mean[..., :, None]
    values, vectors = np.linalg.eigh(spread)
    normal = vectors[..., 0]
    normal *= np.where(normal[..., 2:] < 0, -1, 1)
    inside = np.all(np.abs(points[..., :2] - TOTE) < TOTE_HALF[:2] - WALL_MARGIN, axis=-1)
    rough = np.sqrt(np.maximum(values[..., 0], 0))
    usable = (
        inside
        & (points[..., 2] > LOWEST)
        & (normal[..., 2] > np.cos(np.radians(rules.steepest)))
        & (rough < rules.roughest)
    )
    return Surface(mean, -normal, usable, rough, inside, points[..., 2], pixel)


def spread_out(score: np.ndarray, pixel: float, count: int) -> list[tuple[int, int]]:
    """The best places, at least one cup apart."""
    score, places = score.copy(), []
    apart = 2 * CUP_RADIUS / pixel
    rows, columns = np.indices(score.shape)
    while len(places) < count and score.max() > -np.inf:
        row, column = np.unravel_index(score.argmax(), score.shape)
        places.append((int(row), int(column)))
        score[np.hypot(rows - row, columns - column) < apart] = -np.inf
    return places


def covered(mask: np.ndarray, height: np.ndarray, inside: np.ndarray) -> float:
    """Share of the border where something higher begins, so that it probably lies on this item."""
    border = mask & ~binary_erosion(mask)
    beside = maximum_filter(np.where(mask | ~inside, -np.inf, height), size=5)
    return float(np.mean(beside[border] > height[border] + STEP))


def on_outlines(points: np.ndarray, masks: np.ndarray, scores: np.ndarray, rules: Rules) -> list[Grasp]:
    """On an item that nothing lies on, near its middle, where it hangs without tilting."""
    scene, grasps = surface(points, rules), []
    if not len(masks):
        return []
    for k, (mask, confidence) in enumerate(zip(masks[:, ::STRIDE, ::STRIDE], scores, strict=True)):
        rows, columns = np.nonzero(mask)
        if not len(rows):
            continue
        # A border, because the edge of the picture is not the edge of the item.
        box = np.s_[max(rows.min() - 1, 0) : rows.max() + 2, max(columns.min() - 1, 0) : columns.max() + 2]
        under = covered(mask[box], scene.height[box], scene.inside[box])
        inner = np.pad(mask[box], 1)
        margin = distance_transform_edt(inner)[1:-1, 1:-1] * scene.pixel
        ok = scene.usable[box] & (margin > CUP_RADIUS)
        if not ok.any():
            continue
        here = scene.points[box]
        item = points[::STRIDE, ::STRIDE][mask]
        middle = np.median(item, axis=0)
        away = np.linalg.norm(here[..., :2] - middle[:2], axis=-1)
        tilt = 1 + scene.axis[box][..., 2]
        value = confidence + 5 * here[..., 2] - 8 * away - tilt - 2 * under
        value = value - rules.rough_cost * scene.rough[box]
        for row, column in spread_out(np.where(ok, value, -np.inf), scene.pixel, PER_OUTLINE):
            grasps.append(
                Grasp(
                    here[row, column], scene.axis[box][row, column], float(value[row, column]), k, item[:, :2]
                )
            )
    return sorted(grasps, key=lambda g: -g.score)


def on_depth(points: np.ndarray, rules: Rules, count: int = 40) -> list[Grasp]:
    """The simple way: the highest place that is flat enough, without knowing where one item ends."""
    scene = surface(points, rules)
    value = np.where(
        scene.usable,
        5 * scene.points[..., 2] - (1 + scene.axis[..., 2]) - rules.rough_cost * scene.rough,
        -np.inf,
    )
    return [
        Grasp(scene.points[r, c], scene.axis[r, c], float(value[r, c]), -1)
        for r, c in spread_out(value, scene.pixel, count)
    ]
