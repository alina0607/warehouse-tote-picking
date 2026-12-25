"""Finds items that stand upright, so that the arm can push them over. From above they offer no flat place."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, uniform_filter

from tote_picking.cell.grasps import STRIDE
from tote_picking.cell.scene import CUP_RADIUS, TOTE, TOTE_HALF

STANDING = 0.05  # metres: anything lower is left alone
NEAR_TOP = 0.03  # metres below the top that still belong to the upper end of the item
WIDEST = 0.12  # metres of an upper end: anything wider does not fall over
PUSH_HEIGHT = 0.75  # share of the height at which the cup pushes
GAP = 0.008  # metres between cup and item before the push
FOLLOW = 0.05  # metres that the cup goes on after the upper end has started to move
DIRECTIONS = 12


@dataclass
class Push:
    start: np.ndarray
    end: np.ndarray
    top: np.ndarray  # middle of the upper end


def room(place: np.ndarray, way: np.ndarray) -> float:
    """Metres from a place in the tote to the wall."""
    ahead = (TOTE_HALF[:2] - np.sign(way) * (place - TOTE)) / np.maximum(np.abs(way), 1e-6)
    return float(ahead.min())


def pushes(points: np.ndarray) -> list[Push]:
    """Pushes across the thin side of whatever stands: the highest item first, the roomiest side first."""
    points = uniform_filter(points, (STRIDE, STRIDE, 0))[::STRIDE, ::STRIDE]
    flat = points[..., :2]
    inside = np.all(np.abs(flat - TOTE) < TOTE_HALF[:2] - 0.004, axis=-1)
    height = np.where(inside, points[..., 2], 0.0)
    found, rest = [], height.copy()
    while rest.max() > STANDING:
        peak = np.unravel_index(rest.argmax(), rest.shape)
        blobs, _ = label(height > height[peak] - NEAR_TOP)
        blob = blobs == blobs[peak]
        rest[blob] = 0
        found += across(flat, height, blob, float(height[peak]))
    return found


def across(flat: np.ndarray, height: np.ndarray, blob: np.ndarray, tall: float) -> list[Push]:
    upper = flat[blob]
    if len(upper) < 8:
        return []
    middle, low = upper.mean(0), PUSH_HEIGHT * tall
    options = []
    for angle in np.linspace(0, 2 * np.pi, DIRECTIONS, endpoint=False):
        way = np.array([np.cos(angle), np.sin(angle)])
        along = (upper - middle) @ way
        width = float(np.ptp(along))
        if width > WIDEST:
            continue
        start = middle + (along.min() - CUP_RADIUS - GAP) * way
        if np.any(np.abs(start - TOTE) > TOTE_HALF[:2] - CUP_RADIUS):
            continue
        under = np.linalg.norm(flat - start, axis=-1) < CUP_RADIUS
        if height[under].max(initial=0.0) > low - 0.01:
            continue  # something else is in the way of the cup
        end = middle + (along.max() + FOLLOW) * way
        end = np.clip(end, TOTE - TOTE_HALF[:2] + 0.03, TOTE + TOTE_HALF[:2] - 0.03)
        value = min(room(middle, way), 1.3 * tall) - 1.5 * width
        push = Push(np.array([*start, low]), np.array([*end, low]), np.array([*middle, tall]))
        options.append((value, push))
    return [push for _, push in sorted(options, key=lambda option: -option[0])]
