"""How sure is the mAP50 gap between two models? Scores both on resampled sets of test pictures."""

import argparse
import contextlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from tote_picking.perception.metrics import MAX_DETECTIONS

OBJECT = 2
RECALLS = np.linspace(0, 1, 101)


class Matches(NamedTuple):
    """Every detection of one model at IoU 0.50, best score first."""

    picture: np.ndarray  # row of the picture in the split
    correct: np.ndarray
    counted: np.ndarray  # False for detections that COCO scoring leaves out
    labels: np.ndarray  # labelled objects in each picture


def match(truth: COCO, predictions: Path) -> Matches:
    with predictions.open() as lines:
        found = [d for line in lines for d in json.loads(line)["detections"] if d["category_id"] == OBJECT]
    with contextlib.redirect_stdout(io.StringIO()):
        run = COCOeval(truth, truth.loadRes(found), "segm")
        run.params.catIds, run.params.maxDets = [OBJECT], [MAX_DETECTIONS]
        run.params.areaRng, run.params.areaRngLbl = [[0, 1e10]], ["all"]
        run.params.iouThrs = np.array([0.5])
        run.evaluate()
    rows = [(k, e) for k, e in enumerate(run.evalImgs) if e is not None]
    labels = np.zeros(len(run.evalImgs))
    for k, e in rows:
        labels[k] = np.sum(np.asarray(e["gtIgnore"]) == 0)
    scores = np.concatenate([e["dtScores"] for _, e in rows])
    order = np.argsort(-scores, kind="mergesort")
    return Matches(
        np.concatenate([np.full(len(e["dtScores"]), k) for k, e in rows])[order],
        np.concatenate([e["dtMatches"][0] > 0 for _, e in rows])[order],
        np.concatenate([~e["dtIgnore"][0].astype(bool) for _, e in rows])[order],
        labels,
    )


def map50(m: Matches, times: np.ndarray) -> float:
    """COCO's 101-point average precision when picture k is present times[k] times."""
    weight = times[m.picture] * m.counted
    hits = np.cumsum(weight * m.correct)
    precision = hits / np.maximum(np.cumsum(weight), 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    at = np.searchsorted(hits / (times @ m.labels), RECALLS, side="left")
    return float(np.append(precision, 0.0)[at].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("baseline")
    parser.add_argument("subset")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--data", type=Path, default=Path("data/coco"))
    args = parser.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(args.data / args.subset / "test.json"))
    pair = [
        match(truth, Path("runs/predictions") / name / f"{args.subset}-test.jsonl")
        for name in (args.model, args.baseline)
    ]
    pictures = len(pair[0].labels)
    model, baseline = (100 * map50(m, np.ones(pictures)) for m in pair)
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(args.samples):
        times = np.bincount(rng.integers(pictures, size=pictures), minlength=pictures)
        gaps.append(100 * (map50(pair[0], times) - map50(pair[1], times)))
    low, high = np.percentile(gaps, [2.5, 97.5])
    print(f"{args.subset}: {model:.1f} against {baseline:.1f}, gap {model - baseline:+.1f}, "
          f"95% interval {low:+.1f} to {high:+.1f}")  # fmt: skip
