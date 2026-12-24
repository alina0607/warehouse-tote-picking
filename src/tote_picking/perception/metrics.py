"""COCO mask average precision for tote pictures, overall and by how full the tote is."""

import contextlib
import io
from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

MAX_DETECTIONS = 100
CLUTTER_BINS = {"1-5": (1, 5), "6-10": (6, 10), "11-15": (11, 15), "16-25": (16, 25), "26+": (26, 10_000)}

Detection = dict[str, Any]  # one COCO result record
Scores = dict[str, float]


def average_precision(
    truth: COCO, detections: list[Detection], category: int, image_ids: Iterable[int] | None = None
) -> Scores:
    """Mask AP of one category at IoU 0.50 and 0.75, and averaged over 0.50:0.95."""
    image_ids = sorted(truth.getImgIds()) if image_ids is None else sorted(image_ids)
    wanted = set(image_ids)
    # Copies, because pycocotools writes into the records it is given.
    detections = [dict(d) for d in detections if d["category_id"] == category and d["image_id"] in wanted]
    if not detections:
        return {"mAP50": 0.0, "mAP75": 0.0, "mAP": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        run = COCOeval(truth, truth.loadRes(detections), "segm")
        run.params.imgIds = image_ids
        run.params.catIds = [category]
        run.params.areaRng, run.params.areaRngLbl = [[0, 1e10]], ["all"]
        run.params.maxDets = [MAX_DETECTIONS]
        run.evaluate()
        run.accumulate()
    precision = run.eval["precision"][:, :, 0, 0, 0]  # IoU threshold x recall
    per_iou = np.array([row[row > -1].mean() if (row > -1).any() else 0.0 for row in precision])
    ious = run.params.iouThrs
    return {
        "mAP50": float(per_iou[np.isclose(ious, 0.5)][0]),
        "mAP75": float(per_iou[np.isclose(ious, 0.75)][0]),
        "mAP": float(per_iou.mean()),
    }


def by_clutter(truth: COCO, detections: list[Detection], category: int) -> dict[str, Scores]:
    """The same scores grouped by the number of labelled objects in the picture."""
    counts = Counter(a["image_id"] for a in truth.dataset["annotations"] if a["category_id"] == category)
    out = {}
    for name, (low, high) in CLUTTER_BINS.items():
        ids = [i for i in truth.getImgIds() if low <= counts[i] <= high]
        if ids:
            out[name] = {"images": len(ids), **average_precision(truth, detections, category, ids)}
    return out
