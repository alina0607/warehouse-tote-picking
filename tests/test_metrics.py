import contextlib
import io

import numpy as np
import pytest
from pycocotools import mask as rle
from pycocotools.coco import COCO

from tote_picking.perception.metrics import average_precision, by_clutter

SIZE = 100


def box(x, y, w, h):
    mask = np.zeros((SIZE, SIZE), np.uint8, order="F")
    mask[y : y + h, x : x + w] = 1
    return mask


def truth(objects_per_image):
    annotations = []
    for image_id, boxes in enumerate(objects_per_image, 1):
        for b in boxes:
            m = rle.encode(box(*b))
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": 1,
                    "iscrowd": 0,
                    "area": int(rle.area(m)),
                    "bbox": rle.toBbox(m).tolist(),
                    "segmentation": m,
                }
            )
    coco = COCO()
    coco.dataset = {
        "images": [{"id": i + 1, "height": SIZE, "width": SIZE} for i in range(len(objects_per_image))],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "object"}],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def detection(image_id, b, score=0.9):
    return {"image_id": image_id, "category_id": 1, "score": score, "segmentation": rle.encode(box(*b))}


def test_perfect_masks_score_one():
    scores = average_precision(
        truth([[(0, 0, 20, 20), (50, 50, 20, 20)]]),
        [
            detection(1, (0, 0, 20, 20)),
            detection(1, (50, 50, 20, 20)),
        ],
        1,
    )
    assert scores == pytest.approx({"mAP50": 1, "mAP75": 1, "mAP": 1})


def test_loose_mask_counts_at_50_but_not_at_75():
    scores = average_precision(truth([[(0, 0, 20, 20)]]), [detection(1, (0, 0, 20, 12))], 1)  # IoU 0.6
    assert (scores["mAP50"], scores["mAP75"]) == pytest.approx((1, 0))


def test_missed_picture_lowers_the_score():
    scores = average_precision(truth([[(0, 0, 20, 20)], [(0, 0, 20, 20)]]), [detection(1, (0, 0, 20, 20))], 1)
    assert scores["mAP50"] == pytest.approx(0.5, abs=0.01)


def test_scoring_twice_gives_the_same_result():
    labels, found = truth([[(0, 0, 20, 20)]]), [detection(1, (0, 0, 20, 20))]
    assert average_precision(labels, found, 1) == average_precision(labels, found, 1)


def test_no_detections_score_zero():
    assert average_precision(truth([[(0, 0, 20, 20)]]), [], 1)["mAP50"] == 0


def test_clutter_groups_count_labelled_objects():
    crowded = [(x, y, 8, 8) for x in range(0, 40, 10) for y in range(0, 20, 10)]  # 8 objects
    groups = by_clutter(truth([[(0, 0, 20, 20)], crowded]), [detection(1, (0, 0, 20, 20))], 1)
    assert {k: v["images"] for k, v in groups.items()} == {"1-5": 1, "6-10": 1}
    assert groups["1-5"]["mAP50"] == pytest.approx(1)
    assert groups["6-10"]["mAP50"] == 0
