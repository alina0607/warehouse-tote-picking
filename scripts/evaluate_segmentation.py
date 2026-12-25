"""Run one model on one ARMBench split and score its masks. Interrupted runs continue where they stopped."""

import argparse
import json
import statistics
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from pycocotools import mask as rle
from pycocotools.coco import COCO

from tote_picking.perception.metrics import MAX_DETECTIONS, Detection, average_precision, by_clutter

if TYPE_CHECKING:
    from tote_picking.perception.models import Prediction

SUBSETS = ("mix-object-tote", "zoomed-out-tote-transfer-set", "same-object-transfer-set")
TOTE, OBJECT = 1, 2


def encode(mask: np.ndarray) -> dict[str, Any]:
    out = rle.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": out["size"], "counts": out["counts"].decode()}


def to_records(
    packed: np.ndarray, width: int, scores: np.ndarray, categories: np.ndarray, image_id: int
) -> list[Detection]:
    """Best masks of each category as COCO records. Runs in a worker process, hence the packed bits."""
    masks = np.unpackbits(packed, axis=-1, count=width) if len(scores) else packed
    records = []
    for category in (TOTE, OBJECT):
        mine = np.flatnonzero(categories == category)
        for k in mine[np.argsort(-scores[mine])][:MAX_DETECTIONS]:
            if masks[k].any():
                records.append(
                    {
                        "image_id": image_id,
                        "category_id": category,
                        "score": round(float(scores[k]), 5),
                        "segmentation": encode(masks[k]),
                    }
                )
    return records


def predict(
    model: Callable[[Image.Image], "Prediction"], truth: COCO, images: Path, log: Path, coco_classes: bool
) -> list[Detection]:
    """Writes one line per picture, so a stopped run loses only the last few pictures."""
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            record = json.loads(line)
            done[record["image_id"]] = record["detections"]
    todo = [i for i in sorted(truth.getImgIds()) if i not in done]
    start, latencies, waiting = time.time(), [], deque()
    log.parent.mkdir(parents=True, exist_ok=True)

    def store(f) -> None:
        image_id, job = waiting.popleft()
        done[image_id] = job.result()
        f.write(json.dumps({"image_id": image_id, "detections": done[image_id]}) + "\n")

    with log.open("a") as f, ProcessPoolExecutor(3) as pool:
        for n, image_id in enumerate(todo, 1):
            image = Image.open(images / truth.imgs[image_id]["file_name"]).convert("RGB")
            before = time.perf_counter()
            found = model(image)
            latencies.append(time.perf_counter() - before)
            # A model trained on COCO has no "object" class: whatever it recognises counts as an object.
            categories = np.full(len(found.labels), OBJECT) if coco_classes else found.labels + 1
            args = (
                np.packbits(found.masks, axis=-1),
                found.masks.shape[-1],
                found.scores,
                categories,
                image_id,
            )
            waiting.append((image_id, pool.submit(to_records, *args)))
            while len(waiting) > 12:
                store(f)
            if n % 100 == 0:
                rate = n / (time.time() - start)
                ms = statistics.median(latencies) * 1000
                print(f"{n}/{len(todo)}, {rate:.1f} pictures/s, median model time {ms:.0f} ms", flush=True)
        while waiting:
            store(f)
    return [d for records in done.values() for d in records]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["rfdetr", "maskrcnn"])
    parser.add_argument("name", help="name of this model in the results file")
    parser.add_argument("subset", choices=SUBSETS)
    parser.add_argument("--split", default="test")
    parser.add_argument("--size", default="nano")
    parser.add_argument("--resolution", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--checkpoint", type=Path, help="without it, RF-DETR is used as pretrained on COCO")
    parser.add_argument("--half", action="store_true", help="compute with 16 instead of 32 bits")
    parser.add_argument("--limit", type=int, help="only the first pictures, for quick checks")
    parser.add_argument("--data", type=Path, default=Path("data/coco"))
    parser.add_argument("--out", type=Path, default=Path("results/segmentation.json"))
    args = parser.parse_args()

    from tote_picking.perception.models import MaskRCNNSegmenter, RFDETRSegmenter  # slow, workers skip it

    truth = COCO(str(args.data / args.subset / f"{args.split}.json"))
    if args.limit:
        ids = set(sorted(truth.getImgIds())[: args.limit])
        truth.dataset["images"] = [i for i in truth.dataset["images"] if i["id"] in ids]
        truth.dataset["annotations"] = [a for a in truth.dataset["annotations"] if a["image_id"] in ids]
        truth.createIndex()
    if args.model == "maskrcnn":
        model = MaskRCNNSegmenter(args.checkpoint or Path("data/archive/latest.pt"), args.half)
    else:
        resolution = tuple(args.resolution) if args.resolution else None
        model = RFDETRSegmenter(args.size, args.checkpoint, resolution, args.half)
    coco_classes = args.model == "rfdetr" and args.checkpoint is None
    log = Path("runs/predictions") / args.name / f"{args.subset}-{args.split}.jsonl"
    detections = predict(model, truth, args.data / args.subset / "images", log, coco_classes)

    entry = {
        "pictures": len(truth.getImgIds()),
        "object": average_precision(truth, detections, OBJECT),
        "by_objects_in_picture": by_clutter(truth, detections, OBJECT),
    }
    if truth.getAnnIds(catIds=[TOTE]) and not coco_classes:
        entry["tote"] = average_precision(truth, detections, TOTE)
    print(json.dumps(entry, indent=1))
    if not args.limit:
        results = json.loads(args.out.read_text()) if args.out.exists() else {}
        results.setdefault(args.name, {})[f"{args.subset}/{args.split}"] = entry
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
