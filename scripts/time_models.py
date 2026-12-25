"""Time every model on the same random test pictures, in full and in half precision."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from PIL import Image

from tote_picking.perception.models import MaskRCNNSegmenter, RFDETRSegmenter

SURE = 0.15  # as in the picking cell: masks that score less are dropped before they are enlarged
WARM_UP = 4  # pictures that do not count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pictures", type=int, default=60)
    parser.add_argument("--data", type=Path, default=Path("data/coco/mix-object-tote"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, help="keep the times in this file")
    args = parser.parse_args()

    small = args.runs / "medium-full/checkpoint_best_total.pth"
    large = args.runs / "medium-full-792x960/checkpoint_best_total.pth"
    models = {}
    for name, half in (("full", False), ("half", True)):
        models[f"maskrcnn-amazon {name}"] = MaskRCNNSegmenter(Path("data/archive/latest.pt"), half)
        models[f"rfdetr-432x432 {name}"] = RFDETRSegmenter("medium", small, half=half)
        models[f"rfdetr-792x960 {name}"] = RFDETRSegmenter("medium", large, (792, 960), half)

    pictures = json.loads((args.data / "test.json").read_text())["images"]
    draw = random.Random(1)
    times: dict[str, list[float]] = {name: [] for name in models}
    for k, picture in enumerate(draw.sample(pictures, args.pictures + WARM_UP)):
        image = Image.open(args.data / "images" / picture["file_name"]).convert("RGB")
        # In a new order for every picture, so that a warm machine slows all of them down alike.
        for name in draw.sample(list(models), len(models)):
            before = time.perf_counter()
            models[name](image, SURE)
            if k >= WARM_UP:
                times[name].append(1000 * (time.perf_counter() - before))

    summary = {name: [round(q, 1) for q in statistics.quantiles(ms, n=4)] for name, ms in times.items()}
    for name, (low, middle, high) in summary.items():
        print(f"{name:22s} median {middle:6.1f} ms, half of the pictures {low:.1f} to {high:.1f}")
    if args.out:
        args.out.write_text(json.dumps({"pictures": args.pictures, "ms": summary}, indent=1) + "\n")
