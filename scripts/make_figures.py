"""Draw the figures in the README from results/segmentation.json and the saved predictions."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from PIL import Image
from pycocotools import mask as rle
from pycocotools.coco import COCO

from tote_picking.perception.metrics import CLUTTER_BINS

SUBSET = "mix-object-tote"
OBJECT = 2
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LABEL_GAP = 2.4  # percentage points between two printed scores
COLORS = ("#257de0", "#f47230", "#00b894")


def clutter_chart(results: dict[str, Any], models: dict[str, str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    ends = []
    for (name, label), color in zip(models.items(), COLORS, strict=False):
        bins = results[name][f"{SUBSET}/test"]["by_objects_in_picture"]
        scores = [100 * bins[b]["mAP50"] for b in CLUTTER_BINS]
        ax.plot(range(len(scores)), scores, color=color, lw=2, marker="o", ms=7, mec="white", label=label)
        ends.append(scores[-1])
    height = -np.inf
    for score in sorted(ends):
        height = max(score, height + LABEL_GAP)  # close scores would print on top of each other
        ax.annotate(f"{score:.1f}", (len(CLUTTER_BINS) - 1, height), (9, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)  # fmt: skip
    pictures = [
        results[next(iter(models))][f"{SUBSET}/test"]["by_objects_in_picture"][b] for b in CLUTTER_BINS
    ]
    labels = [f"{b}\n{p['images']:,} pictures" for b, p in zip(CLUTTER_BINS, pictures, strict=True)]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("Labelled objects in the picture", color=MUTED)
    ax.set_ylabel("Object mask mAP50 (%)", color=MUTED)
    ax.set_ylim(50, 100)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def outline(ax: Axes, image: Image.Image, masks: list[np.ndarray], title: str) -> None:
    ax.imshow(image)
    colors = plt.get_cmap("hsv")(np.linspace(0, 1, len(masks) + 1))
    for mask, color in zip(masks, colors, strict=False):
        ax.imshow(np.where(mask[..., None], [*color[:3], 0.35], 0.0))
        ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.2)
    ax.set_title(f"{title}: {len(masks)} objects", color=INK, fontsize=10)
    ax.axis("off")


def example(data: Path, models: dict[str, str], objects: int, threshold: float, out: Path) -> None:
    """The first test picture with at least `objects` labels, so the choice does not depend on the scores."""
    truth = COCO(str(data / SUBSET / "test.json"))
    image_id = next(i for i in sorted(truth.getImgIds()) if len(truth.getAnnIds(i, OBJECT)) >= objects)
    image = Image.open(data / SUBSET / "images" / truth.imgs[image_id]["file_name"])
    panels = {"Labels": [truth.annToMask(a) for a in truth.loadAnns(truth.getAnnIds(image_id, OBJECT))]}
    for name, label in models.items():
        with (Path("runs/predictions") / name / f"{SUBSET}-test.jsonl").open() as lines:
            found = next(r for r in map(json.loads, lines) if r["image_id"] == image_id)["detections"]
        sure = [d for d in found if d["category_id"] == OBJECT and d["score"] >= threshold]
        panels[label] = [rle.decode(d["segmentation"]) for d in sure]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4), dpi=130)
    for ax, (title, masks) in zip(axes, panels.items(), strict=True):
        outline(ax, image, masks, title)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="+", metavar="NAME=LABEL", help="names in the results file, up to three"
    )
    parser.add_argument("--objects", type=int, default=16, help="labels in the example picture, at least")
    parser.add_argument("--threshold", type=float, default=0.5, help="lowest score drawn in the example")
    parser.add_argument("--data", type=Path, default=Path("data/coco"))
    parser.add_argument("--results", type=Path, default=Path("results/segmentation.json"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()

    models = dict(pair.split("=", 1) for pair in args.models)
    args.out.mkdir(exist_ok=True)
    clutter_chart(json.loads(args.results.read_text()), models, args.out / "clutter.png")
    example(args.data, models, args.objects, args.threshold, args.out / "example.png")
