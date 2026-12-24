"""Shrink the ARMBench pictures to at most 1224 pixels wide and scale the labels with them.

Every model resizes its input further, so this only saves disk reads and decoding time.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from PIL import Image

MAX_SIDE = 1224
CATEGORY_IDS = {"tote": 1, "object": 2}


def shrink(name: str, source: Path, target: Path) -> tuple[str, int, int, int, int]:
    """Returns the old and the new size. Files that already exist are kept."""
    with Image.open(source / name) as image:
        old = image.size
        scale = min(1, MAX_SIDE / max(old))
        new = tuple(round(s * scale) for s in old)
        if not (target / name).exists():
            image.draft("RGB", new)
            part = target / f"{name}.part"
            image.convert("RGB").resize(new, Image.Resampling.LANCZOS).save(part, "JPEG", quality=92)
            part.rename(target / name)
    return name, *old, *new


def scale_annotation(a: dict[str, Any], category: int, sx: float, sy: float) -> dict[str, Any]:
    x, y, w, h = a["bbox"]
    return {
        "id": a["id"],
        "image_id": a["image_id"],
        "category_id": category,
        "iscrowd": a["iscrowd"],
        "bbox": [round(v, 2) for v in (x * sx, y * sy, w * sx, h * sy)],
        "area": round(a["area"] * sx * sy, 2),
        "segmentation": [
            [round(v * (sy if i % 2 else sx), 2) for i, v in enumerate(part)] for part in a["segmentation"]
        ],
    }


def prepare(subset: Path, out: Path, pool: ProcessPoolExecutor) -> None:
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen = {}
    for labels in sorted(subset.glob("*.json")):
        coco = json.loads(labels.read_text())
        # A few pictures share one id, so nobody can tell whose labels are whose. Leave them out.
        uses = Counter(i["id"] for i in coco["images"])
        images = {i["id"]: i for i in coco["images"] if uses[i["id"]] == 1}
        dropped = len(coco["images"]) - len(images)
        names = sorted({i["file_name"] for i in images.values()})
        for name in names:
            if seen.setdefault(name, labels.stem) != labels.stem:
                raise SystemExit(f"{name} is in both {seen[name]} and {labels.stem}")
        # The numbers differ between subsets: 1 means tote in two of them and object in the third.
        category = {c["id"]: CATEGORY_IDS[c["name"].lower()] for c in coco["categories"]}
        work = partial(shrink, source=subset / "images", target=out / "images")
        sizes = {name: size for name, *size in pool.map(work, names, chunksize=32)}
        for image in images.values():
            old_w, old_h, new_w, new_h = sizes[image["file_name"]]
            if (image["width"], image["height"]) != (old_w, old_h):
                raise SystemExit(f"{image['file_name']}: labels and picture disagree about the size")
            image.update(width=new_w, height=new_h, scale=[new_w / old_w, new_h / old_h])
        annotations = [
            scale_annotation(a, category[a["category_id"]], *images[a["image_id"]]["scale"])
            for a in coco["annotations"]
            if a["image_id"] in images
        ]
        for image in images.values():
            del image["scale"]
        categories = [{"id": i, "name": name} for name, i in CATEGORY_IDS.items()]
        result = {"images": list(images.values()), "annotations": annotations, "categories": categories}
        (out / labels.name).write_text(json.dumps(result))
        print(
            f"{out.name}/{labels.stem}: {len(images)} pictures, {len(annotations)} labels, {dropped} dropped",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subsets", nargs="*", help="default: all")
    parser.add_argument("--source", type=Path, default=Path("data/armbench-full/armbench-segmentation-0.1"))
    parser.add_argument("--out", type=Path, default=Path("data/coco"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for subset in args.subsets or [p.name for p in sorted(args.source.iterdir()) if p.is_dir()]:
            prepare(args.source / subset, args.out / subset, pool)
