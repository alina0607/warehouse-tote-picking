"""Fine-tune RF-DETR segmentation on mix-object-tote. Run again with --resume to continue."""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from tote_picking.perception.models import RFDETR_SIZES, pick_device

SUBSET = "mix-object-tote"  # The transfer sets are for testing only.


def sample_split(data: Path, split: str, pictures: int, out: Path) -> int:
    """Write a COCO file with a random choice of pictures. Larger choices contain the smaller ones."""
    coco = json.loads((data / SUBSET / f"{split}.json").read_text())
    images = sorted(coco["images"], key=lambda i: i["id"])
    random.Random(0).shuffle(images)
    images = images[:pictures] if pictures else images
    ids = {i["id"] for i in images}
    coco["images"] = [{**i, "file_name": f"images/{i['file_name']}"} for i in images]
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    out.mkdir(parents=True, exist_ok=True)
    (out / "_annotations.coco.json").write_text(json.dumps(coco))
    link = out / "images"
    if not link.exists():
        link.symlink_to((data / SUBSET / "images").resolve())
    return len(images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="name of the run, stored in runs/")
    parser.add_argument("--size", choices=RFDETR_SIZES, default="nano")
    parser.add_argument(
        "--resolution", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), help="multiples of 24"
    )
    parser.add_argument("--pictures", type=int, default=0, help="training pictures, 0 for all")
    parser.add_argument("--val-pictures", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=1, help="batches per weight update")
    parser.add_argument("--warmup", type=int, default=200, help="batches with a rising learning rate")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/coco"))
    args = parser.parse_args()

    out = Path("runs") / args.run
    if (out / "last.ckpt").exists() and not args.resume:
        raise SystemExit(f"{out} already holds a run; pass --resume or choose another name")
    dataset = out / "dataset"
    pictures = sample_split(args.data, "train", args.pictures, dataset / "train")
    sample_split(args.data, "val", args.val_pictures, dataset / "valid")

    import rfdetr

    resolution = {"resolution": tuple(args.resolution)} if args.resolution else {}
    model = getattr(rfdetr, RFDETR_SIZES[args.size])(device=pick_device(), **resolution)
    start = time.time()
    model.train(
        dataset_dir=str(dataset),
        output_dir=str(out),
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.accumulate,
        lr=args.lr,
        num_workers=args.workers,
        lr_scheduler="cosine",
        warmup_epochs=min(1.0, args.warmup * args.batch / pictures),
        checkpoint_interval=10,  # last.ckpt is written every epoch unless this is 1
        resume=str(out / "last.ckpt") if args.resume else None,
        device=pick_device(),
        seed=0,
    )
    seconds = time.time() - start
    print(f"{seconds / 60:.1f} min, torch {torch.__version__}")
