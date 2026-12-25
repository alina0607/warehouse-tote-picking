"""Empty simulated totes with different ways of seeing and write the scores to results/picking.json."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from tote_picking.cell import scene
from tote_picking.cell.agent import Agent
from tote_picking.cell.camera import Camera
from tote_picking.cell.grasps import EARLIER_RULES, NO_PUSHES, THREE_CHANCES, Rules
from tote_picking.cell.planners import Planner, from_depth, from_model, from_truth
from tote_picking.cell.robot import Robot

RUNS = Path("runs")
BLIND = "-no-checks"  # added to a way: ignore the vacuum sensor and what failed before
RULES = {
    "": Rules(),
    "-three-chances": THREE_CHANCES,
    "-no-pushes": NO_PUSHES,
    "-earlier-rules": EARLIER_RULES,
    BLIND: Rules(),
}
SEEING = ("truth", "rfdetr-432x432", "rfdetr-792x960", "maskrcnn-amazon", "depth")
WAYS = (*SEEING, *("rfdetr-432x432" + how for how in RULES if how))
ITEMS = (8, 20)  # fewest and most items in a tote
SETTLE = 4.0  # seconds
ATTEMPTS = 1.5  # allowed picks per item


@lru_cache(maxsize=1)  # each worker would otherwise keep every model, 40 GB in total
def trained(way: str, rules: Rules) -> Planner:
    from tote_picking.perception.models import MaskRCNNSegmenter, RFDETRSegmenter

    if way == "maskrcnn-amazon":
        return from_model(MaskRCNNSegmenter(Path("data/archive/latest.pt")), rules)
    if way == "rfdetr-432x432":
        return from_model(RFDETRSegmenter("medium", RUNS / "medium-full/checkpoint_best_total.pth"), rules)
    checkpoint = RUNS / "medium-full-792x960/checkpoint_best_total.pth"
    return from_model(RFDETRSegmenter("medium", checkpoint, (792, 960)), rules)


def inside(cell: scene.Cell, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    places = np.array([cell.data.xpos[cell.body(k)] for k in range(len(cell.items))])
    return np.all(np.abs(places[:, :2] - centre) < half[:2], axis=1) & (places[:, 2] > 0)


def empty_tote(way: str, seed: int) -> dict[str, Any]:
    how = next((how for how in RULES if how and way.endswith(how)), "")
    way, rules = way.removesuffix(how), RULES[how]
    count = int(np.random.default_rng([seed, 2]).integers(ITEMS[0], ITEMS[1] + 1))
    cell = scene.build(seed, count)
    robot = Robot(cell)
    robot.wait(SETTLE)
    camera = Camera(cell)
    start = inside(cell, scene.TOTE, scene.TOTE_HALF)  # a few items miss the tote when it is filled
    if way == "truth":
        planner = from_truth(camera, rules)
    elif way == "depth":
        planner = from_depth(rules)
    else:
        planner = trained(way, rules)
    placed = inside(cell, scene.BIN, scene.BIN_HALF)
    singles = doubles = false_claims = 0

    def judge(claimed: bool) -> None:
        """What the simulator saw happen during the last pick."""
        nonlocal placed, singles, doubles, false_claims
        now = inside(cell, scene.BIN, scene.BIN_HALF)
        new = int((now & ~placed).sum())
        placed = now
        singles += new == 1
        doubles += new > 1
        false_claims += claimed and new == 0

    agent = Agent(robot, camera, planner, seed, rules, how != BLIND, judge)
    report = agent.run(round(ATTEMPTS * start.sum()))
    robot.wait(1.0)
    camera.close()
    delivered = start & inside(cell, scene.BIN, scene.BIN_HALF)
    outside = start & ~delivered & ~inside(cell, scene.TOTE, scene.TOTE_HALF)
    return {
        "seed": seed,
        "items": int(start.sum()),
        "delivered": int(delivered.sum()),
        "outside": int(outside.sum()),
        "attempts": report.attempts,
        "singles": singles,
        "doubles": doubles,
        "false_claims": false_claims,
        "no_seal": report.no_seal,
        "lost": report.lost,
        "pushed": report.pushed,
        "gave_up": report.gave_up,
        "seconds": round(report.seconds, 1),
    }


def summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals over all totes. The intervals come from resampling the totes 2,000 times."""
    names = ("delivered", "items", "attempts", "singles", "doubles", "false_claims", "outside", "seconds")
    table = np.array([[run[name] for name in names] for run in runs], dtype=float)
    draws = np.random.default_rng(0).integers(len(runs), size=(2000, len(runs)))

    def rates(sums: np.ndarray) -> dict[str, np.ndarray]:
        total = dict(zip(names, sums.T, strict=True))
        return {
            "share_delivered": total["delivered"] / total["items"],
            "share_outside": total["outside"] / total["items"],
            "single_picks_per_attempt": total["singles"] / total["attempts"],
            "double_picks_per_attempt": total["doubles"] / total["attempts"],
            "false_claims_per_attempt": total["false_claims"] / total["attempts"],
            "seconds_per_item": total["seconds"] / np.maximum(total["delivered"], 1),
        }

    values, spread = rates(table.sum(0)[None]), rates(table[draws].sum(1))
    out: dict[str, Any] = {name: int(total) for name, total in zip(names[:3], table.sum(0), strict=False)}
    for name, value in values.items():
        out[name] = [round(float(v), 4) for v in (value[0], *np.percentile(spread[name], [2.5, 97.5]))]
    return {"totes": len(runs), **out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ways", nargs="+", choices=[way + how for way in SEEING for how in RULES], default=WAYS
    )
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--totes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, help="keep the scores in this file")
    args = parser.parse_args()

    scores = json.loads(args.out.read_text()) if args.out and args.out.exists() else {}
    seeds = range(args.first_seed, args.first_seed + args.totes)
    with ProcessPoolExecutor(args.workers) as pool:
        for way in args.ways:
            runs = list(pool.map(empty_tote, [way] * len(seeds), seeds))
            scores[way] = {"first_seed": args.first_seed, **summary(runs), "runs": runs}
            print(way, {k: v for k, v in scores[way].items() if k != "runs"}, flush=True)
            if args.out:
                args.out.parent.mkdir(exist_ok=True)
                args.out.write_text(json.dumps(scores, indent=1) + "\n")
