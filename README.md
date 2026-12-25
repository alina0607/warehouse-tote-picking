# Warehouse Tote Picking

**Can a newer transformer recognise objects in a warehouse tote faster than a traditional CNN, from smaller pictures?**

The model Amazon published for its warehouse pictures is a CNN, Mask R-CNN. This project fine-tunes a transformer,
RF-DETR, on pictures from the same dataset and compares the two with the same scoring script:

| | Amazon's CNN | Transformer, small pictures | Transformer, large pictures |
|---|---|---|---|
| Model | Mask R-CNN (2017), ResNet-50 | RF-DETR Medium (2025) | RF-DETR Medium (2025) |
| Picture size the model works on | 800x956 | **432x432, a quarter of the pixels** | 792x960 |
| Time per picture, Apple M5 | 230 ms | **76 ms, 3 times faster** | 248 ms |
| Time per picture, NVIDIA A10 | 46 ms | **35 ms, 1.3 times faster** | 77 ms |
| Objects found (mAP50) | 76.5 | 78.9 | **86.1** |

**Yes: with a quarter of the pixels, the transformer is faster and still finds more.** With pictures as large as the
CNN's, it is 9.6 points ahead, but no longer faster.

mAP50 is a score from 0 to 100 for finding every object without false alarms; an outline counts when it overlaps the
label by at least half. Both transformers are also ahead on two kinds of totes they were never trained on.

**Does the robot arm pick better with it? In simulation, no.** On 100 simulated totes, the arm delivers 87.9% of the
items with the small-picture transformer and 88.5% with Amazon's CNN, which is no clear difference. What helps most is
checking every pick and trying again.

![A simulated arm empties a tote](docs/picking.gif)

*The first test tote, not picked by result, at 4 times the speed. Right: what the small-picture transformer sees, and
the place it picks. The arm delivers all 15 items in 22 attempts: 3 times the cup does not hold, 5 times the item drops,
and once two items come up together.*

![Labels and predictions on one full tote](docs/example.png)

*The first test picture with at least 16 labelled objects, not picked by score. Masks scoring 0.5 or more are drawn.*

## Situation

Before a warehouse robot can pick an object, it has to see where that object ends and the next one begins. In a full
tote, objects overlap, bend, shine and hide each other.

Amazon published [ARMBench](https://arxiv.org/abs/2303.16382), a set of labelled pictures from its warehouses, together
with a trained Mask R-CNN. This is a traditional CNN design from 2017. It works on large pictures, about 800x956
pixels, and it gets worse as totes fill up: from 94.2 mAP50 with up to 5 objects to 68.0 with more than 25.

Speed matters too. The arm cannot choose its next pick before the model has answered, and it usually has to look again
after every pick. Newer transformer models promise good outlines from smaller pictures, which means less to compute.

## Task

1. Train a newer transformer that recognises objects faster than Amazon's CNN, from smaller pictures, without finding
   fewer of them.
2. Compare the two fairly: same test pictures, same scoring, and no test picture used in training.
3. Check that the model also works on totes it was not trained on.
4. Use it in a simulated picking cell with an industrial arm that picks, verifies, recovers and places, and measure
   whether better outlines lead to better picks. Nothing here has been tested on a real robot.

## Action

**1. Checked the data before training.** ARMBench segmentation has three subsets. Only the training split of the first
one is used for training.

| Subset | Train | Validation | Test | What is different |
|---|---|---|---|---|
| mix-object-tote | 30,991 | 6,651 | 6,605 | close-up, mixed objects |
| zoomed-out-tote | 4,083 | 874 | 880 | another warehouse, camera further away |
| same-object | 2,320 | 496 | 507 | identical objects packed together, often no tote |

The labels have traps:

- **Category numbers differ.** Category 1 is the tote in two subsets and the object in the third.
- **Two pictures share one id** in the training split and again in the validation split. Their labels cannot be told
  apart, so all four pictures are left out.
- **The splits are not alike.** In the original files, 30% of the test pictures of mix-object-tote are 1224x1024, but
  fewer than 1% of the training pictures.

**2. Built one scoring script for all models.** Amazon's checkpoint and every RF-DETR go through the same code, which
also groups the scores by how full the tote is.

**3. Started with the smallest pictures, then scaled where the scores pointed.** RF-DETR Nano on 4,000 pictures reached
68.6 mAP50. All pictures raised it to 72.8, still behind Amazon's 76.5, and furthest behind in full totes. So the next
model was RF-DETR Medium, which is larger and sees the tote at 432x432 pixels instead of 312x312.

**4. Moved training to a rented GPU.** RF-DETR Medium trained for 2 h 32 min on an NVIDIA A10, for about $4, with a
script that saves its progress and continues after an interruption.

**5. Trained the same model again on large pictures.** Everything else stayed the same: training pictures, epochs,
learning rate and pictures per weight update. The difference between the two runs shows what the small pictures cost.

**6. Measured how certain the gap is.** [scripts/compare_models.py](scripts/compare_models.py) resamples the test
pictures 1,000 times and scores both models each time.

**7. Built a picking cell in MuJoCo.** A UR10e arm with a suction cup empties a tote of 8 to 20 random cartons, bags,
cans and bottles into a bin. For every pick it

1. takes a picture with depth from above and outlines the objects,
2. chooses a flat place on an item that nothing lies on,
3. presses the cup on, switches the vacuum on and checks whether it holds, before and after lifting,
4. places the item, or remembers which item failed and tries the others first. After three failures it leaves the item
   for a person.

The models saw no simulated pictures in training.

**8. Found a mistake in the simulation, corrected it and tested again.** While looking into why picks failed, I saw cans
and bottles still rolling after the picture was taken, so the cup came down next to them. Their rolling resistance was
set but had no effect. The arm scores published here before came from that simulation and are replaced. The scores on
real pictures are not affected.

With the corrected simulation I also changed two rules, using development totes only: the arm now remembers failures per
item instead of per place, and it accepts rougher and slightly steeper surfaces when nothing better is left. Seven ways
of picking were then compared on the same 100 new totes. The 200 totes of earlier test rounds were not used again.

## Result

### Recognition

Both versions of RF-DETR Medium score higher than Amazon's checkpoint on all three test splits. The small one is also
faster.

Object masks on the test splits, mAP50 / mAP75 in percent:

| Model | mix-object-tote | zoomed-out-tote | same-object | Time per picture |
|---|---|---|---|---|
| Mask R-CNN, checkpoint published by Amazon | 76.5 / 58.4 | 32.1 / 23.3 | 10.1 / 9.1 | 230 ms |
| RF-DETR Nano, pretrained on COCO only | 15.1 / 9.3 | 6.4 / 3.3 | 16.6 / 12.8 | 41 ms |
| RF-DETR Nano 312x312, 4,000 pictures | 68.6 / 50.2 | 38.8 / 28.3 | 20.9 / 19.0 | 41 ms |
| RF-DETR Nano 312x312, all pictures | 72.8 / 54.5 | 36.4 / 27.5 | 14.8 / 13.0 | 41 ms |
| **RF-DETR Medium 432x432, all pictures** | 78.9 / 63.3 | 42.4 / 34.3 | 22.6 / 21.5 | **76 ms** |
| **RF-DETR Medium 792x960, all pictures** | **86.1 / 74.2** | **70.5 / 59.8** | **47.0 / 45.5** | 248 ms |

Fine-tuning took 5 epochs on the training split of mix-object-tote. Times are medians on an Apple M5, over 80 to 250
random test pictures. RF-DETR always takes the same time. Mask R-CNN takes longer the more it finds: half of the
pictures took between 167 and 319 ms.

The gap to Amazon's checkpoint in mAP50, with its 95% interval:

| Test split | RF-DETR Medium 432x432 | RF-DETR Medium 792x960 |
|---|---|---|
| mix-object-tote | +2.4 (+2.1 to +2.7) | +9.6 (+9.2 to +9.8) |
| zoomed-out-tote | +10.3 (+9.1 to +11.4) | +38.4 (+37.1 to +39.6) |
| same-object | +12.5 (+8.3 to +16.8) | +36.9 (+31.5 to +42.0) |

The interval comes from resampling the test pictures 1,000 times. It covers the choice of pictures, not the luck of
one training run.

![mAP50 by number of objects in the picture](docs/clutter.png)

#### What the scores show

- **Large pictures help most where objects look small or hide each other.** With more than 25 objects, large pictures
  raise RF-DETR Medium from 69.4 to 80.1 mAP50. Amazon's model reaches 68.0. With up to 5 objects, all three are above
  94.
- **Large pictures also carry over better to unfamiliar totes:** from 42.4 to 70.5 with the camera further away, and
  from 22.6 to 47.0 with identical objects.
- **The price is time.** Large pictures take 3.3 times longer on an Apple M5 and 2.2 times longer on an NVIDIA A10.
  Which version fits depends on how long the arm can wait.
- **The smallest RF-DETR is not enough.** Nano stays 3.7 points behind Amazon's model on familiar pictures.
- **More pictures of one kind can hurt on another.** Going from 4,000 to all pictures raised Nano on mix-object-tote and
  lowered it on both transfer subsets.
- **Identical objects are still hard.** With 6 to 10 of them in a picture (76 pictures), RF-DETR Medium reaches 7.2
  mAP50 with small and 26.4 with large pictures. Nano, only pretrained, reaches 30.0.
- **Totes in the other warehouse.** RF-DETR Medium finds the tote itself with 93.2 mAP50 on small and 83.9 on large
  pictures. Amazon's checkpoint scores 0: its tote masks also cover the equipment around the tote.

### Picking in simulation

100 totes with 1,435 items, none used during development. The arm may try 1.5 times per item.

| How the arm sees | Items delivered | Attempts that deliver one item |
|---|---|---|
| Exact outlines from the simulator | 89.8% (88.3 to 91.3) | 80.5% (77.7 to 83.4) |
| Mask R-CNN, checkpoint published by Amazon | 88.5% (86.7 to 90.2) | 79.1% (76.3 to 82.0) |
| **RF-DETR Medium 432x432** | 87.9% (85.7 to 90.0) | 80.4% (77.6 to 83.3) |
| No model: highest flat place in the depth picture | 87.7% (85.1 to 90.0) | 71.9% (68.5 to 75.2) |
| RF-DETR Medium 792x960 | 87.6% (85.7 to 89.4) | 79.4% (76.5 to 82.2) |
| RF-DETR Medium 432x432, earlier rules | 85.9% (83.8 to 88.0) | 71.1% (67.8 to 74.5) |
| RF-DETR Medium 432x432, without checks | 65.8% (59.6 to 71.9) | 51.0% (44.9 to 57.6) |

In brackets: 95% intervals from resampling the totes. The differences below compare the same totes.

- **Checking matters most.** Without the vacuum check and the memory of failures, the arm delivers 22.1 points
  fewer items (16.6 to 27.9), and 49% of its attempts end with an item reported as placed that is not in the bin.
- **Outlines save attempts, not items.** With RF-DETR on small pictures, 8.5 points more attempts succeed than with
  depth alone (6.1 to 10.9), and each delivered item takes about 1 second less. Given enough attempts, depth alone
  delivers about as many items (difference 0.3, -1.5 to +2.1).
- **The transformer does not pick better than Amazon's CNN here.** Per attempt, the small one is 1.2 points ahead (-0.5
  to +2.9) and the large one 0.2 (-1.1 to +1.7). In items delivered, they are 0.6 and 0.9 points behind. None of these
  gaps is clear.
- **Better scores on pictures did not mean better picks.** The large-picture model is the best on real pictures, but
  level with the small one here (-1.0 per attempt, -2.5 to +0.6). The earlier simulation showed it 3.4 points behind;
  that gap did not hold up.
- **Seeing is a small part of what is left.** With exact outlines, as many attempts succeed as with the small model
  (+0.1, -1.6 to +1.8) and 1.9 points more items are delivered (0.4 to 3.5). One attempt in five still fails.
- **What still fails.** On 40 development totes, half of the failed attempts were items dropped while lifting, mostly
  held far from their centre of mass, and a third were leaking surfaces. Cans and bottles are no longer a problem: with
  a tight surface, 3% of the attempts on them failed. That they looked hard before came from the mistake in the
  simulation.
- **The new rules help.** Compared with the earlier ones, 9.2 points more attempts succeed (6.9 to 11.5) and 2.0 points
  more items are delivered (0.1 to 3.8).
- **One weakness of the new rule.** In one tote, the small model drew a single outline around everything. Three failures
  inside it made the arm leave the whole tote to a person, after 3 of 12 items. I found this in the test, so it is
  reported and not fixed here.
- **Faster recognition saves little time here.** An attempt takes about 8 seconds of arm movement; the small model
  saves about 0.15 seconds per picture on an Apple M5.

### Limits

- **Simulation only.** Nothing here has run on a real robot, and the rates say nothing about one. The mistake described
  in step 8 shows how much a simulation can mislead. How often surfaces leak (one in eight), the weights and
  the strength of the suction are my assumptions, and the items are simple shapes.
- **Arm time without computing time.** The simulation stands still while the model works.
- **One training run per model.** Another random seed would shift the scores.
- **A newer model against an older one.** RF-DETR starts from more recent pretraining, and how Amazon trained its
  checkpoint is not known here, including the picture size; 800x956 is what it works on when used. The comparison says
  which model does better, not whether that is due to the transformer.
- **Not the paper's scores.** Amazon's checkpoint is a torchvision Mask R-CNN; the paper describes another
  implementation, and its scoring may differ.
- **COCO has no "object" class.** For the pretrained model, anything it recognises counts as an object.

All scores are in [results/segmentation.json](results/segmentation.json), also by number of objects per picture, and in
[results/picking.json](results/picking.json), for every tote.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -e ".[perception,sim,dev]"
.venv/bin/pytest
.venv/bin/python scripts/fetch_data.py      # 20 GB download, 20 GB unpacked
.venv/bin/python scripts/prepare_data.py    # smaller copies, 12 GB in data/coco
.venv/bin/python scripts/fetch_robot.py     # arm model for the simulation, 35 MB
```

## Reproduce

```bash
.venv/bin/python scripts/fetch_data.py baseline   # Amazon's checkpoint
.venv/bin/python scripts/train_segmentation.py medium-full --size medium --pictures 0 --epochs 5 --batch 8 --accumulate 1
.venv/bin/python scripts/evaluate_segmentation.py maskrcnn maskrcnn-amazon mix-object-tote
.venv/bin/python scripts/evaluate_segmentation.py rfdetr rfdetr-medium-full mix-object-tote --size medium \
    --checkpoint runs/medium-full/checkpoint_best_total.pth
.venv/bin/python scripts/compare_models.py rfdetr-medium-full maskrcnn-amazon mix-object-tote
```

For the large pictures, add `--resolution 792 960` to training and scoring, and train with
`--batch 2 --accumulate 4 --warmup 800`.

The picking cell needs both trained RF-DETR Medium models and Amazon's checkpoint:

```bash
.venv/bin/python scripts/evaluate_picking.py --first-seed 3000 --totes 100 --out results/picking.json
.venv/bin/python scripts/pick_demo.py --seed 3000 --items 15 --attempts 22
```

On a rented NVIDIA A10 with [scripts/train_on_modal.py](scripts/train_on_modal.py), RF-DETR Medium trained for 2 h 32
min on small pictures and 7 h 9 min on large ones, for about $4 and $11. It used up to 18.7 and 20.6 GB of GPU memory.
Nano trained on a 32 GB Mac (Apple M5) in 12 hours, while the Mac was also doing other work.

## Related work

Scores on the mix-object-tote test split as reported by the authors, in percent:

| Model | Backbone | mAP50 | mAP75 |
|---|---|---|---|
| Mask R-CNN ([ARMBench](https://arxiv.org/abs/2303.16382), Amazon 2023) | ResNet-50 | 72 | 61 |
| Deformable DETR ([in RISE](https://arxiv.org/abs/2407.01302)) | Swin-L | 77.0 | 63.4 |
| Mask2Former ([in RISE](https://arxiv.org/abs/2407.01302)) | transformer | 81.2 | 74.0 |
| [RoboLLM](https://arxiv.org/abs/2310.10221), 2023 | BEiT-3 base | 82 | 67 |
| [RISE](https://arxiv.org/abs/2407.01302), 2024 | Swin-L | 86.4 | 77.5 |

These cannot be compared directly with the scores above, because the scoring may differ. RISE reports more than either
model trained here.

On the transfer subsets, the published mAP50 is 25 and 11 for Mask R-CNN, and 57 and 15 for RoboLLM
(zoomed-out-tote, same-object).

## Credits

- Pictures and labels: [ARMBench](http://armbench.com), Amazon.com, Inc.,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from
  [Hugging Face](https://huggingface.co/datasets/amazon/armbench-segmentation). They are resized here and not
  redistributed, except the picture in `docs/example.png`, which has outlines drawn on it. Mitash et
  al., "ARMBench: An object-centric benchmark dataset for robotic manipulation", 2023.
- [RF-DETR](https://github.com/roboflow/rf-detr), Apache 2.0. Robinson et al., "RF-DETR: Neural Architecture Search for
  Real-Time Detection Transformers", ICLR 2026.
- UR10e arm model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD 3-Clause. It is
  downloaded by a script and not redistributed here.
