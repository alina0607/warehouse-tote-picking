# Warehouse Tote Picking

**Can a newer transformer recognise objects in a warehouse tote faster than a traditional CNN, from smaller pictures?**

The model Amazon published for its warehouse pictures is a CNN, Mask R-CNN. This project fine-tunes a transformer,
RF-DETR, on pictures from the same dataset and compares the two with the same scoring script:

| | Amazon's CNN | Transformer, small pictures | Transformer, large pictures |
|---|---|---|---|
| Model | Mask R-CNN (2017), ResNet-50 | RF-DETR Medium (2025) | RF-DETR Medium (2025) |
| Picture size the model works on | 800x956 | **432x432, a quarter of the pixels** | 792x960 |
| Time per picture, Apple M5, half precision | 165 ms | **32 ms, 5.1 times faster** | **101 ms, 1.6 times faster** |
| Time per picture, NVIDIA A10, full precision | 46 ms | **35 ms, 1.3 times faster** | 77 ms |
| Objects found (mAP50) | 76.5 | 78.9 | **86.1** |

**Yes: with a quarter of the pixels, the transformer is faster and still finds more.** With pictures as large as the
CNN's, it is 9.6 points ahead. On an Apple M5 in half precision, it is also 1.6 times faster; on an NVIDIA A10 in full
precision, it is slower. Half precision was not measured on the A10. The times on the M5 leave out unsure masks, which
costs each model 0.3 to 1.3 points of its score.

mAP50 is a score from 0 to 100 for finding every object without false alarms; an outline counts when it overlaps the
label by at least half. Both transformers are also ahead on two kinds of totes they were never trained on.

**Does the robot arm pick better with it? In simulation, no.** On 100 simulated totes, the arm delivers 93.7% of the
items with the small-picture transformer and 93.4% with Amazon's CNN, which is no clear difference. What helps most is
checking every pick and trying again, and pushing over the items that stand upright.

![A simulated arm empties a tote](docs/picking.gif)

*The first test tote, not picked by result, at 4 times the speed. Right: what the small-picture transformer sees, and
the place it picks. The arm delivers 9 of 11 items in 15 attempts, two of them pushes. It leaves two items for a
person; one of them had failed twice.*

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
4. places the item, or remembers which item failed and tries the others first. After two failures it leaves the item
   for a person,
5. pushes over what stands on edge when nothing can be picked, because from above such an item offers no flat place.

The models saw no simulated pictures in training.

**8. Found a mistake in the simulation and corrected it.** While looking into why picks failed, I saw cans and bottles
still rolling after the picture was taken, so the cup came down next to them. Their rolling resistance was set but had
no effect. All arm scores measured before are replaced. The scores on real pictures are not affected.

**9. Looked at what the arm leaves behind.** On 40 development totes, more than half of the items left in the tote had
never been touched. Most were bags, cartons and bottles standing upright. Accepting steeper surfaces did not help, so
the arm now pushes them over with the cup and picks them afterwards. Two smaller changes came with it: items picked at
an angle are turned upright more slowly, and an outline longer than any item no longer counts as one item.

**10. Gave up earlier on items that keep failing.** Many attempts went to surfaces that leak. The arm now leaves an
item for a person after two failures instead of three.

**11. Tested on 100 new totes.** Every round of changes was followed by a test on totes that were not used before. The
rules were fixed before the last test, and nine ways of picking were compared on the same totes.

**12. Made recognition faster without new training.** The first times were measured with 32-bit numbers and with every
candidate mask, although the arm only uses masks that score above 0.15. Now all three models can compute in half
precision, with 16 bits, and skip the unsure masks. I scored them again on all test pictures to see what that costs.
The picking tests ran in full precision.

## Result

### Recognition

Both versions of RF-DETR Medium score higher than Amazon's checkpoint on all three test splits. Both can also be
faster, depending on the hardware and the precision.

Object masks on the test splits, mAP50 / mAP75 in percent:

| Model | mix-object-tote | zoomed-out-tote | same-object | Time per picture |
|---|---|---|---|---|
| Mask R-CNN, checkpoint published by Amazon | 76.5 / 58.4 | 32.1 / 23.3 | 10.1 / 9.1 | 230 ms |
| RF-DETR Nano, pretrained on COCO only | 15.1 / 9.3 | 6.4 / 3.3 | 16.6 / 12.8 | 41 ms |
| RF-DETR Nano 312x312, 4,000 pictures | 68.6 / 50.2 | 38.8 / 28.3 | 20.9 / 19.0 | 41 ms |
| RF-DETR Nano 312x312, all pictures | 72.8 / 54.5 | 36.4 / 27.5 | 14.8 / 13.0 | 41 ms |
| **RF-DETR Medium 432x432, all pictures** | 78.9 / 63.3 | 42.4 / 34.3 | 22.6 / 21.5 | **76 ms** |
| **RF-DETR Medium 792x960, all pictures** | **86.1 / 74.2** | **70.5 / 59.8** | **47.0 / 45.5** | 248 ms |

Fine-tuning took 5 epochs on the training split of mix-object-tote. Times are medians on an Apple M5 in full precision
with all candidate masks, over 80 to 250 random test pictures. RF-DETR always takes the same time. Mask R-CNN takes
longer the more it finds: half of the pictures took between 167 and 319 ms.

The same models when they skip masks that score 0.15 or less, as in the picking cell:

| Model | Time, full precision | Time, half precision | mAP50, all masks | mAP50, half precision, unsure masks skipped |
|---|---|---|---|---|
| Mask R-CNN, checkpoint published by Amazon | 197 ms | **165 ms** | 76.5 | 75.2 |
| RF-DETR Medium 432x432 | 48 ms | **32 ms** | 78.9 | 78.6 |
| RF-DETR Medium 792x960 | 220 ms | **101 ms** | 86.1 | 85.4 |

Medians over the same 200 random test pictures of mix-object-tote on an Apple M5. For Mask R-CNN, one step stays in
full precision, because Apple's GPUs cannot do it in half. Half precision alone changes mAP50 by at most 0.4 points on
any test split; the rest is the price of skipping masks.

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
- **The price is time.** Large pictures take 3.1 times longer on an Apple M5 in half precision and 2.2 times longer on
  an NVIDIA A10 in full precision. Which version fits depends on how long the arm can wait.
- **Half precision costs almost nothing and helps the transformer most.** The large one needs 54% less time, the small
  one 33% and the CNN 16%.
- **The smallest RF-DETR is not enough.** Nano stays 3.7 points behind Amazon's model on familiar pictures.
- **More pictures of one kind can hurt on another.** Going from 4,000 to all pictures raised Nano on mix-object-tote and
  lowered it on both transfer subsets.
- **Identical objects are still hard.** With 6 to 10 of them in a picture (76 pictures), RF-DETR Medium reaches 7.2
  mAP50 with small and 26.4 with large pictures. Nano, only pretrained, reaches 30.0.
- **Totes in the other warehouse.** RF-DETR Medium finds the tote itself with 93.2 mAP50 on small and 83.9 on large
  pictures. Amazon's checkpoint scores 0: its tote masks also cover the equipment around the tote.

### Picking in simulation

100 totes with 1,450 items, none used during development. The arm may try 1.5 times per item, and a push counts as an
attempt.

| How the arm sees | Items delivered | Attempts that deliver one item | Arm time per item |
|---|---|---|---|
| Exact outlines from the simulator | 94.3% (93.0 to 95.5) | 78.2% (75.5 to 81.1) | 10.9 s |
| **RF-DETR Medium 432x432** | 93.7% (92.3 to 95.1) | 77.0% (74.4 to 80.0) | 11.0 s |
| Mask R-CNN, checkpoint published by Amazon | 93.4% (91.9 to 94.9) | 77.0% (74.5 to 79.9) | 11.0 s |
| RF-DETR Medium 792x960 | 93.3% (91.9 to 94.7) | 77.1% (74.3 to 80.1) | 11.0 s |
| No model: highest flat place in the depth picture | 90.1% (87.5 to 92.4) | 68.0% (64.8 to 71.6) | 12.2 s |
| RF-DETR Medium 432x432, three failures allowed | 94.2% (92.8 to 95.7) | 74.4% (71.6 to 77.5) | 11.4 s |
| RF-DETR Medium 432x432, without pushing | 87.5% (85.5 to 89.5) | 82.4% (79.7 to 85.2) | 10.4 s |
| RF-DETR Medium 432x432, rules before step 9 | 87.4% (85.3 to 89.3) | 80.3% (77.6 to 83.2) | 10.2 s |
| RF-DETR Medium 432x432, without checks | 64.8% (58.6 to 71.1) | 49.2% (43.1 to 55.6) | 18.4 s |

In brackets: 95% intervals from resampling the totes. The differences below compare the same totes.

- **Checking matters most.** Without the vacuum check, the memory of failures and the pushes that depend on them, the
  arm delivers 28.9 points fewer items (23.2 to 35.0), and 51% of its attempts end with an item reported as placed that
  is not in the bin.
- **Pushing delivers more, but takes longer.** It adds 6.1 points to the items delivered (4.8 to 7.5). In return, 5.3
  points fewer attempts deliver an item (4.2 to 6.5), mostly because a push counts as an attempt and delivers nothing,
  and each delivered item takes 0.6 seconds more (0.5 to 0.7). Without pushing, the other changes since step 9 deliver
  no more than the rules before it (+0.1, -1.3 to +1.7).
- **Giving up earlier saves time.** With two failures allowed instead of three, 2.6 points more attempts succeed (1.7
  to 3.6) and each delivered item takes 0.3 seconds less (0.2 to 0.5). The arm may deliver slightly fewer items; the
  difference is not clear (-0.6, -1.4 to +0.3).
- **The transformer does not pick better than Amazon's CNN here.** All three models are level: the small one is 0.3
  points ahead of the CNN in items delivered (-0.6 to +1.2) and the large one 0.1 behind (-0.9 to +0.7). In the test
  before this one, on 100 other totes and with three failures allowed, the small one was 1.2 points behind (0.2 to
  2.4); that gap did not show up again. Better scores on real pictures did not mean better picks.
- **A model is better than depth alone.** With RF-DETR on small pictures, 9.0 points more attempts succeed (6.6 to
  11.5), 3.6 points more items are delivered (1.7 to 5.7) and each takes 1.1 seconds less (0.8 to 1.5).
- **Seeing is a small part of what is left.** Exact outlines deliver only 0.6 to 1.0 points more than the models. About
  3% of the items leak so much that the cup can never hold them, so no way of seeing can deliver more than 97%.
- **What still fails.** With the small model, the cup did not hold in 9% of the attempts and the item dropped in 8%.
  Another 6% were pushes. One known weakness is an outline around several items: failures inside it count for all of
  them. In one tote of the test before, the arm stopped early because of this and delivered 8 of 17 items, against 14
  with Amazon's CNN.
- **Faster recognition does not make the arm faster here.** An attempt takes about 8.6 seconds of arm movement. Even in
  half precision, the small model saves only about 0.1 seconds per picture on an Apple M5, too little to matter next to
  that.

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
[results/picking.json](results/picking.json), for every tote. The times are in
[results/speed.json](results/speed.json).

## Try it

Film the simulated arm emptying a tote, with the trained small-picture transformer. This needs no training and none of
Amazon's pictures. Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/alina0607/warehouse-tote-picking.git
cd warehouse-tote-picking
uv venv --python 3.12
uv pip install -e ".[perception,sim,dev]"
.venv/bin/python scripts/fetch_robot.py     # arm model for the simulation, 35 MB
.venv/bin/python scripts/fetch_model.py     # trained RF-DETR Medium 432x432, 142 MB
.venv/bin/python scripts/pick_demo.py --seed 5000 --items 11 --out results/demo.gif
```

The last command takes about 25 seconds on an Apple M5 and writes the film at the top of this page to
`results/demo.gif`; on other hardware, single picks may differ. Another `--seed` fills the tote with other items.

## Setup for training and scoring

After installing as above:

```bash
.venv/bin/pytest
.venv/bin/python scripts/fetch_data.py      # 20 GB download, 20 GB unpacked
.venv/bin/python scripts/prepare_data.py    # smaller copies, 12 GB in data/coco
```

## Reproduce

```bash
.venv/bin/python scripts/fetch_data.py baseline   # Amazon's checkpoint
.venv/bin/python scripts/train_segmentation.py medium-full --size medium --pictures 0 --epochs 5 --batch 8 --accumulate 1
.venv/bin/python scripts/evaluate_segmentation.py maskrcnn maskrcnn-amazon mix-object-tote
.venv/bin/python scripts/evaluate_segmentation.py rfdetr rfdetr-medium-full mix-object-tote --size medium \
    --checkpoint runs/medium-full/checkpoint_best_total.pth
.venv/bin/python scripts/compare_models.py rfdetr-medium-full maskrcnn-amazon mix-object-tote
.venv/bin/python scripts/time_models.py --pictures 200 --out results/speed.json
```

For the large pictures, add `--resolution 792 960` to training and scoring, and train with
`--batch 2 --accumulate 4 --warmup 800`. For half precision, add `--half` to scoring.

The full picking test needs both trained RF-DETR Medium models and Amazon's checkpoint. Only the small-picture model
can be downloaded; the large one has to be trained:

```bash
.venv/bin/python scripts/evaluate_picking.py --first-seed 5000 --totes 100 --out results/picking.json
```

`fetch_model.py` puts the model where training the small one would save it. To train your own under the same name, move
the downloaded one away first.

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
  Real-Time Detection Transformers", ICLR 2026. The
  [published model](https://github.com/alina0607/warehouse-tote-picking/releases/tag/rfdetr-medium-432x432) is
  RF-DETR-Seg Medium, fine-tuned here on ARMBench pictures.
- UR10e arm model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD 3-Clause. It is
  downloaded by a script and not redistributed here.
