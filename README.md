# Warehouse Tote Picking

**Can a newer transformer recognise objects in a warehouse tote faster than a traditional CNN, from smaller pictures?**

The model Amazon published for its warehouse pictures is a CNN, Mask R-CNN. This project fine-tunes a transformer,
RF-DETR, on pictures from the same dataset and compares the two with the same scoring script:

| | Amazon's CNN | Transformer, trained here |
|---|---|---|
| Model | Mask R-CNN (2017), ResNet-50 | RF-DETR Medium (2025) |
| Picture size the model works on | 800x956 | **432x432, a quarter of the pixels** |
| Time per picture, Apple M5 | 268 ms | **75 ms, 3.6 times faster** |
| Time per picture, NVIDIA A10 | 46 ms | **35 ms, 1.3 times faster** |
| Objects found (mAP50) | 76.5 | **78.9** |

mAP50 is a score from 0 to 100 for finding every object without false alarms; an outline counts when it overlaps the
label by at least half. The transformer is also ahead on two kinds of totes it was never trained on.

![Labels and predictions on one full tote](docs/example.png)

*The first test picture with at least 16 labelled objects, not picked by score. Masks scoring 0.5 or more are drawn.*

## Situation

Before a warehouse robot can pick an object, it has to see where that object ends and the next one begins. In a full
tote, objects overlap, bend, shine and hide each other.

Amazon published [ARMBench](https://arxiv.org/abs/2303.16382), a set of labelled pictures from its warehouses, together
with a trained Mask R-CNN. This is a traditional CNN design from 2017. It works on large pictures, about 800x956
pixels, and it gets worse as totes fill up: from 94.2 mAP50 with up to 5 objects to 68.0 with more than 25.

Speed matters too. The arm cannot choose its next pick before the model has answered, and it usually has to look
again after every pick. Newer transformer models promise good outlines from smaller pictures, which means less to compute.

## Task

1. Train a newer transformer that recognises objects faster than Amazon's CNN, from smaller pictures, without finding
   fewer of them.
2. Compare the two fairly: same test pictures, same scoring, and no test picture used in training.
3. Check that the model also works on totes it was not trained on.
4. Use it in a simulated picking cell that picks, verifies, recovers and places. **This step is not done yet.** So far
   the project covers perception only, and nothing here has been tested on a real robot.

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

**5. Measured how certain the gap is.** [scripts/compare_models.py](scripts/compare_models.py) resamples the test
pictures 1,000 times and scores both models each time.

## Result

**Yes, on these pictures.** RF-DETR Medium needs a quarter of the pixels, answers faster and scores higher than Amazon's
checkpoint on all three test splits.

Object masks on the test splits, mAP50 / mAP75 in percent:

| Model | mix-object-tote | zoomed-out-tote | same-object | Time per picture |
|---|---|---|---|---|
| Mask R-CNN, checkpoint published by Amazon | 76.5 / 58.4 | 32.1 / 23.3 | 10.1 / 9.1 | 268 ms |
| RF-DETR Nano, pretrained on COCO only | 15.1 / 9.3 | 6.4 / 3.3 | 16.6 / 12.8 | 41 ms |
| RF-DETR Nano, 4,000 pictures | 68.6 / 50.2 | 38.8 / 28.3 | 20.9 / 19.0 | 41 ms |
| RF-DETR Nano, all pictures | 72.8 / 54.5 | 36.4 / 27.5 | 14.8 / 13.0 | 41 ms |
| **RF-DETR Medium, all pictures** | **78.9 / 63.3** | **42.4 / 34.3** | **22.6 / 21.5** | 75 ms |

Fine-tuning took 5 epochs on the training split of mix-object-tote. Times are medians over 100 test pictures on an
Apple M5.

The gap between RF-DETR Medium and Amazon's checkpoint:

| Test split | mAP50 gap | 95% interval | mAP75 gap | mAP50:95 |
|---|---|---|---|---|
| mix-object-tote | +2.4 | +2.1 to +2.7 | +4.9 | 59.5 against 55.2 |
| zoomed-out-tote | +10.3 | +9.1 to +11.4 | +10.9 | 31.5 against 22.2 |
| same-object | +12.5 | +8.3 to +16.8 | +12.3 | 19.5 against 8.2 |

The interval comes from resampling the test pictures 1,000 times. It covers the choice of pictures, not the luck of
one training run.

![mAP50 by number of objects in the picture](docs/clutter.png)

### What the scores show

- **Fuller totes are harder for every model.** From 1-5 objects to more than 25, RF-DETR Medium drops from 95.8 to 69.4
  mAP50 and Amazon's model from 94.2 to 68.0. The lead is smallest in the fullest totes.
- **The smallest RF-DETR is not enough.** Nano stays 3.7 points behind Amazon's model on familiar pictures.
- **More pictures of one kind can hurt on another.** Going from 4,000 to all pictures raised Nano on mix-object-tote and
  lowered it on both transfer subsets.
- **Identical objects are still unsolved.** With 6 to 10 of them in a picture (76 pictures), RF-DETR Medium reaches 7.2
  mAP50. The pretrained Nano reaches 30.0.
- **Totes in the other warehouse.** RF-DETR Medium finds them with 93.2 mAP50. Amazon's checkpoint scores 0: its tote
  masks also cover the equipment around the tote.
- **The speed gap depends on the hardware:** 3.6 times faster on an Apple M5, 1.3 times on an NVIDIA A10.

### Limits

- **Faster recognition, not yet a faster arm.** Only the time per picture was measured. No arm has used the model yet.
- **One training run per model.** Another random seed would shift the scores.
- **A newer model against an older one.** RF-DETR starts from more recent pretraining, and how Amazon trained its
  checkpoint is not known here, including the picture size; 800x956 is what it works on when used. The comparison says
  which model does better, not whether that is due to the transformer.
- **Not the paper's scores.** Amazon's checkpoint is a torchvision Mask R-CNN; the paper describes another
  implementation, and its scoring may differ.
- **COCO has no "object" class.** For the pretrained model, anything it recognises counts as an object.

All scores, also by number of objects per picture, are in [results/segmentation.json](results/segmentation.json).

### Next

- [ ] RF-DETR Medium with larger input pictures (792x960 instead of 432x432), in training
- [ ] MuJoCo picking cell with an industrial arm: pick, verify, recover, place

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -e ".[perception,sim,dev]"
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
```

RF-DETR Medium trained for 2 h 32 min on a rented NVIDIA A10, using up to 18.7 GB of its memory, for about $4 with
[scripts/train_on_modal.py](scripts/train_on_modal.py). Nano trained on a 32 GB Mac (Apple M5) in 12 hours, while the
Mac was also doing other work.

## Related work

Scores on the mix-object-tote test split as reported by the authors, in percent:

| Model | Backbone | mAP50 | mAP75 |
|---|---|---|---|
| Mask R-CNN ([ARMBench](https://arxiv.org/abs/2303.16382), Amazon 2023) | ResNet-50 | 72 | 61 |
| Deformable DETR ([in RISE](https://arxiv.org/abs/2407.01302)) | Swin-L | 77.0 | 63.4 |
| Mask2Former ([in RISE](https://arxiv.org/abs/2407.01302)) | transformer | 81.2 | 74.0 |
| [RoboLLM](https://arxiv.org/abs/2310.10221), 2023 | BEiT-3 base | 82 | 67 |
| [RISE](https://arxiv.org/abs/2407.01302), 2024 | Swin-L | 86.4 | 77.5 |

These cannot be compared directly with the scores above, because the scoring may differ. Several of these models report
more than RF-DETR Medium reaches here.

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
