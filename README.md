# Warehouse Tote Picking

Outline every object in a cluttered warehouse tote, choose one, pick it, and notice when the pick failed.

Perception is trained on real pictures from Amazon warehouses ([ARMBench](https://arxiv.org/abs/2303.16382)). The
picking cell runs in simulation only; nothing here has been tested on a real robot.

## Status

- [x] ARMBench data checked and prepared
- [x] One scoring script for all models, next to Amazon's published CNN baseline
- [x] RF-DETR Nano and Medium fine-tuned on all training pictures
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

## Data

ARMBench segmentation has three subsets. Only the training split of the first one is used for training. The other two
show what happens when the camera, the warehouse or the kind of clutter changes.

| Subset | Train | Validation | Test | What is different |
|---|---|---|---|---|
| mix-object-tote | 30,991 | 6,651 | 6,605 | close-up, mixed objects |
| zoomed-out-tote | 4,083 | 874 | 880 | another warehouse, camera further away |
| same-object | 2,320 | 496 | 507 | identical objects packed together, often no tote |

Things to know before using the labels:

- **Category numbers differ.** Category 1 is the tote in two subsets and the object in the third.
- **Two pictures share one id** in the training split and again in the validation split. Their labels cannot be told
  apart, so all four pictures are left out.
- **The splits are not alike.** In the original files, 30% of the test pictures of mix-object-tote are 1224x1024, but
  fewer than 1% of the training pictures.

## Results

RF-DETR Medium, fine-tuned here, scores higher than the Mask R-CNN checkpoint Amazon published with the data, on all
three test splits. Both went through the same scoring script. RF-DETR never saw the two transfer subsets in training.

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

![Labels and predictions on one full tote](docs/example.png)

*The first test picture with at least 16 labelled objects, not picked by score. Masks scoring 0.5 or more are drawn.*

How to read this:

- **Fuller totes are harder for every model.** From 1-5 objects to more than 25, RF-DETR Medium drops from 95.8 to 69.4
  mAP50 and Amazon's model from 94.2 to 68.0. The lead is smallest in the fullest totes.
- **The smallest RF-DETR is not enough.** Nano stays 3.7 points behind Amazon's model on familiar pictures.
- **More pictures of one kind can hurt on another.** Going from 4,000 to all pictures raised Nano on mix-object-tote and
  lowered it on both transfer subsets.
- **Identical objects are still unsolved.** With 6 to 10 of them in a picture (76 pictures), RF-DETR Medium reaches 7.2
  mAP50. The pretrained Nano reaches 30.0.
- **Totes in the other warehouse.** RF-DETR Medium finds them with 93.2 mAP50. Amazon's checkpoint scores 0: its tote
  masks also cover the equipment around the tote.
- **The speed gap depends on the hardware.** On an NVIDIA A10 it is 35 ms for RF-DETR Medium against 46 ms.

Limits:

- **One training run per model.** Another random seed would shift the scores.
- **A newer model against an older one.** RF-DETR starts from more recent pretraining, and how Amazon trained its
  checkpoint is not known here. The comparison says which model finds objects better, not why.
- **Not the paper's scores.** Amazon's checkpoint is a torchvision Mask R-CNN; the paper describes another
  implementation, and its scoring may differ.
- **COCO has no "object" class.** For the pretrained model, anything it recognises counts as an object.

All scores, also by number of objects per picture, are in [results/segmentation.json](results/segmentation.json).

### Reproduce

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
  redistributed, except the picture in `docs/example.png`, which has outlines drawn on it. Mitash et al., "ARMBench: An object-centric benchmark dataset for robotic manipulation", 2023.
- [RF-DETR](https://github.com/roboflow/rf-detr), Apache 2.0. Robinson et al., "RF-DETR: Neural Architecture Search for
  Real-Time Detection Transformers", ICLR 2026.
