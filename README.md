# Warehouse Tote Picking

Outline every object in a cluttered warehouse tote, choose one, pick it, and notice when the pick failed.

Perception is trained on real pictures from Amazon warehouses ([ARMBench](https://arxiv.org/abs/2303.16382)). The
picking cell runs in simulation only; nothing here has been tested on a real robot.

## Status

- [x] ARMBench data checked and prepared
- [x] One scoring script for all models, next to Amazon's published CNN baseline
- [x] RF-DETR fine-tuned on 4,000 pictures
- [ ] RF-DETR fine-tuned on all training pictures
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
- **The splits are not alike.** 30% of the test pictures of mix-object-tote are 1224x1024, but fewer than 1% of the
  training pictures.

## Results

Object masks on the test splits, mAP50 / mAP75 in percent. RF-DETR was fine-tuned on mix-object-tote only.

| Model | mix-object-tote | zoomed-out-tote | same-object |
|---|---|---|---|
| RF-DETR Nano, pretrained on COCO only | 15.1 / 9.3 | 6.4 / 3.3 | 16.6 / 12.8 |
| Mask R-CNN, checkpoint published by Amazon | 76.5 / 58.4 | 32.1 / 23.3 | 10.1 / 9.1 |
| RF-DETR Nano, fine-tuned on 4,000 pictures for 5 epochs | 68.6 / 50.2 | 38.8 / 28.3 | 20.9 / 19.0 |

How to read this:

- **Amazon's model is still ahead on familiar pictures.** The gap grows with clutter: 94.2 against 93.1 mAP50 with up to
  5 objects, 68.0 against 55.8 with more than 25.
- **RF-DETR is ahead on both transfer subsets** and needs 43 ms per picture on an Apple M5, against 218 ms.
- **First run, one seed.** It uses 13% of the training pictures and the smallest model.
- **Not the paper's scores.** Amazon's checkpoint is a torchvision Mask R-CNN; the paper describes another
  implementation, and its scoring may differ. All rows above went through the same script here.
- **COCO has no "object" class.** For the pretrained model, anything it recognises counts as an object.
- **Identical objects are still unsolved.** With 6 to 10 of them in a picture (76 pictures), fine-tuning lowered mAP50
  from 30.0 to 4.8.
- **Totes in the other warehouse.** The fine-tuned model reaches 97.9 mAP50 on them. Amazon's checkpoint scores 0: its
  tote masks also cover the equipment around the tote.

Scores by number of objects per picture are in [results/segmentation.json](results/segmentation.json).

The run took 2 h 13 min on a 32 GB Mac (Apple M5) that was also busy with other work. On the same Mac with nothing else
running, training holds 5.5 pictures per second: about 1.6 hours per epoch on all 30,991 pictures, estimated from two
timing runs of 392 updates each.

```bash
.venv/bin/python scripts/train_segmentation.py nano-4k --pictures 4000 --epochs 5 --batch 4 --accumulate 2
.venv/bin/python scripts/evaluate_segmentation.py rfdetr rfdetr-nano-4k mix-object-tote \
    --checkpoint runs/nano-4k/checkpoint_best_total.pth
.venv/bin/python scripts/fetch_data.py baseline   # Amazon's checkpoint
.venv/bin/python scripts/evaluate_segmentation.py maskrcnn maskrcnn-amazon mix-object-tote
```

## Related work

Scores on the mix-object-tote test split as reported by the authors, in percent:

| Model | Backbone | mAP50 | mAP75 |
|---|---|---|---|
| Mask R-CNN ([ARMBench](https://arxiv.org/abs/2303.16382), Amazon 2023) | ResNet-50 | 72 | 61 |
| Deformable DETR ([in RISE](https://arxiv.org/abs/2407.01302)) | Swin-L | 77.0 | 63.4 |
| Mask2Former ([in RISE](https://arxiv.org/abs/2407.01302)) | transformer | 81.2 | 74.0 |
| [RoboLLM](https://arxiv.org/abs/2310.10221), 2023 | BEiT-3 base | 82 | 67 |
| [RISE](https://arxiv.org/abs/2407.01302), 2024 | Swin-L | 86.4 | 77.5 |

On the transfer subsets, the published mAP50 is 25 and 11 for Mask R-CNN, and 57 and 15 for RoboLLM
(zoomed-out-tote, same-object).

## Credits

- Pictures and labels: [ARMBench](http://armbench.com), Amazon.com, Inc.,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from
  [Hugging Face](https://huggingface.co/datasets/amazon/armbench-segmentation). They are resized here and not
  redistributed. Mitash et al., "ARMBench: An object-centric benchmark dataset for robotic manipulation", 2023.
- [RF-DETR](https://github.com/roboflow/rf-detr), Apache 2.0. Robinson et al., "RF-DETR: Neural Architecture Search for
  Real-Time Detection Transformers", ICLR 2026.
