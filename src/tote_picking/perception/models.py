"""The segmentation models behind one interface: picture in, scored object masks out."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RFDETR_SIZES = {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall", "medium": "RFDETRSegMedium"}


@dataclass
class Prediction:
    masks: np.ndarray  # (n, height, width) bool
    scores: np.ndarray  # (n,)
    labels: np.ndarray  # (n,) index into the class names of the training set


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class RFDETRSegmenter:
    """RF-DETR, either as pretrained on COCO (`checkpoint=None`) or fine-tuned."""

    def __init__(self, size: str, checkpoint: Path | None = None, resolution: tuple[int, int] | None = None):
        import rfdetr

        cls = getattr(rfdetr, RFDETR_SIZES[size])
        options = {} if checkpoint is None else {"pretrain_weights": str(checkpoint)}
        if resolution is not None:
            options["resolution"] = resolution
        self.model = cls(device=pick_device(), **options)
        self.pretrained = checkpoint is None

    def __call__(self, image: Image.Image, threshold: float = 0.0) -> Prediction:
        # Fine-tuning shrinks pictures with smoothing, the default of predict() does not.
        out = self.model.predict(
            image, threshold=threshold, include_source_image=False, antialias=not self.pretrained
        )
        return Prediction(out.mask, out.confidence, out.class_id)


class MaskRCNNSegmenter:
    """The checkpoint Amazon published with ARMBench: torchvision's Mask R-CNN with a ResNet-50."""

    def __init__(self, checkpoint: Path):
        from torchvision.models.detection import maskrcnn_resnet50_fpn

        # weights_only refuses anything but tensors, so a tampered file cannot run code.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        classes = state["roi_heads.box_predictor.cls_score.weight"].shape[0]
        self.device = pick_device()
        self.model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=classes)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, image: Image.Image, threshold: float = 0.0) -> Prediction:
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([pixels])[0]
        keep = out["scores"] > threshold
        return Prediction(
            (out["masks"][keep, 0] > 0.5).cpu().numpy(),
            out["scores"][keep].cpu().numpy(),
            out["labels"][keep].cpu().numpy() - 1,
        )
