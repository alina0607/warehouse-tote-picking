"""The segmentation models behind one interface: picture in, scored object masks out."""

from contextlib import AbstractContextManager, nullcontext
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


def precision(half: bool) -> AbstractContextManager:
    """Half precision computes with 16 instead of 32 bits wherever that is safe."""
    return torch.autocast(pick_device(), dtype=torch.float16) if half else nullcontext()


class RFDETRSegmenter:
    """RF-DETR, either as pretrained on COCO (`checkpoint=None`) or fine-tuned."""

    def __init__(
        self,
        size: str,
        checkpoint: Path | None = None,
        resolution: tuple[int, int] | None = None,
        half: bool = False,
    ):
        import rfdetr

        cls = getattr(rfdetr, RFDETR_SIZES[size])
        options = {} if checkpoint is None else {"pretrain_weights": str(checkpoint)}
        if resolution is not None:
            options["resolution"] = resolution
        self.model = cls(device=pick_device(), **options)
        self.pretrained, self.half = checkpoint is None, half

    def __call__(self, image: Image.Image, threshold: float = 0.0) -> Prediction:
        # Fine-tuning shrinks pictures with smoothing, the default of predict() does not.
        with precision(self.half):
            out = self.model.predict(
                image, threshold=threshold, include_source_image=False, antialias=not self.pretrained
            )
        return Prediction(out.mask, out.confidence, out.class_id)


class FullPrecision(torch.nn.Module):
    """Cuts regions out of the features in 32 bits, because Apple's GPUs cannot do this step in 16."""

    def __init__(self, pool: torch.nn.Module):
        super().__init__()
        self.pool = pool

    def forward(
        self, features: dict[str, torch.Tensor], boxes: list[torch.Tensor], sizes: list[tuple[int, int]]
    ) -> torch.Tensor:
        return self.pool({k: v.float() for k, v in features.items()}, [box.float() for box in boxes], sizes)


class MaskRCNNSegmenter:
    """The checkpoint Amazon published with ARMBench: torchvision's Mask R-CNN with a ResNet-50."""

    def __init__(self, checkpoint: Path, half: bool = False):
        from torchvision.models.detection import maskrcnn_resnet50_fpn

        # weights_only refuses anything but tensors, so a tampered file cannot run code.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        classes = state["roi_heads.box_predictor.cls_score.weight"].shape[0]
        self.device, self.half = pick_device(), half
        self.model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=classes)
        self.model.load_state_dict(state)
        heads = self.model.roi_heads
        self.least = heads.score_thresh
        heads.box_roi_pool = FullPrecision(heads.box_roi_pool)
        heads.mask_roi_pool = FullPrecision(heads.mask_roi_pool)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, image: Image.Image, threshold: float = 0.0) -> Prediction:
        # Unsure objects are dropped before their masks are computed, which changes nothing for the others.
        self.model.roi_heads.score_thresh = max(threshold, self.least)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div(255).to(self.device)
        with precision(self.half):
            out = self.model([pixels])[0]
        keep = out["scores"] > threshold
        return Prediction(
            (out["masks"][keep, 0] > 0.5).cpu().numpy(),
            out["scores"][keep].cpu().numpy(),
            out["labels"][keep].cpu().numpy() - 1,
        )
