from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from core.types import Float32Array, UInt8Image

DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthAnythingV2Adapter:
    def __init__(
        self,
        model_id: str = DEFAULT_DEPTH_MODEL_ID,
        device: torch.device | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._processor is not None and self._model is not None:
            return
        try:
            self._processor = AutoImageProcessor.from_pretrained(
                self.model_id,
                local_files_only=True,
            )
            self._model = AutoModelForDepthEstimation.from_pretrained(
                self.model_id,
                local_files_only=True,
            )
        except OSError:
            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)

        self._model = self._model.to(self.device)
        self._model.eval()

    @torch.no_grad()
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array:
        self._ensure_loaded()
        height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        pil_img = Image.fromarray(image_rgb, mode="RGB")
        inputs = self._processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        outputs = self._model(pixel_values=pixel_values)
        pred_depth: torch.Tensor = outputs.predicted_depth
        resized = F.interpolate(
            pred_depth.unsqueeze(1),
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )[0, 0]

        arr = resized.detach().cpu().numpy().astype(np.float32, copy=False)
        low = float(np.percentile(arr, 1.0))
        high = float(np.percentile(arr, 99.0))
        span = high - low
        if span <= 1e-6:
            return np.zeros((height, width), dtype=np.float32)
        normalized: Float32Array = np.asarray(
            np.clip((arr - low) / span, 0.0, 1.0),
            dtype=np.float32,
        )
        return normalized
