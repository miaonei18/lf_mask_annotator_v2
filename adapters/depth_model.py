from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from core.profiles import MODEL_ID_8G, HardwareProfile, PrecisionMode
from core.types import Float32Array, UInt8Image

DEFAULT_DEPTH_MODEL_ID = MODEL_ID_8G


class DepthAnythingV2Adapter:
    def __init__(
        self,
        model_id: str = DEFAULT_DEPTH_MODEL_ID,
        device: torch.device | None = None,
        precision: PrecisionMode = "fp32",
    ) -> None:
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.precision: PrecisionMode = (
            precision if self.device.type == "cuda" and precision == "fp16" else "fp32"
        )
        self._processor: Any = None
        self._model: Any = None

    @classmethod
    def from_profile(cls, profile: HardwareProfile) -> DepthAnythingV2Adapter:
        return cls(
            model_id=profile.model_id,
            device=torch.device(profile.device_type),
            precision=profile.precision,
        )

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

        model_dtype = (
            torch.float16
            if self.device.type == "cuda" and self.precision == "fp16"
            else torch.float32
        )
        self._model = self._model.to(device=self.device, dtype=model_dtype)
        self._model.eval()

    def release(self) -> None:
        if self._model is not None:
            self._model = None
        self._processor = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def predict_closeness(self, image_rgb: UInt8Image) -> Float32Array:
        self._ensure_loaded()
        height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        pil_img = Image.fromarray(image_rgb, mode="RGB")
        inputs = self._processor(images=pil_img, return_tensors="pt")
        use_fp16 = self.device.type == "cuda" and self.precision == "fp16"
        input_dtype = torch.float16 if use_fp16 else torch.float32
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=input_dtype)

        if self.device.type == "cuda":
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_fp16,
            ):
                outputs = self._model(pixel_values=pixel_values)
        else:
            outputs = self._model(pixel_values=pixel_values)

        pred_depth: torch.Tensor = outputs.predicted_depth.float()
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
