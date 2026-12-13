from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

from core.profiles import SAM2_MODEL_ID_8G, HardwareProfile, PrecisionMode
from core.types import Float32Array, UInt8Image

DEFAULT_SAM2_MODEL_ID = SAM2_MODEL_ID_8G
LOCAL_HF_HUB_CACHE = Path(r"D:\Works\Environment\cache\huggingface\hub")


class Sam2SegmenterAdapter:
    def __init__(
        self,
        model_id: str = DEFAULT_SAM2_MODEL_ID,
        device: torch.device | None = None,
        precision: PrecisionMode = "fp32",
        local_cache_dir: Path = LOCAL_HF_HUB_CACHE,
    ) -> None:
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.precision: PrecisionMode = (
            precision if self.device.type == "cuda" and precision == "fp16" else "fp32"
        )
        self.local_cache_dir = local_cache_dir
        self._processor: Any = None
        self._model: Any = None

    @classmethod
    def from_profile(cls, profile: HardwareProfile) -> Sam2SegmenterAdapter:
        return cls(
            model_id=profile.sam2_model_id,
            device=torch.device(profile.device_type),
            precision=profile.precision,
        )

    def _load_pair(
        self,
        *,
        local_files_only: bool,
        cache_dir: str | None = None,
    ) -> tuple[Any, Any]:
        if cache_dir is not None:
            processor = Sam2Processor.from_pretrained(
                self.model_id,
                local_files_only=local_files_only,
                cache_dir=cache_dir,
            )
            model = Sam2Model.from_pretrained(
                self.model_id,
                local_files_only=local_files_only,
                cache_dir=cache_dir,
            )
        else:
            processor = Sam2Processor.from_pretrained(
                self.model_id,
                local_files_only=local_files_only,
            )
            model = Sam2Model.from_pretrained(
                self.model_id,
                local_files_only=local_files_only,
            )
        return processor, model

    def _ensure_loaded(self) -> None:
        if self._processor is not None and self._model is not None:
            return

        loaded: tuple[Any, Any] | None = None
        attempts: list[tuple[bool, str | None]] = [(True, None)]
        if self.local_cache_dir.is_dir():
            attempts.append((True, str(self.local_cache_dir)))
        attempts.append((False, None))

        for local_only, cache_dir in attempts:
            try:
                loaded = self._load_pair(local_files_only=local_only, cache_dir=cache_dir)
                break
            except (OSError, ValueError):
                continue

        if loaded is None:
            raise NotImplementedError("等待接入：SAM2 开源权重")

        self._processor, model = loaded
        model_dtype = (
            torch.float16
            if self.device.type == "cuda" and self.precision == "fp16"
            else torch.float32
        )
        self._model = model.to(device=self.device, dtype=model_dtype)
        self._model.eval()

    def release(self) -> None:
        if self._model is not None:
            self._model = None
        self._processor = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def predict_mask_candidates(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> list[tuple[Float32Array, float]]:
        if len(point_coords) != len(point_labels):
            raise ValueError(
                f"SAM2 提示点坐标数量（{len(point_coords)}）"
                f"与标签数量（{len(point_labels)}）不一致。"
            )
        height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        if not point_coords and box_xyxy is None:
            return [(np.zeros((height, width), dtype=np.float32), 0.0)]

        self._ensure_loaded()
        pil_img = Image.fromarray(image_rgb, mode="RGB")

        proc_kwargs: dict[str, Any] = {"images": pil_img, "return_tensors": "pt"}
        if point_coords:
            proc_kwargs["input_points"] = [
                [[[float(x), float(y)] for x, y in point_coords]]
            ]
            proc_kwargs["input_labels"] = [[[int(lbl) for lbl in point_labels]]]
        if box_xyxy is not None:
            x0, y0, x1, y1 = box_xyxy
            proc_kwargs["input_boxes"] = [[[float(x0), float(y0), float(x1), float(y1)]]]

        inputs = self._processor(**proc_kwargs)
        use_fp16 = self.device.type == "cuda" and self.precision == "fp16"
        moved_inputs: dict[str, Any] = {}
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor):
                if key == "pixel_values":
                    moved_inputs[key] = val.to(
                        device=self.device,
                        dtype=torch.float16 if use_fp16 else torch.float32,
                    )
                else:
                    moved_inputs[key] = val.to(device=self.device)
            else:
                moved_inputs[key] = val

        if self.device.type == "cuda":
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_fp16,
            ):
                outputs = self._model(**moved_inputs, multimask_output=True)
        else:
            outputs = self._model(**moved_inputs, multimask_output=True)

        post_masks = self._processor.post_process_masks(
            outputs.pred_masks.float().cpu(),
            inputs["original_sizes"],
            binarize=False,
        )
        logits_stack: torch.Tensor = post_masks[0][0]
        iou_scores = outputs.iou_scores.float().detach().cpu().reshape(-1)
        probs_stack = torch.sigmoid(logits_stack).numpy().astype(np.float32, copy=False)

        candidates: list[tuple[Float32Array, float]] = []
        for idx in range(int(probs_stack.shape[0])):
            prob = probs_stack[idx]
            if prob.shape != (height, width):
                raise ValueError(
                    f"SAM2 输出掩码尺寸 {prob.shape} 与输入原图 {(height, width)} 不一致。"
                )
            iou_val = float(iou_scores[idx].item()) if idx < int(iou_scores.numel()) else 0.0
            candidates.append(
                (np.ascontiguousarray(np.clip(prob, 0.0, 1.0), dtype=np.float32), iou_val)
            )
        return candidates

    @torch.no_grad()
    def predict_mask_probability(
        self,
        image_rgb: UInt8Image,
        point_coords: Sequence[tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: tuple[float, float, float, float] | None = None,
    ) -> Float32Array:
        candidates = self.predict_mask_candidates(
            image_rgb=image_rgb,
            point_coords=point_coords,
            point_labels=point_labels,
            box_xyxy=box_xyxy,
        )
        if len(candidates) == 1:
            return candidates[0][0]

        height, width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        pos_pts = [
            (int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1)))
            for (x, y), lbl in zip(point_coords, point_labels, strict=True)
            if int(lbl) == 1
        ]
        neg_pts = [
            (int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1)))
            for (x, y), lbl in zip(point_coords, point_labels, strict=True)
            if int(lbl) == 0
        ]
        best_prob = candidates[0][0]
        best_score = -1e9
        for cand, iou_val in candidates:
            pos_mean = float(np.mean([cand[py, px] for px, py in pos_pts])) if pos_pts else 0.5
            neg_mean = float(np.mean([cand[ny, nx] for nx, ny in neg_pts])) if neg_pts else 0.0
            prompt_margin = pos_mean - neg_mean
            aligned_bonus = 2.0 if prompt_margin > 0.15 else 0.0
            score = aligned_bonus + iou_val + 0.5 * prompt_margin
            if score > best_score:
                best_score = score
                best_prob = cand
        return best_prob
