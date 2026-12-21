"""Window detector wrapper (YOLO11s, Ultralytics 8.4.66), used only after training.

Inference settings are frozen in ANALYSIS_RULE.md section 7.3: imgsz equal to
the window size (no resizing), conf 0.001, NMS IoU 0.7 inside the window,
max_det 300, FP32, batch 16, MPS. Windows are grey uint8 crops of the VV
scene; the three input channels are identical copies (as in training).

Nothing here downloads anything: the weights path must be a local file,
YOLO_OFFLINE=true is set before ultralytics is imported, and Ultralytics settings
point at the project-local config dir ``.ultralytics`` (``YOLO_CONFIG_DIR``). Run
GPU work under ``mpslock.mps_lock``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

from . import rule


PROJECT = Path(__file__).resolve().parents[2]


def offline_env() -> None:
    """Before the first ultralytics import: YOLO_OFFLINE must be "true" (8.4.66 ignores "1" and
    otherwise resolves two public DNS names at import time); settings stay in the project folder."""
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".ultralytics"))


class UltralyticsWindowDetector:
    def __init__(self, weights: str | Path, device: str = "mps", conf: float = rule.DET_CONF,
                 iou: float = rule.DET_NMS_IOU, max_det: int = rule.DET_MAX_DET, batch: int = rule.DET_BATCH):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"weights not found locally: {weights}")
        offline_env()
        from ultralytics import YOLO  # lazy: importing ultralytics is slow

        self.model = YOLO(str(weights))
        self.device, self.conf, self.iou, self.max_det, self.batch = device, conf, iou, max_det, batch

    def __call__(self, windows: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        out: list = []
        for b0 in range(0, len(windows), self.batch):
            part = [np.repeat(np.asarray(w)[..., None], 3, axis=2) for w in windows[b0 : b0 + self.batch]]
            if not part:
                continue
            size = part[0].shape[0]
            res = self.model.predict(part, imgsz=size, conf=self.conf, iou=self.iou, max_det=self.max_det,
                                     device=self.device, half=False, batch=len(part), verbose=False)
            for r in res:
                out.append((r.boxes.xyxy.cpu().numpy().astype(np.float64), r.boxes.conf.cpu().numpy().astype(np.float64)))
        return out
