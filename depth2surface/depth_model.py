"""Depth estimation using MiDaS (PyTorch Hub).

This module wraps MiDaS models to estimate relative depth from a single RGB image.
It downloads a pre-trained model on first run via torch.hub.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


class MidasDepthEstimator:
    """MiDaS depth estimator wrapper.

    Uses torch.hub to load a pre-trained model and its transforms.
    """

    def __init__(self, model_type: str = "DPT_Hybrid") -> None:
        # Available types often include: "DPT_Large", "DPT_Hybrid", "MiDaS_small"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("intel-isl/MiDaS", model_type).to(self.device).eval()
        self.transform = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type in {"DPT_Large", "DPT_Hybrid"}:
            self.preprocess = self.transform.dpt_transform
        else:
            self.preprocess = self.transform.small_transform

    @torch.inference_mode()
    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        """Estimate a depth map from an RGB image (H, W, 3) uint8.

        Returns a 2D float32 NumPy array of relative depth (higher is farther or nearer
        depending on model). Values are not metric; use for relative geometry.
        """

        # Convert to tensor and preprocess
        input_batch = self.preprocess(image_rgb).to(self.device)

        prediction = self.model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = prediction.detach().cpu().numpy().astype(np.float32)
        return depth


