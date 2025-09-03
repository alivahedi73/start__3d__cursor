"""Image loader for depth2surface.

Provides utilities to read an image from disk and return both the original
RGB image and a resized tensor suitable for depth estimation models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image as an RGB NumPy array (H, W, 3), dtype uint8."""

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as img:
        img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize an RGB image to (width, height)."""

    w, h = size
    pil = Image.fromarray(image, mode="RGB")
    pil = pil.resize((int(w), int(h)), resample=Image.BICUBIC)
    return np.asarray(pil, dtype=np.uint8)


