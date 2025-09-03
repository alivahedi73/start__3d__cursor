"""Visualization utilities for depth2surface.

Shows the original RGB image and a 3D surface reconstructed from the depth map
side-by-side using Matplotlib.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def plot_image_and_surface(rgb: np.ndarray, depth: np.ndarray, *, cmap: str = "viridis", elev: float = 45.0, azim: float = -60.0, figsize: Tuple[int, int] = (12, 5)) -> None:
    """Display original image and 3D depth surface side-by-side."""

    h, w = depth.shape
    y = np.arange(h, dtype=np.float32)
    x = np.arange(w, dtype=np.float32)
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=figsize)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(rgb)
    ax1.set_title("Input Image")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.view_init(elev=elev, azim=azim)
    surf = ax2.plot_surface(X, Y, depth.astype(np.float32), cmap=cmap, linewidth=0, antialiased=True)
    fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=10, pad=0.1)
    ax2.set_title("Estimated 3D Surface (Depth)")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Depth")

    plt.tight_layout()
    plt.show()


