from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from depth2surface.loader import load_image
from depth2surface.depth_model import MidasDepthEstimator
from depth2surface.conversion import depth_to_mesh_obj
from depth2surface.visualize import plot_image_and_surface


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Depth estimation to 3D surface from a single image")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--export-obj", type=str, default=None, help="Optional path to write OBJ mesh")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rgb = load_image(args.image)

    estimator = MidasDepthEstimator(model_type="DPT_Hybrid")
    depth = estimator.predict(rgb)

    # Normalize depth for visualization and mesh stability
    dmin, dmax = float(np.min(depth)), float(np.max(depth))
    if dmax - dmin > 1e-8:
        depth_vis = (depth - dmin) / (dmax - dmin)
    else:
        depth_vis = np.zeros_like(depth, dtype=np.float32)

    if args.export_obj is not None:
        depth_to_mesh_obj(depth_vis, args.export_obj)
        print(f"OBJ mesh written to: {Path(args.export_obj).resolve()}")

    plot_image_and_surface(rgb, depth_vis)


if __name__ == "__main__":
    main()


