## Depth → Surface (Single-Image Depth Estimation)

Estimate a depth map from a single RGB image using a pre-trained MiDaS model (PyTorch), then visualize a 3D surface next to the original image. Optionally export a dense OBJ mesh.

### Project Structure

```text
depth2surface/
  depth2surface/
    __init__.py
    loader.py        # image I/O
    depth_model.py   # MiDaS depth inference
    conversion.py    # depth→points/mesh
    visualize.py     # side-by-side image + 3D surface plot
  data/
    1.jpg            # sample (put your image here)
  main.py            # CLI entry
  requirements.txt
  README.md
```

### Setup (Windows, CPU)

```bash
cd depth2surface
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PyTorch install fails, see the official CPU/CUDA wheels here: `https://pytorch.org/get-started/locally/`.

### Usage

Run on an image and show visualization window:

```bash
python main.py data\1.jpg
```

Export an OBJ mesh as well:

```bash
python main.py data\1.jpg --export-obj output.obj
```

The first run downloads the MiDaS weights via `torch.hub`.

### Notes

- MiDaS gives relative depth, not metric. We normalize depth for plotting.
- OBJ export creates a dense grid: consider resizing images to reduce size.
- For better performance on capable GPUs, install CUDA-enabled PyTorch.

### License

MIT

### Options to save the plot as HTML

- Option A (static): save image(s) and embed in a simple HTML file

```python
# in your script after creating the Matplotlib figure:
import matplotlib.pyplot as plt
fig = plt.gcf()
fig.savefig("figure.png", dpi=150)

html = """<!DOCTYPE html>
<html><body>
  <h3>Depth2Surface</h3>
  <img src="figure.png" style="max-width:100%;height:auto;" />
</body></html>"""
with open("plot.html", "w", encoding="utf-8") as f:
    f.write(html)
```

- Option B (interactive, minimal changes with mpld3)
  - Install: `pip install mpld3`
  - Save from your existing Matplotlib figure:

```python
import mpld3
import matplotlib.pyplot as plt

fig = plt.gcf()  # your current figure
html = mpld3.fig_to_html(fig)
with open("plot.html", "w", encoding="utf-8") as f:
    f.write(html)
```

- Option C (interactive, high-quality 3D with Plotly)
  - Install: `pip install plotly`
  - Example replacing the 3D surface part:

```python
import plotly.graph_objects as go
import numpy as np

# X, Y from np.meshgrid and depth as Z
fig = go.Figure(data=[go.Surface(x=X, y=Y, z=depth)])
fig.update_layout(scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Depth"))
fig.write_html("plot.html", include_plotlyjs="cdn", auto_open=False)
```

Tip: For your current `plot_image_and_surface(...)`, you can get the current Matplotlib figure with `fig = plt.gcf()` and use Option B immediately.

### Add HTML export (uses mpld3 with your existing Matplotlib plot)

- Add dependency:

```text
# depth2surface/requirements.txt
mpld3>=0.5.10
```

- Edit `depth2surface/depth2surface/visualize.py`:
  1. Return the figure from `plot_image_and_surface`
  2. Add a helper to write HTML

```python
# 1) change signature to return fig (at the end)
def plot_image_and_surface(rgb: np.ndarray, depth: np.ndarray, *, cmap: str = "viridis", elev: float = 45.0, azim: float = -60.0, figsize: Tuple[int, int] = (12, 5)) -> None:
    ...
    plt.tight_layout()
    plt.show()
```

Replace with:

```python
from __future__ import annotations

from typing import Tuple

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import mpld3

def plot_image_and_surface(rgb: np.ndarray, depth: np.ndarray, *, cmap: str = "viridis", elev: float = 45.0, azim: float = -60.0, figsize: Tuple[int, int] = (12, 5)):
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
    return fig

def save_image_and_surface_html(rgb: np.ndarray, depth: np.ndarray, out_path: str):
    fig = plot_image_and_surface(rgb, depth)
    html = mpld3.fig_to_html(fig)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
```

- Edit `depth2surface/main.py`: add a flag and call the saver

```python
# add argument
parser.add_argument("--save-html", type=str, default=None, help="Write visualization to HTML")

# after computing depth_vis
if args.save_html:
    from depth2surface.visualize import save_image_and_surface_html, plot_image_and_surface
    save_image_and_surface_html(rgb, depth_vis, args.save_html)
    print(f"HTML written to: {Path(args.save_html).resolve()}")

# keep interactive window if you want it too:
plot_image_and_surface(rgb, depth_vis)
plt.show()  # only if you import matplotlib.pyplot as plt at top
```

### Run

```bash
cd depth2surface
.venv\Scripts\activate
pip install -r requirements.txt
python main.py data\1.jpg --save-html plot.html
```

This will write `plot.html` with an interactive (zoom/pan) view of the Matplotlib figure.

### Run and save the visualization as HTML

1. Install deps (add mpld3)

```bash
cd C:\Users\Taskin\Desktop\start-cursor\depth2surface
.venv\Scripts\activate
pip install mpld3
```

Optionally add `mpld3>=0.5.10` to `depth2surface/requirements.txt`.

2. Edit `depth2surface/visualize.py` to return the figure and add an HTML saver

```python
from __future__ import annotations
from typing import Tuple
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import mpld3

def plot_image_and_surface(rgb: np.ndarray, depth: np.ndarray, *, cmap: str = "viridis", elev: float = 45.0, azim: float = -60.0, figsize: Tuple[int, int] = (12, 5)):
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
    return fig

def save_image_and_surface_html(rgb: np.ndarray, depth: np.ndarray, out_path: str):
    fig = plot_image_and_surface(rgb, depth)
    html = mpld3.fig_to_html(fig)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
```

3. Edit `depth2surface/main.py` to add a flag and save HTML

```python
# add to argparse
parser.add_argument("--save-html", type=str, default=None, help="Write visualization to HTML")

# after computing depth_vis
from depth2surface.visualize import plot_image_and_surface, save_image_and_surface_html

if args.save_html:
    save_image_and_surface_html(rgb, depth_vis, args.save_html)
    print(f"HTML written to: {Path(args.save_html).resolve()}")

# optionally still show an interactive window
plot_image_and_surface(rgb, depth_vis)
```

4. Run and save

```bash
python main.py data\1.jpg --save-html plot.html
```

This will create `plot.html` with an interactive (zoom/pan) view of your Matplotlib figure. You can open it in any browser.

### Why the OBJ is 1 GB

Your exporter writes one vertex per pixel and two triangles per cell. With a full‑resolution image, that’s millions of vertices/faces → huge OBJ.

Below are practical ways to get a small HTML visualization without generating a massive OBJ.

### Option A — Skip OBJ: write interactive HTML directly from the depth map

No mesh file needed; render with Plotly.

Add this utility (e.g., `depth2surface/visualize.py` or a new file):

```python
import numpy as np
import plotly.graph_objects as go

def save_depth_html(depth: np.ndarray, out_html: str, stride: int = 4):
    # Downsample to reduce size
    Z = depth.astype(np.float32)[::stride, ::stride]
    h, w = Z.shape
    y = np.arange(h, dtype=np.float32)
    x = np.arange(w, dtype=np.float32)
    X, Y = np.meshgrid(x, y)

    fig = go.Figure(data=[go.Surface(x=X, y=Y, z=Z, colorscale="Viridis")])
    fig.update_layout(
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Depth"),
        width=900, height=600
    )
    fig.write_html(out_html, include_plotlyjs="cdn")
```

Use it after computing `depth_vis`:

```python
# in main.py after depth_vis computed
from depth2surface.visualize import save_depth_html
save_depth_html(depth_vis, "surface.html", stride=4)  # increase stride for smaller file
```

Install:

```bash
pip install plotly
```

Result: a small `surface.html` you can open in the browser.

### Option B — Export a much smaller OBJ (stride) then convert to HTML

1. Make exporter sparse by adding stride to your OBJ writer.

Edit `depth2surface/conversion.py`:

```python
<code_block_to_apply_changes_from>
```

2. In `main.py`, pass a stride:

```python
# argparse
parser.add_argument("--mesh-stride", type=int, default=4, help="Stride for OBJ export (larger = smaller mesh)")

# when exporting
if args.export_obj is not None:
    depth_to_mesh_obj(depth_vis, args.export_obj, stride=args.mesh_stride)
```

3. Convert the smaller OBJ to HTML (your `test_main.py` approach):

- Ensure:

```bash
pip install trimesh plotly
```

- Use your script (it’s fine). If still too big, increase `--mesh-stride` or simplify more:

```python
mesh = mesh.simplify_quadratic_decimation(20000)  # try lower than 50k faces
```

### Option C — Downsample before everything

If memory/file size is critical, downsample the input image up front (e.g., `--resize 256 256`) so the depth map and any derived mesh are small from the start.

### What to try now (fastest path)

- Prefer Option A:
  - `pip install plotly`
  - Call `save_depth_html(depth_vis, "surface.html", stride=4)`
- If you must have OBJ → HTML, use Option B with `--mesh-stride 8` or `16`, then your trimesh script.
