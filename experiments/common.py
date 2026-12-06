"""Shared helpers for the experiment scripts (paths, image loading, plot style)."""
import sys
from pathlib import Path

import imageio.v3 as iio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
})
COLOURS = {"jacobi": "#E4572E", "gs": "#2E86AB", "sor": "#3BB273", "direct": "#7768AE",
           "neutral": "#555555"}


def load(name: str) -> np.ndarray:
    """Load an image from images/ as floats in [0, 1]."""
    return iio.imread(ROOT / "images" / name).astype(float) / 255.0


def show(ax, img, title=None):
    ax.imshow(np.clip(img, 0, 1), cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10)
