"""Masks (where the damage is) and error metrics (how good the repair is)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ------------------------------------------------------------------ masks
# Drawn masks (strokes, text) depend slightly on the Pillow/FreeType version, so
# the exact masks used for the results are saved in images/masks/ and reused.
# A mask is only drawn if no saved copy exists for those parameters.
MASK_DIR = Path(__file__).resolve().parents[1] / "images" / "masks"


def _cached(kind, params, draw):
    key = hashlib.sha1(repr((kind, params)).encode()).hexdigest()[:12]
    path = MASK_DIR / f"{kind}_{key}.png"
    if path.exists():
        return np.array(Image.open(path)) > 0
    mask = draw()
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8)).save(path)
    return mask


def square_mask(shape, center, size):
    m = np.zeros(shape[:2], dtype=bool)
    r, c = center
    h = size // 2
    m[r - h:r + h, c - h:c + h] = True
    return m


def scratch_mask(shape, n_lines=12, width=4, seed=0):
    """Random thin strokes, like scratches on an old photo."""
    return _cached("scratch", (tuple(shape[:2]), n_lines, width, seed),
                   lambda: _draw_scratches(shape, n_lines, width, seed))


def _draw_scratches(shape, n_lines, width, seed):
    rng = np.random.default_rng(seed)
    H, W = shape[:2]
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for _ in range(n_lines):
        pts = [(int(rng.integers(0, W)), int(rng.integers(0, H))) for _ in range(3)]
        d.line(pts, fill=255, width=width, joint="curve")
    return np.array(img) > 0


def text_mask(shape, text="MATH 203", size=60, position=(40, 40)):
    """Text stamped over the image (the classic 'remove the caption' demo)."""
    return _cached("text", (tuple(shape[:2]), text, size, tuple(position)),
                   lambda: _draw_text(shape, text, size, position))


def _draw_text(shape, text, size, position):
    H, W = shape[:2]
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    # Matplotlib ships DejaVu Sans Bold, so the mask is identical on every OS
    import matplotlib
    font_path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
    font = ImageFont.truetype(font_path, size)
    d.text(position, text, fill=255, font=font)
    return np.array(img) > 0


def damage(image, mask, colour=1.0):
    """Paint the mask so the 'before' picture shows what is missing."""
    out = np.array(image, dtype=float, copy=True)
    out[mask] = colour
    return out


# ---------------------------------------------------------------- metrics
def rmse(a, b, mask):
    """Root-mean-square error over the repaired pixels only (values in [0, 1])."""
    d = (np.asarray(a, float) - np.asarray(b, float))[mask]
    return float(np.sqrt(np.mean(d ** 2)))


def psnr(a, b, mask):
    """Peak signal-to-noise ratio in dB over the mask (higher is better)."""
    e = rmse(a, b, mask)
    return float("inf") if e == 0 else float(20 * np.log10(1.0 / e))
