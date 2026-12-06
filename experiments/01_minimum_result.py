"""Minimum result: repair three kinds of damage and measure the error.

Because we damage a photo ourselves, we know the true pixels and can compute
RMSE / PSNR on the repaired region. Baseline: fill the hole with the mean
colour of the known pixels.
"""
import time

import numpy as np

from common import FIG, load, plt, show
from inpaint import damage, psnr, scratch_mask, solve_direct, square_mask, text_mask

img = load("camera.png")
H, W = img.shape
masks = {
    "Square hole (40 px)": square_mask(img.shape, (300, 330), 40),
    "Scratches": scratch_mask(img.shape, n_lines=14, width=4, seed=3),
    "Text overlay": text_mask(img.shape, "MATH 203", size=70, position=(60, 400)),
}

fig, axes = plt.subplots(3, 3, figsize=(10, 10.4))
print(f"{'damage':22s} {'pixels':>8s} {'mean-fill PSNR':>15s} {'Laplace PSNR':>13s} {'time':>7s}")
for row, (name, m) in zip(axes, masks.items()):
    t = time.perf_counter()
    rec = solve_direct(img, m)
    dt = time.perf_counter() - t
    base = np.where(m, img[~m].mean(), img)
    p_base, p_rec = psnr(base, img, m), psnr(rec, img, m)
    print(f"{name:22s} {m.sum():8d} {p_base:13.1f} dB {p_rec:10.1f} dB {dt:6.2f}s")
    show(row[0], damage(img, m, 1.0), f"Damaged: {name}")
    show(row[1], rec, f"Repaired  (PSNR {p_rec:.1f} dB)")
    show(row[2], img, "Ground truth")
fig.suptitle("Inpainting by solving Laplace's equation  (5-point FD, sparse LU)", fontsize=13,
             fontweight="bold")
fig.savefig(FIG / "01_minimum_result.png")

# colour version: same A for every channel -> factorise once, solve 3 times
rgb = load("astronaut.png")
m = text_mask(rgb.shape, "REMOVE ME", size=64, position=(40, 420)) | \
    scratch_mask(rgb.shape, n_lines=8, width=5, seed=7)
rec = solve_direct(rgb, m)
fig, ax = plt.subplots(1, 2, figsize=(10, 5.2))
show(ax[0], damage(rgb, m, 1.0), "Damaged")
show(ax[1], rec, f"Repaired  (PSNR {psnr(rec, rgb, m):.1f} dB on masked pixels)")
fig.savefig(FIG / "01_colour_before_after.png")
print("colour PSNR:", round(psnr(rec, rgb, m), 1), "dB")
