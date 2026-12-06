"""Animated demo for the README: watch the heat flow into the damaged pixels.

Each frame is explicit Euler at dt = 0.25 (= one Jacobi sweep) on all three
colour channels; frames are spaced geometrically because the slow, smooth
modes need many more iterations than the fast ones (see experiment 02).
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import FIG, load
from inpaint import discrete_laplacian, psnr, scratch_mask, solve_direct, text_mask

rgb = load("astronaut.png")[::2, ::2]  # 256 x 256 keeps the GIF small
m = text_mask(rgb.shape, "REMOVE ME", size=32, position=(20, 210)) | \
    scratch_mask(rgb.shape, n_lines=8, width=3, seed=7)

u = rgb.copy(); u[m] = 1.0  # start from white damage
targets = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
frames, k = [], 0
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
except OSError:
    font = ImageFont.load_default()


def frame(img, caption):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    canvas = Image.new("RGB", (im.width, im.height + 26), (20, 20, 24))
    canvas.paste(im, (0, 0))
    ImageDraw.Draw(canvas).text((8, im.height + 5), caption, fill=(240, 240, 240), font=font)
    return canvas


for t in targets:
    while k < t:
        for c in range(3):
            ch = u[..., c]
            ch[m] += 0.25 * discrete_laplacian(ch)[m]
        k += 1
    frames.append(frame(u, f"Heat flow: iteration {k}"))

final = solve_direct(rgb, m)
frames.append(frame(final, f"Converged: PSNR {psnr(final, rgb, m):.1f} dB"))
durations = [500] + [260] * (len(frames) - 2) + [2200]
frames[0].save(FIG / "demo.gif", save_all=True, append_images=frames[1:], duration=durations,
               loop=0, optimize=True)
print("frames:", len(frames), "->", FIG / "demo.gif")
