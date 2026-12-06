"""Reliability experiment 3: is the discretisation correct, and how accurate?

(a) Verification with a manufactured solution. u = e^x sin(y) is harmonic, so
    it is the exact answer to the continuous problem. We blank the interior of
    the unit square, solve, and measure the max error as the grid is refined.
    The 5-point stencil has truncation error O(h^2), so the slope must be 2.

   Floating point: the same solve in float32 vs float64. Error stops falling
    once discretisation error drops below round-off amplified by cond(A).

(b) Validation on real images: PSNR vs hole size. Laplace is a smooth model,
    so error grows with the hole: this is the method's main limitation.
"""
import numpy as np
from scipy.sparse.linalg import spsolve

from common import COLOURS, FIG, load, plt
from inpaint import build_system, psnr, scatter, solve_direct, square_mask

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))

# ---------------------------------------------------------------- (a) + (b)
ns = [9, 17, 33, 65, 129, 257]
e64, e32, hs = [], [], []
for n in ns:
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    u = np.exp(x) * np.sin(y)
    m = np.zeros_like(u, bool); m[1:-1, 1:-1] = True
    hs.append(1 / (n - 1))
    e64.append(np.abs(solve_direct(np.where(m, 0, u), m) - u)[m].max())
    A, b, _ = build_system(np.where(m, 0, u), m)
    x32 = spsolve(A.astype(np.float32).tocsc(), b.astype(np.float32))
    e32.append(np.abs(scatter(u, m, x32) - u)[m].max())
hs = np.array(hs)
p = np.polyfit(np.log(hs), np.log(e64), 1)[0]
a = ax[0]
a.loglog(hs, e64, "o-", color=COLOURS["gs"], label=f"float64 (fitted slope {p:.2f})")
a.loglog(hs, e32, "s--", color=COLOURS["jacobi"], label="float32")
a.loglog(hs, e64[0] * (hs / hs[0]) ** 2, "k:", lw=1, label=r"$O(h^2)$ reference")
a.invert_xaxis()
a.set(xlabel="grid spacing h", ylabel="max error vs exact solution",
      title=r"(a) Grid convergence, $u=e^x\sin y$")
a.legend(fontsize=8)
print("h:", np.round(hs, 4))
print("float64 error:", [f"{e:.2e}" for e in e64], f"slope {p:.2f}")
print("float32 error:", [f"{e:.2e}" for e in e32])

# ---------------------------------------------------------------- (c)
img = load("camera.png")
sizes = [4, 8, 16, 24, 32, 48, 64, 96]
centres = [(110, 420), (300, 380), (430, 440), (150, 60)]  # sky, grass, grass, sky/coat
a = ax[1]
for c, lbl in zip(centres, ["sky", "grass", "grass (lower)", "coat edge"]):
    vals = [psnr(solve_direct(img, square_mask(img.shape, c, s)), img, square_mask(img.shape, c, s))
            for s in sizes]
    a.plot(sizes, vals, "o-", ms=4, label=f"hole centred on {lbl}")
    print(f"PSNR vs size at {lbl}:", [round(v, 1) for v in vals])
a.set(xlabel="hole side (pixels)", ylabel="PSNR on hole (dB)",
      title="(b) Real image: smooth regions fill well, edges & texture do not")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "04_accuracy.png")
