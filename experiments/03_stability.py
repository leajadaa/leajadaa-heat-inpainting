"""Reliability experiment 2: stability of explicit Euler time stepping.

Heat-flow inpainting: u_{k+1} = u_k + dt * L u_k inside the hole (h = 1).
Von Neumann / eigenvalue analysis: the 5-point Laplacian has eigenvalues in
(-8, 0), so the amplification factor 1 + dt*lambda stays in [-1, 1] only if

    dt <= 2 / 8 = h^2 / 4 = 0.25.

For a finite hole the largest eigenvalue is a bit below 8, so the true limit
is slightly above 0.25: we compute it exactly from the matrix and test it.
"""
import numpy as np
from scipy.sparse.linalg import eigsh

from common import COLOURS, FIG, load, plt, show
from inpaint import build_system, damage, explicit_diffusion, psnr, square_mask

img = load("camera.png")
n = 40
m = square_mask(img.shape, (300, 380), n)

A, _, _ = build_system(img, m)
lam_max = eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
lam_min = eigsh(A, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
dt_crit = 2 / lam_max
theory = 4 + 4 * np.cos(np.pi / (n + 1))  # exact for an n x n Dirichlet square
print(f"lambda_max(A) = {lam_max:.5f} (formula 4+4cos(pi/(n+1)) = {theory:.5f})")
print(f"critical dt = 2/lambda_max = {dt_crit:.5f}  (textbook bound h^2/4 = 0.25)")
print(f"condition number of A = {lam_max / lam_min:.0f}")

dts = [0.10, 0.20, 0.25, round(dt_crit - 0.0005, 4), round(dt_crit + 0.002, 4), 0.30]
cmap = plt.get_cmap("viridis")
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), gridspec_kw={"width_ratios": [2.4, 1, 1, 1]})
ax = axes[0]
results = {}
for i, dt in enumerate(dts):
    u, change = explicit_diffusion(img, m, dt=dt, steps=3000)
    results[dt] = u
    finite = np.isfinite(change)
    style = "-" if dt <= dt_crit else "--"
    ax.semilogy(np.nonzero(finite)[0], change[finite], style, lw=1.4,
                color=cmap(i / (len(dts) - 1)), label=f"Δt = {dt}")
    status = "diverged" if (not finite.all() or change[-1] > 1) else f"PSNR {psnr(u, img, m):.1f} dB"
    print(f"dt={dt:<7} final max|Δu| = {change[finite][-1]:.2e}  -> {status}")
ax.set(xlabel="time step k", ylabel="max |u_{k+1} − u_k| in hole", ylim=(1e-12, 1e8),
       title=f"(a) Explicit Euler on a {n}×{n} hole: critical Δt = {dt_crit:.4f}")
ax.legend(fontsize=8, ncol=2, loc="upper right")

for j, dt in enumerate([0.20, round(dt_crit + 0.002, 4), 0.30]):
    crop = (slice(240, 360), slice(320, 440))
    u = results[dt]
    shown = np.where(np.isfinite(u), u, 1.0)  # overflowed pixels shown as white
    label = "stable" if dt <= dt_crit else "unstable: checkerboard mode grows"
    show(axes[1 + j], shown[crop], f"({'bcd'[j]}) Δt = {dt}\n{label}")
fig.tight_layout()
fig.savefig(FIG / "03_stability.png")
