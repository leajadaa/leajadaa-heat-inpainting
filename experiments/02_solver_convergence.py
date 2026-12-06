"""Reliability experiment 1: how fast do the linear solvers converge?

We fill square holes of side n in the camera image and record the relative
residual ||b - Ax|| / ||b|| at every iteration.

Theory for the model problem (n x n Dirichlet square):
  spectral radius of Jacobi  rho_J  = cos(pi / (n+1))   -> iterations ~ n^2
  Gauss-Seidel               rho_GS = rho_J^2            -> ~ half of Jacobi
  SOR with optimal omega     rho    = omega* - 1         -> iterations ~ n
"""
import time

import numpy as np

from common import COLOURS, FIG, load, plt
from inpaint import gauss_seidel, jacobi, optimal_omega, solve_direct, sor, square_mask

img = load("camera.png")
TOL = 1e-6
centre = (300, 380)

# ---------------------------------------------------------------- (a) residual curves, n = 48
n = 48
m = square_mask(img.shape, centre, n)
_, hJ, _ = jacobi(img, m, tol=TOL)
_, hG, _ = gauss_seidel(img, m, tol=TOL)
w = optimal_omega(n)
_, hS, _ = sor(img, m, omega=w, tol=TOL)

rhoJ = np.cos(np.pi / (n + 1))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
a.semilogy(hJ, color=COLOURS["jacobi"], label=f"Jacobi ({len(hJ)-1} it)")
a.semilogy(hG, color=COLOURS["gs"], label=f"Gauss-Seidel ({len(hG)-1} it)")
a.semilogy(hS, color=COLOURS["sor"], label=f"SOR, ω={w:.3f} ({len(hS)-1} it)")
k = np.arange(len(hJ))
a.semilogy(k, hJ[50] * rhoJ ** (k - 50), "k:", lw=1, label=r"theory: $\rho_J^k$, $\rho_J=\cos(\pi/(n+1))$")
a.axhline(TOL, color="grey", lw=0.8, ls="--")
a.set(xlabel="iteration k", ylabel="relative residual", title=f"(a) Convergence, {n}×{n} hole",
      ylim=(TOL / 10, 2))
a.legend(fontsize=8)

# ---------------------------------------------------------------- (b) omega sweep
omegas = np.round(np.arange(1.0, 1.99, 0.04), 3)
its = [len(sor(img, m, omega=o, tol=TOL)[1]) - 1 for o in omegas]
a = ax[1]
a.plot(omegas, its, "o-", color=COLOURS["sor"], ms=4)
a.axvline(w, color="k", ls=":", lw=1, label=f"theoretical ω* = {w:.3f}")
a.set(xlabel="relaxation factor ω", ylabel=f"iterations to {TOL:g}",
      title="(b) SOR: choosing ω", yscale="log")
a.legend(fontsize=8)

# ---------------------------------------------------------------- (c) scaling with hole size
sizes = [8, 16, 24, 32, 48, 64, 96]
rows = []
for s in sizes:
    mm = square_mask(img.shape, centre, s)
    r = {"n": s}
    for name, f in [("jacobi", lambda: jacobi(img, mm, tol=TOL)),
                    ("gs", lambda: gauss_seidel(img, mm, tol=TOL)),
                    ("sor", lambda: sor(img, mm, omega=optimal_omega(s), tol=TOL))]:
        t = time.perf_counter(); h = f()[1]; r[name] = len(h) - 1
        r[name + "_t"] = time.perf_counter() - t
    t = time.perf_counter(); solve_direct(img, mm); r["direct_t"] = time.perf_counter() - t
    rows.append(r)

a = ax[2]
ns = np.array(sizes)
a.loglog(ns, [r["jacobi"] for r in rows], "o-", color=COLOURS["jacobi"], label="Jacobi")
a.loglog(ns, [r["gs"] for r in rows], "s-", color=COLOURS["gs"], label="Gauss-Seidel")
a.loglog(ns, [r["sor"] for r in rows], "^-", color=COLOURS["sor"], label="SOR (optimal ω)")
a.loglog(ns, 0.9 * ns**2 * rows[3]["jacobi"] / 32**2 / 0.9, "k:", lw=1, label=r"$\propto n^2$")
a.loglog(ns, ns * rows[3]["sor"] / 32, "k--", lw=1, label=r"$\propto n$")
a.set(xlabel="hole side n (pixels)", ylabel=f"iterations to {TOL:g}",
      title="(c) Cost grows with hole size")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_solver_convergence.png")

slopes = {k: np.polyfit(np.log(ns[2:]), np.log([r[k] for r in rows][2:]), 1)[0]
          for k in ("jacobi", "gs", "sor")}
print(f"n={n}: Jacobi {len(hJ)-1}, GS {len(hG)-1}, SOR {len(hS)-1} iterations; best sweep ω={omegas[int(np.argmin(its))]}")
print("fitted growth exponents (iterations ~ n^p):", {k: round(v, 2) for k, v in slopes.items()})
print(f"{'n':>4} {'unknowns':>9} {'Jacobi':>8} {'GS':>7} {'SOR':>6} | {'t_J':>7} {'t_GS':>7} {'t_SOR':>7} {'t_LU':>7}")
for r in rows:
    print(f"{r['n']:4d} {r['n']**2:9d} {r['jacobi']:8d} {r['gs']:7d} {r['sor']:6d} | "
          f"{r['jacobi_t']:7.3f} {r['gs_t']:7.3f} {r['sor_t']:7.3f} {r['direct_t']:7.3f}")
