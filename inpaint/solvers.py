"""Solvers for the inpainting problem.

Two families, matching two MATH 203 topics:

1. Linear-system solvers for A x = b (finite differences + Ax = b)
   - direct:        sparse LU factorisation (scipy splu)
   - jacobi:        every unknown <- average of its 4 neighbours (old values)
   - gauss_seidel:  same, but uses new values as soon as they exist
                    (red-black ordering so it vectorises in NumPy)
   - sor:           Gauss-Seidel with over-relaxation factor omega

2. Time stepping (explicit Euler on the heat equation u_t = Laplacian(u))
   - explicit_diffusion: u <- u + dt * Laplacian(u) inside the mask
     Stable only for dt <= h^2 / 4 = 0.25 (h = 1 pixel).

Key observation for the oral: explicit Euler with dt = 0.25 *is* Jacobi:
    u + 0.25 * (u_N + u_S + u_E + u_W - 4u) = (u_N + u_S + u_E + u_W) / 4
So "running the heat equation until steady state" and "iterating a linear
solver" are the same computation seen from two angles.

Iterative solvers work on the full image grid so they can be animated.
All of them record the residual history ||b - A x||_2 / ||b||_2.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import splu

from .laplacian import build_system, scatter


# --------------------------------------------------------------------------
# grid helpers
# --------------------------------------------------------------------------
def _neighbour_sum_and_count(u: np.ndarray):
    """Sum of the 4 in-image neighbours and how many there are (Neumann edge)."""
    s = np.zeros_like(u)
    n = np.zeros_like(u)
    s[1:, :] += u[:-1, :]; n[1:, :] += 1
    s[:-1, :] += u[1:, :]; n[:-1, :] += 1
    s[:, 1:] += u[:, :-1]; n[:, 1:] += 1
    s[:, :-1] += u[:, 1:]; n[:, :-1] += 1
    return s, n


def discrete_laplacian(u: np.ndarray) -> np.ndarray:
    """5-point Laplacian with zero-flux image edges (h = 1)."""
    s, n = _neighbour_sum_and_count(u)
    return s - n * u


def relative_residual(u: np.ndarray, mask: np.ndarray, b_norm: float) -> float:
    """||b - A x|| / ||b||, evaluated directly on the grid."""
    r = discrete_laplacian(u)[mask]  # = -(A x - b) restricted to unknowns
    return float(np.linalg.norm(r) / b_norm)


def initial_guess(image: np.ndarray, mask: np.ndarray, fill: str = "zero") -> np.ndarray:
    u = np.array(image, dtype=float, copy=True)
    u[mask] = 0.0 if fill == "zero" else float(image[~mask].mean())
    return u


# --------------------------------------------------------------------------
# 1. linear-system solvers
# --------------------------------------------------------------------------
def solve_direct(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Sparse LU. Handles (H, W) or (H, W, C); factorises A once per image."""
    image = np.asarray(image, dtype=float)
    channels = image[..., None] if image.ndim == 2 else image
    A, _, _ = build_system(channels[..., 0], mask)
    lu = splu(A.tocsc())  # A only depends on the mask, so reuse for every channel
    out = np.empty_like(channels)
    for c in range(channels.shape[-1]):
        _, b, _ = build_system(channels[..., c], mask)
        out[..., c] = scatter(channels[..., c], mask, lu.solve(b))
    return out[..., 0] if image.ndim == 2 else out


def _crop_window(mask):
    """Bounding box of the mask plus a 1-pixel ring of known neighbours.

    Only masked pixels change and they only read their 4 neighbours, so
    iterating on this window gives exactly the same numbers as iterating on
    the full image, at a fraction of the cost.
    """
    rows, cols = np.nonzero(mask)
    H, W = mask.shape
    return (slice(max(rows.min() - 1, 0), min(rows.max() + 2, H)),
            slice(max(cols.min() - 1, 0), min(cols.max() + 2, W)))


def _iterate(image, mask, update_factory, tol, max_iter, snapshot_every, fill):
    """Shared loop for the iterative solvers (runs on a cropped window)."""
    full = np.asarray(image, dtype=float)
    win = _crop_window(mask)
    u_full, hist, snaps = _iterate_window(full[win], mask[win], update_factory,
                                          tol, max_iter, snapshot_every, fill)
    out = full.copy()
    out[mask] = 0.0 if fill == "zero" else float(full[~mask].mean())
    pasted = []
    for s in snaps:
        frame = out.copy(); frame[win] = s; pasted.append(frame)
    out[win] = u_full
    return out, hist, pasted


def _iterate_window(image, mask, update_factory, tol, max_iter, snapshot_every, fill):
    update = update_factory(mask)
    _, b, _ = build_system(image, mask)
    b_norm = np.linalg.norm(b) or 1.0
    u = initial_guess(image, mask, fill)
    history = [relative_residual(u, mask, b_norm)]
    snapshots = [u.copy()] if snapshot_every else []
    for k in range(1, max_iter + 1):
        update(u)
        history.append(relative_residual(u, mask, b_norm))
        if snapshot_every and k % snapshot_every == 0:
            snapshots.append(u.copy())
        if history[-1] < tol:
            break
    return u, np.array(history), snapshots


def jacobi(image, mask, tol=1e-6, max_iter=50_000, snapshot_every=0, fill="zero"):
    def factory(m):
        def update(u):
            s, n = _neighbour_sum_and_count(u)
            u[m] = (s / n)[m]  # all unknowns use OLD neighbour values
        return update
    return _iterate(image, mask, factory, tol, max_iter, snapshot_every, fill)


def sor(image, mask, omega=1.0, tol=1e-6, max_iter=50_000, snapshot_every=0, fill="zero"):
    """Red-black SOR. omega = 1 gives Gauss-Seidel."""
    def factory(m):
        rr, cc = np.indices(m.shape)
        colours = [m & ((rr + cc) % 2 == 0), m & ((rr + cc) % 2 == 1)]

        def update(u):
            for colour in colours:  # red pixels only touch black ones, and vice versa
                s, n = _neighbour_sum_and_count(u)
                gs = (s / n)[colour]
                u[colour] = (1 - omega) * u[colour] + omega * gs
        return update
    return _iterate(image, mask, factory, tol, max_iter, snapshot_every, fill)


def gauss_seidel(image, mask, **kw):
    return sor(image, mask, omega=1.0, **kw)


def optimal_omega(n: int) -> float:
    """Theoretical optimum for the model problem on an n x n square:
    omega* = 2 / (1 + sin(pi / (n + 1)))."""
    return 2.0 / (1.0 + np.sin(np.pi / (n + 1)))


# --------------------------------------------------------------------------
# 2. time stepping
# --------------------------------------------------------------------------
def explicit_diffusion(image, mask, dt=0.2, steps=1000, fill="zero", record_every=1):
    """Explicit Euler on u_t = Laplacian(u), only inside the mask.

    Returns the final image and the max-abs change history (to spot blow-up).
    """
    u = initial_guess(np.asarray(image, dtype=float), mask, fill)
    change = []
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(steps):
            du = dt * discrete_laplacian(u)
            u[mask] += du[mask]
            if k % record_every == 0:
                change.append(float(np.abs(du[mask]).max()))
            if not np.isfinite(change[-1]):
                break
    return u, np.array(change)
