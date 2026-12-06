"""Validation tests. Run with:  python -m pytest -q"""
import numpy as np
import pytest

from inpaint import (build_system, solve_direct, jacobi, gauss_seidel, sor,
                     explicit_diffusion, square_mask)


def grid(n):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    return x, y


def test_matrix_is_symmetric_with_correct_stencil():
    img = np.zeros((10, 10))
    m = square_mask(img.shape, (5, 5), 4)
    A, _, _ = build_system(img, m)
    assert abs(A - A.T).max() == 0
    assert np.allclose(A.diagonal(), 4)          # interior hole: full stencil
    # weakly diagonally dominant: row sums >= 0 (known neighbours were moved to b)
    assert (np.asarray(A.sum(axis=1)).ravel() >= 0).all()


def test_quadratic_harmonic_is_reproduced_exactly():
    # u = x^2 - y^2 is harmonic and the 5-point stencil is exact for quadratics,
    # so the discrete solution must match to round-off.
    x, y = grid(41)
    u = x**2 - y**2
    m = square_mask(u.shape, (20, 20), 20)
    rec = solve_direct(np.where(m, 0, u), m)
    assert np.abs(rec - u)[m].max() < 1e-12


@pytest.mark.parametrize("solver", [jacobi, gauss_seidel, lambda i, m, **k: sor(i, m, omega=1.8, **k)])
def test_iterative_solvers_match_direct(solver):
    rng = np.random.default_rng(1)
    img = rng.random((30, 30))
    m = square_mask(img.shape, (15, 15), 12)
    ref = solve_direct(img, m)
    u, hist, _ = solver(img, m, tol=1e-10)
    assert hist[-1] < 1e-10
    assert np.abs(u - ref)[m].max() < 1e-8


def test_second_order_grid_convergence():
    # u = e^x sin(y) is harmonic but not polynomial -> truncation error O(h^2)
    errs, hs = [], []
    for n in (17, 33, 65, 129):
        x, y = grid(n)
        u = np.exp(x) * np.sin(y)
        m = np.zeros_like(u, bool); m[1:-1, 1:-1] = True
        # h cancels for Laplace's equation (RHS = 0), so the h = 1 stencil is fine
        rec = solve_direct(np.where(m, 0, u), m)
        errs.append(np.abs(rec - u)[m].max()); hs.append(1 / (n - 1))
    order = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    assert 1.8 < order < 2.2


def test_explicit_euler_at_quarter_equals_jacobi():
    rng = np.random.default_rng(2)
    img = rng.random((20, 20))
    m = square_mask(img.shape, (10, 10), 8)
    u_euler, _ = explicit_diffusion(img, m, dt=0.25, steps=7)
    u_jac, _, _ = jacobi(img, m, tol=0, max_iter=7)
    assert np.allclose(u_euler, u_jac)


def test_explicit_euler_blows_up_above_stability_limit():
    rng = np.random.default_rng(3)
    img = rng.random((40, 40))
    m = square_mask(img.shape, (20, 20), 30)
    _, ok = explicit_diffusion(img, m, dt=0.24, steps=2000)
    _, bad = explicit_diffusion(img, m, dt=0.30, steps=2000)
    assert ok[-1] < 1e-3
    assert not np.isfinite(bad[-1]) or bad[-1] > 1e6
