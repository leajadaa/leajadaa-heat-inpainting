"""Assemble the discrete Laplace problem for image inpainting.

Model
-----
Treat pixel intensity u(x, y) like a steady-state temperature. Inside the
damaged region Omega (the mask) we require

    Laplacian(u) = u_xx + u_yy = 0          (Laplace's equation)

with the known pixels around Omega acting as Dirichlet boundary values.
This is exactly the Lab 1 "2D room" problem: the room is the hole, the walls
are the surrounding pixels.

Discretisation (pixel spacing h = 1)
------------------------------------
Five-point central-difference stencil at an unknown pixel p:

    4 u_p - u_N - u_S - u_E - u_W = 0

Neighbours that are *known* move to the right-hand side. Neighbours that
fall outside the image are dropped (zero-flux / Neumann edge), which lowers
the diagonal from 4 to the number of in-image neighbours.

Result: a sparse, symmetric positive-definite system A x = b with one row
per masked pixel and at most 5 non-zeros per row.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# (row offset, column offset) of the four stencil neighbours
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def build_system(image: np.ndarray, mask: np.ndarray):
    """Build A x = b for one greyscale channel.

    Parameters
    ----------
    image : (H, W) float array. Values inside the mask are ignored.
    mask  : (H, W) bool array, True where the pixel is unknown.

    Returns
    -------
    A     : (N, N) scipy.sparse.csr_matrix, N = number of masked pixels
    b     : (N,) right-hand side built from known neighbours
    index : (H, W) int array mapping pixel -> unknown number (-1 if known)
    """
    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    H, W = mask.shape

    index = -np.ones((H, W), dtype=np.int64)
    rows, cols = np.nonzero(mask)
    N = rows.size
    index[rows, cols] = np.arange(N)

    diag = np.zeros(N)
    b = np.zeros(N)
    off_r, off_c = [], []  # off-diagonal coupling entries (value -1)

    for dr, dc in NEIGHBOURS:
        nr, nc = rows + dr, cols + dc
        inside = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        diag[inside] += 1.0  # each in-image neighbour adds 1 to the diagonal

        p = np.nonzero(inside)[0]
        nr, nc = nr[inside], nc[inside]
        unknown = mask[nr, nc]

        # unknown neighbour -> coupling in A
        off_r.append(p[unknown])
        off_c.append(index[nr[unknown], nc[unknown]])
        # known neighbour -> contributes to b
        np.add.at(b, p[~unknown], image[nr[~unknown], nc[~unknown]])

    off_r = np.concatenate(off_r)
    off_c = np.concatenate(off_c)
    A = sp.csr_matrix(
        (
            np.concatenate([diag, -np.ones(off_r.size)]),
            (np.concatenate([np.arange(N), off_r]), np.concatenate([np.arange(N), off_c])),
        ),
        shape=(N, N),
    )
    return A, b, index


def scatter(image: np.ndarray, mask: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Write the solution vector x back into a copy of the image."""
    out = np.array(image, dtype=float, copy=True)
    out[mask] = x  # np.nonzero order == row-major order used in build_system
    return out
