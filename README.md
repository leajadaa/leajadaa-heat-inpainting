# Heat-Flow Inpainting

[![tests](https://github.com/leajadaa/leajadaa-heat-inpainting/actions/workflows/tests.yml/badge.svg)](https://github.com/leajadaa/leajadaa-heat-inpainting/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Repairing damaged photos by solving the heat equation**
A numerical computing project: finite differences, sparse linear solvers, and time-stepping stability, applied to image restoration.

<p align="center"><img src="figures/demo.gif" width="320" alt="Text and scratches disappearing as heat flows into the damaged pixels"></p>

Treat each pixel's brightness as a temperature. Missing pixels form a "cold room" whose walls are the surrounding known pixels. Let heat flow until it reaches steady state, and the hole is filled with the smoothest image consistent with its border. That steady state is **Laplace's equation**, the same problem as heating a 2D room, solved here on real photographs.

**Authors:** Lea Jadaa and Christopher Haddad · MATH 203 Numerical Computing, AUB Mediterraneo, Fall 2026

---

## Results at a glance

![Before / after on three kinds of damage](figures/01_minimum_result.png)

| Damage | Pixels repaired | Mean-colour fill | **Laplace fill** |
|---|---:|---:|---:|
| Scratches | 29,202 | 10.5 dB | **24.0 dB** |
| Text overlay | 10,277 | 12.9 dB | **20.8 dB** |
| Square hole (40 px) | 1,600 | 16.3 dB | **18.0 dB** |

PSNR is measured only on the repaired pixels against the undamaged original (higher is better). Each repair takes under 0.1 s with sparse LU.

---

## A. Problem and model

Find intensities *u* inside the damaged region Ω such that

$$\nabla^2 u = u_{xx} + u_{yy} = 0 \ \text{ in } \Omega, \qquad u = u_{\text{known}} \text{ on } \partial\Omega.$$

The time-dependent version, $u_t = \nabla^2 u$, is the heat equation. Its steady state is the same solution.

**Assumptions.** The image is locally smooth inside the hole. Colour channels are independent. Pixels at the image border have zero-flux (Neumann) edges.

## B. Numerical methods

| Method | MATH 203 topic | Where |
|---|---|---|
| 5-point central-difference Laplacian | Finite differences | `inpaint/laplacian.py` |
| Sparse system **A x = b**, one row per missing pixel | Linear systems | `build_system` |
| Sparse LU (factorise once, solve for R, G, B) | Direct solvers | `solve_direct` |
| Jacobi, Gauss–Seidel, SOR (red-black ordering) | Iterative solvers | `inpaint/solvers.py` |
| Explicit Euler on the heat equation | Time stepping and stability | `explicit_diffusion` |

**Key insight:** explicit Euler with Δt = 0.25 is exactly one Jacobi sweep:

$$u + \tfrac14(u_N+u_S+u_E+u_W-4u) = \tfrac14(u_N+u_S+u_E+u_W).$$

"Run the heat equation to steady state" and "iterate a linear solver" are the same computation (verified in `tests/`).

## C. Discrete representation

The pixel grid is the mesh (h = 1). The unknowns are the masked pixels, and each matrix row has at most 5 non-zeros. **A** is symmetric positive-definite. For a 40×40 hole, cond(**A**) ≈ 681, and it grows like n².

## D. Reliability investigation

### 1. Solver convergence: `experiments/02_solver_convergence.py`
![Solver convergence](figures/02_solver_convergence.png)

- Jacobi converges at the predicted rate $\rho_J = \cos(\pi/(n+1))$. Gauss–Seidel needs about half the iterations.
- The SOR sweep finds its best ω at **1.88**, matching the theory value $\omega^* = 2/(1+\sin(\pi/(n+1))) = 1.880$.
- Iterations grow like **n^1.8** for Jacobi and Gauss–Seidel (theory: n²) but only **n^0.94** for optimal SOR (theory: n). For a 96×96 hole: Jacobi needs 17,191 iterations, SOR needs 247.

### 2. Time-step stability: `experiments/03_stability.py`
![Stability](figures/03_stability.png)

The textbook bound is Δt ≤ h²/4 = 0.25. Computing the largest eigenvalue of **A** directly gives λ_max = 7.988 (formula: 4 + 4cos(π/(n+1))), so the exact limit for this hole is **Δt = 2/λ_max = 0.2504**. Just below it the iteration converges. At Δt = 0.2524 the highest-frequency *checkerboard* mode grows until it overflows.

### 3. Accuracy and floating point: `experiments/04_accuracy.py`
![Accuracy](figures/04_accuracy.png)

- **Verification:** $u = e^x \sin y$ is an exact harmonic function. The error shrinks with fitted slope **1.99**, confirming the O(h²) truncation error of the 5-point stencil.
- **Precision:** in float32 the error stops improving at h ≈ 1/64 and then *rises*, because round-off amplified by cond(**A**) ∝ 1/h² overtakes the truncation error. More resolution is not always better.
- **Validation on photos:** small holes in smooth sky reach >50 dB. Holes crossing an edge (the coat) drop to about 15–18 dB.

## E. Interpretation

Laplace inpainting is fast and reliable for thin damage (scratches, text) and smooth regions. It is the *smoothest* possible fill, so it cannot invent texture or continue sharp edges: the tripod leg in the square-hole example is blurred away.

## F. Limitations and next steps

- **Edges get blurred.** Next: Perona–Malik anisotropic diffusion (the diffusivity falls near edges), which makes the problem nonlinear and needs Newton or Picard iteration.
- **Texture is lost.** Compare against patch-based or learned (neural) inpainting on the same masks and metrics.
- **Iteration cost grows with hole size.** Next: conjugate gradient and multigrid, compared with SOR.
- **Implicit time stepping** (backward Euler or Crank–Nicolson) removes the Δt limit. Compare cost per step against stability.

---

## Run it

Requires Python 3.10 or newer.

```bash
git clone https://github.com/leajadaa/leajadaa-heat-inpainting.git
cd leajadaa-heat-inpainting
python3 -m venv .venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                          # 8 validation tests
cd experiments
python 01_minimum_result.py                  # before/after figures + PSNR table
python 02_solver_convergence.py              # Jacobi vs Gauss-Seidel vs SOR
python 03_stability.py                       # explicit Euler stability limit
python 04_accuracy.py                        # grid convergence, float32, hole size
python 05_demo_gif.py                        # animated demo
```

```python
from inpaint import solve_direct, text_mask
repaired = solve_direct(image, mask)   # image: (H, W) or (H, W, 3) floats in [0, 1]; mask: bool
```

## Repository layout

```
inpaint/        laplacian.py (A x = b assembly), solvers.py, masks_metrics.py
experiments/    one script per figure
tests/          manufactured-solution and solver-consistency tests
figures/        generated outputs
images/         test images, plus the exact damage masks used for the results (images/masks/)
```

The drawn masks (scratches, text) are saved in `images/masks/` so that results are identical on every computer: text rendering differs slightly between Pillow versions.

## Authors

- **Lea Jadaa**
- **Christopher Haddad**

Course project for MATH 203 Numerical Computing at AUB Mediterraneo (Fall 2026).

## Credits

Test images (`camera`, `astronaut`) come from scikit-image's sample data; see the scikit-image documentation for their sources and licensing. Built with NumPy, SciPy, Matplotlib and Pillow. AI assistance is documented in [AI_USE_LOG.md](AI_USE_LOG.md), as the course requires.

## License

The code is released under the [MIT License](LICENSE). The test images keep their own licences (see above).
