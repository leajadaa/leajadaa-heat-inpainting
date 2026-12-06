# AI-use log

The course requires a short log of AI tools and outside code: what helped, and what we checked ourselves. Keep it honest and up to date. Graders and the oral will ask about it.

| Date | Tool | What it did | What we checked ourselves |
|---|---|---|---|
| 2026-11-26 | Claude | Generated the first version of the library (`inpaint/`), the five experiment scripts, the tests and the README draft. | _TODO: e.g. derived the 5-point stencil and the h²/4 stability bound by hand; re-ran the tests; checked λ_max against 4 + 4cos(π/(n+1)); ..._ |
| 2026-12-06 | Claude | Drafted the technical report and the presentation slides from our experiment results. | _TODO: e.g. checked every number in the report against the script output; rewrote sections in our own words; ..._ |
| | | | |

## Outside code and data
- NumPy, SciPy (`scipy.sparse`, `splu`, `eigsh`), Matplotlib, Pillow, imageio
- Sample images from scikit-image (`camera`, `astronaut`)

## Things to verify independently before the oral
- [ ] Derive the 5-point stencil and how known neighbours move into **b**
- [ ] Show why explicit Euler with Δt = 0.25 equals one Jacobi sweep
- [ ] Derive the stability limit Δt ≤ 2/λ_max and why the checkerboard mode blows up first
- [ ] Explain red-black ordering and why it lets Gauss–Seidel run vectorised
- [ ] Explain why the float32 error rises on fine grids (cond(A) ∝ 1/h²)
