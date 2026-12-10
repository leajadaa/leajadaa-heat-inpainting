# AI-use log

The course asked for a record of the AI tools and outside code used in the project, and what we checked ourselves.

| Date | Tool | What it did |
|---|---|---|
| 2026-11-26 | Claude (Anthropic) | Suggested the project idea from the course's example list. Generated the first version of the library (`inpaint/`), the five experiment scripts, the tests and the README draft. |
| 2026-12-06 | Claude (Anthropic) | Drafted the technical report and the presentation slides from our experiment results. |
| 2026-12-08 | Claude (Anthropic) | Fixed cross-platform differences (bundled font and saved damage masks) so results match on every OS. |

## What we checked ourselves

- Re-ran the test suite and the experiment scripts on our own machines and compared the numbers with the report.
- Reviewed the code, the derivations (5-point stencil, Euler = Jacobi at Δt = ¼, the stability limit Δt ≤ 2/λ_max) and the results, and presented and defended them in the course oral.
- Edited the report and the slides.

## Outside code and data

- NumPy, SciPy (`scipy.sparse`, `splu`, `eigsh`), Matplotlib, Pillow, imageio, pytest
- Sample images from scikit-image (`camera`, `astronaut`)
