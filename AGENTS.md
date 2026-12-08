# STiMS — Scientific Research Agent Charter (`AGENTS.md`)

This charter governs the autonomous scientific workflow used to derive, verify, benchmark, and document **Spacetime Manifold Surfing (STiMS)** against state-of-the-art real-time caustic and curved specular motion-vector methods.

---

## 1. Scientific Charter & Epistemic Integrity

1. **Follow the scientific method strictly:**
   - Formulate explicit, falsifiable hypotheses and failure criteria *before* running experiments.
   - Never tune scenes, camera angles, metrics, or baselines to favor a proposed method.
   - Actively design **adversarial test cases** intended to break the proposed method (caustic cusps & fold singularities, coarse triangulated meshes with $C^0$ vertex normals, multi-branch overlapping water ripples, high-speed motion, 2-bounce refractive glass shells, varying roughness regimes from $\alpha=0$ ideal mirrors to $\alpha=0.25$ glossy metals).
2. **Optimize the proposed method to its genuine best — without compromising honesty:**
   - Do not test a strawman version of either the proposed method or any baseline.
   - Every competitor baseline must be implemented cleanly, verified for correctness, and given fair GPU optimization and tuning.
   - If a defect has a principled mathematical or algorithmic fix, derive, verify, and ablate it. If a fundamental mathematical or hardware limitation remains, characterize it quantitatively and report it plainly.
3. **Negative and bounded results are first-class scientific outcomes:**
   - A rigorous proof that a method excels in regime $A$ while losing to established techniques in regime $B$ is more valuable than an inflated universal claim.
4. **Zero fabricated numbers, zero hand-transcribed tables:**
   - Every metric, plot, table, and crop in the paper must be generated programmatically from logged raw experiment artifacts with recorded scene config, seed, and hardware telemetry.
   - Every theoretical claim must be backed by either a formal derivation (checked numerically in FP64 to $< 10^{-8}$) or an empirical measurement with confidence intervals.

---

## 2. Workstation & Execution Hygiene

1. **Headless execution:** All rendering and benchmark binaries run headless / offscreen via Vulkan compute and ray queries, without creating GUI windows or stealing focus.
2. **GPU telemetry disclosure:** Record GPU model, clocks, power, temperature, and concurrent utilization via `nvidia-smi` before and after benchmark runs. Flag runs executed under concurrent workstation load transparently.
3. **Disciplined memory footprint:** Verify host/GPU memory usage before high-resolution or high-SPP batch renders.

---

## 3. Mathematical & Experimental Standards

### 3.1 Two-Stage Verification (FP64 Oracle → GPU Silicon)
1. **FP64 Analytical & Finite-Difference Oracle (`tests/oracle/`):**
   - Verify half-vector constraints $C(\mathbf{u}; \mathbf{q}) = \mathbf{0}$ for reflection and refraction ($m \in \{1,2\}$).
   - Verify analytical Jacobians $\partial C/\partial \mathbf{u}$ and $\partial C/\partial \mathbf{q}$ against central finite differences (relative error $< 10^{-7}$).
   - Verify $4\times 4$ block-tridiagonal Schur-complement solves against exact dense inversion.
   - Verify GRIS half-vector manifold shift Jacobians against numerical area-ratio and Monte Carlo unbiasedness tests.
2. **Unified Headless Vulkan 1.4 Testbed (`src/`):**
   - Native C++20 + HLSL (DXC SPIR-V) with `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, hardware timestamp queries, and explicit `NaN`/`Inf` diagnostic counters.
   - Evaluates both smooth high-tessellation and coarse low-poly triangulated game-style meshes.

### 3.2 Statistical & Visual Verification Gates
1. **Unbiasedness Test:** Run $N \ge 32$ independent seeded realizations against a converged reference, reporting per-ROI and whole-image relative bias and $z$-scores. Classify methods with finite FP32 tolerance residuals honestly rather than claiming strict unbiasedness.
2. **Fair Comparison Axes:** Equal-time GPU milliseconds (6-run medians with 95% CI), flux conservation, linear HDR RMSE / RelMSE, tone-mapped sRGB PSNR, temporal convergence, curved reflection optical flow error, and native 1:1 magnified crops + error heatmaps.
3. **Independent Automated Peer Review:** Spin up a separate read-only reviewer agent with fresh context to audit derivations, shader parity, baseline fairness, and claims against raw JSON logs.

---

## 4. Repository Layout

```text
STiMS/
├── AGENTS.md                 # Scientific charter & methodology rules
├── README.md                 # Project overview, teaser, build & reproduction guide
├── REPRODUCIBILITY_SPEC.md   # Parameterized spec to recreate benchmarks & research workflow
├── RESEARCH_LOG.md           # Living log of milestones, findings, and negative results
├── LICENSE / LICENSE-PAPER   # MIT (code) and CC BY 4.0 (paper, figures, data)
├── THIRD_PARTY_NOTICES.md    # External toolchain & Python dependency notices
├── CITATION.cff              # Machine-readable citation metadata
├── build.ps1                 # Reproducible C++20 + DXC SPIR-V build & test script
├── src/                      # Standalone headless Vulkan 1.4 testbed & 18 HLSL shaders
├── tests/oracle/             # FP64 analytical/FD derivative, Jacobian & MC unbiasedness suite
├── experiments/              # Automated benchmark harness, raw JSON logs, figure generators
├── figures/                  # Programmatically generated crops, plots, and strict-XML diagrams
└── paper/                    # PDF, LaTeX (acmart), Markdown, BibTeX, and automated peer review
```
