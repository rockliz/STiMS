# Reproducibility & Process Recreation Specification (`REPRODUCIBILITY_SPEC.md`)

This document provides two complete specifications:
1. **Part A — Reproducing & Re-Parameterizing the STiMS Study:** Exact build requirements, CLI parameters, experiment sweeps, and programmatic figure/PDF rebuild steps.
2. **Part B — Recreating This Research & Publication Workflow on New Problems:** A reusable, parameterized blueprint for running an autonomous agent-assisted empirical study (FP64 oracle → unified GPU testbed → adversarial stress suite → literature-calibrated manuscript → independent automated peer review → public-safe packaging).

---

## Part A: Reproducing STiMS with Custom Parameters

### A.1 Prerequisites
- **OS & Hardware:** Windows 10/11 x64, Vulkan 1.3/1.4 GPU supporting `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` (tested on NVIDIA GeForce RTX 4090).
- **Build Toolchain:** Visual Studio 2022+ (MSVC C++20) and LunarG Vulkan SDK (providing `vulkan/vulkan.h` and SPIR-V `dxc.exe` via `$env:VULKAN_SDK`).
- **Python 3.10+:** `pip install numpy pillow pymupdf` (`pymupdf` is optional; standard TeX Live / MiKTeX + ACM `acmart` can compile `paper/stims_paper.tex` directly).

### A.2 Build & Self-Test
```powershell
# Compile all 18 HLSL compute shaders to SPIR-V, build build/out/stims_bench.exe,
# run the FP64 analytical oracle, and execute the headless Vulkan silicon self-test:
pwsh -NoProfile -ExecutionPolicy Bypass -File build.ps1 -Test
```

### A.3 Standalone Benchmark Binary (`build/out/stims_bench.exe`) Parameters

Every experiment can be re-run with custom scenes, resolutions, motion speeds, tessellation levels, roughnesses, or algorithm budgets:

| Flag | Default | Valid Values / Description |
| :--- | :--- | :--- |
| `--scene` | `glass_sphere` | `glass_sphere`, `curved_ring`, `oil_lamp`, `water_pool`, `curved_mv` |
| `--method` | `stims` | `ref_lt`, `pt`, `restir_pt`, `lt`, `sppm`, `sms`, `ssp_sms`, `restir_bdpt`, `stims`, `mv_bench` |
| `--width`, `--height` | `512`, `512` | Any positive integer resolution (e.g., `1280x720`, `1024x1024`, `3840x2160`) |
| `--frames` | `8` | Number of animated frames to simulate (final frame is output) |
| `--freeze-frame` | `-1` | Lock scene animation at a specific frame index (used for multi-frame reference accumulation) |
| `--photons` | `65536` | Forward light-tracing ray budget per frame (e.g., `16384`, `65536`, `262144`, `524288`) |
| `--spp` | `1` | Samples per pixel for unidirectional baselines (`pt`, `restir_pt`, `sms`, `ssp_sms`) |
| `--seed` | `1` | Base RNG seed (vary `1..N` for statistical unbiasedness sweeps) |
| `--tess` | `64` | Radial mesh tessellation segments (`12`, `24`, `48`, `96`) for coarse-mesh stress testing |
| `--rough` | `0.0` | GGX surface roughness $\alpha \in [0.0, 0.25]$ |
| `--anim` | `1.0` | Animation speed multiplier relative to 60 FPS (`0.0`, `0.5`, `1.0`, `2.0`, `4.0`) |
| `--ncorr` | `1` | Number of damped Levenberg–Marquardt Newton correctors (`1` or `2`) |
| `--taps` | `2` | Spatial Pairwise MIS neighbor tap count (`1`, `2`, `4`) |
| `--maxm` | `20` | Temporal reservoir confidence cap $M_{\max}$ |
| `--sppm-radius` | `0.035` | SPPM gather radius in meters (e.g., `0.025`, `0.045`) |
| `--no-ift` | *(off)* | Ablation: replace IFT tangent predictor with off-manifold direct Newton |
| `--no-inv` | *(off)* | Ablation: disable symmetric reverse-shift invertibility fold guard |
| `--no-temp` | *(off)* | Ablation: disable temporal reservoir reuse |
| `--no-spat` | *(off)* | Ablation: disable spatial reservoir reuse |
| `--caustics-only` | *(off)* | Omit direct diffuse illumination to isolate pure caustic transport |
| `--out-prefix` | `out/test` | Output prefix writing `<prefix>.json`, `<prefix>.png`, and `<prefix>.npy` |

#### Example Custom Runs
```powershell
# 1. Verify FP64 derivatives, Schur complement, in-plane frame rotation, and 256-trial 1D unbiasedness:
python tests/oracle/stims_fp64_oracle.py
python tests/oracle/stims_mc_unbiasedness_oracle.py

# 2. Run a custom coarse-mesh, high-velocity Brass Ring test (12 segments, 4x speed, 2 correctors):
.\build\out\stims_bench.exe --scene curved_ring --method stims --width 1024 --height 1024 `
  --frames 12 --tess 12 --anim 4.0 --ncorr 2 --taps 2 --caustics-only --out-prefix out/custom_ring

# 3. Re-run the full 6-experiment benchmark suite (writes experiments/results/exp*.json):
python experiments/run_experiments.py --exp all

# 4. Regenerate all charts, crops, strict-XML schematics, and the 16-page PDF directly from JSON logs:
python experiments/make_figures.py
python experiments/make_paper_diagrams.py
python paper/build_pdf.py
```

---

## Part B: Specification for Recreating This Autonomous Research Process

To run an equivalent independent, unbiased empirical study on a **different algorithm, domain, or parameter space**, instantiate the following 8-stage pipeline with the parameter block below.

### B.1 Study Parameter Block (Edit to Recreate on a New Topic)

```yaml
study:
  topic_name: "<Method Name & Acronym>"
  research_question: "<Specific falsifiable claim to prove, refine, bound, or disprove>"
  coauthors:
    human: "<Alias / Name>"
    agent: "<Model & Agent Role, e.g. Gemini 4 Neon-High (Agent Researcher)>"
  hypotheses:
    - id: H1
      claim: "<Mathematical soundness / unbiasedness criterion>"
      failure_condition: "<Exact statistical rejection threshold, e.g. |z| > 3 or bias > 1%>"
    - id: H2
      claim: "<Primary quality/efficiency gain vs. named SOTA baselines>"
      failure_condition: "<Concrete metric/scene regime where baseline wins>"
    - id: H3
      claim: "<Adversarial stress boundary 1 (e.g., coarse geometry / high motion)>"
    - id: H4
      claim: "<Secondary application or unified operator claim>"
    - id: H5
      claim: "<Target hardware runtime budget (e.g., < 2 ms at 4K)>"
  baselines:
    - "<Converged reference estimator>"
    - "<3-7 contemporary peer-reviewed baselines implemented in the same testbed>"
  adversarial_scenes:
    - "<Hero/favorable case>"
    - "<Singularity/edge case designed to expose bias or fireflies>"
    - "<Structural failure case designed to break core assumptions>"
  publication_target:
    format: ["PDF", "LaTeX (acmart)", "Markdown"]
    venue_style_calibration: "<3-5 recent peer-reviewed papers from SIGGRAPH/TOG/EGSR/HPG>"
    code_license: "MIT"
    paper_license: "CC-BY-4.0"
    automated_peer_review: true
    privacy_scrub: true
```

### B.2 Mandatory 8-Stage Execution Protocol

1. **Stage 0 — Charter & Falsifiable Pre-Registration (`AGENTS.md`, `RESEARCH_LOG.md`):**
   - Write explicit hypotheses and failure conditions *before* writing code. Commit to reporting negative and bounded results as first-class outcomes.
2. **Stage 1 — Double-Precision Mathematical Oracle (`tests/oracle/`):**
   - Implement every analytical derivative, Jacobian, integrator weight, and shift mapping in FP64.
   - Gate progress on: finite-difference relative error $< 10^{-8}$, linear-solver agreement $< 10^{-14}$, and a small-scale Monte Carlo $z$-test ($|z| < 2$). Fix any mathematical bugs discovered here (e.g., omitted in-plane tangent-frame rotation on glossy surfaces) before touching GPU shaders.
3. **Stage 2 — Unified Headless GPU Testbed & Baseline Fairness Audit (`src/`):**
   - Implement the proposed method and *all* baselines inside a single shared testbed (identical geometry, BVH/TLAS, BRDFs, RNGs, hardware timestamp queries, zero `NaN`/`Inf` counters).
   - Actively audit every baseline for unfair bottlenecks (e.g., hash caps, MIS normalization bugs, reference parity) and log every fix transparently.
4. **Stage 3 — Automated Parameterized Benchmark Suite (`experiments/run_experiments.py`):**
   - Execute statistical unbiasedness sweeps ($N \ge 32$ seeds), equal-time comparisons ($K \ge 6$ runs with 95% CI), adversarial sweeps (geometry coarseness, velocity, density), component ablations, temporal curves, and resolution scaling.
   - Log all raw metrics and `nvidia-smi` GPU telemetry to structured JSON files (`experiments/results/*.json`). Never hand-transcribe numbers.
5. **Stage 4 — Programmatic Figures & First-Draft Paper:**
   - Generate all plots, 1:1 native crops, error heatmaps, and tables directly from the logged JSONs and raw `.npy` frames.
   - Draft the complete paper (`stims_paper.tex`, `stims_paper.md`, `stims_paper.pdf`) reporting both confirmed wins and refuted/bounded regimes.
6. **Stage 5 — Literature Style & Bias Calibration (Second Draft):**
   - Read 3–5 recent peer-reviewed papers from the target venue (plaintext-extracted to avoid context bloat) and audit the first draft on four axes: (i) jargon discipline, (ii) digestibility (Page-1 teaser, conceptual 2×2 Old-vs.-Ours schematic, Algorithm box before equations), (iii) absence of both hype and performative-honesty bias, and (iv) narrative clarity and arithmetic/apples-to-apples table consistency.
   - Verify all vector diagrams with a strict XML parser (`xml.etree.ElementTree.parse`) so they render cleanly in browsers and PDF engines alike.
7. **Stage 6 — Independent Automated Peer Review (`paper/PEER_REVIEW.md`):**
   - Launch a separate, read-only reviewer agent with fresh context to audit the manuscript against the raw JSON logs, FP64 oracle, and GPU shaders.
   - Address every substantive technical, statistical, or fairness issue raised, and archive the full review + author response transparently (explicitly noting that automated review does not substitute for formal human peer review).
8. **Stage 7 — Public-Repository Packaging & Privacy Scrub:**
   - Add dual licenses (`LICENSE`, `LICENSE-PAPER`), `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `README.md`, and `REPRODUCIBILITY_SPEC.md`.
   - Ensure build scripts discover external SDKs via standard environment variables (`VULKAN_SDK`, `PATH`) with zero vendored proprietary binaries.
   - Run an automated regex scan across all text files, JSON logs, and PDF metadata for usernames, hostnames, emails, absolute local paths, or unrelated project names.
   - Export or squash into a clean single-commit orphan history authored strictly under the public alias before publishing.
