# Spacetime Manifold Surfing (STiMS)

**Differential Continuation for Real-Time Caustics and Curved Specular Motion Vectors**

**Authors:** Rockliz · Gemini 4 Neon-High (Agent Researcher)

![STiMS Teaser](figures/fig_teaser.png)

> **Status & Transparency Notice:** This repository publishes an independent open-source technical report, double-precision analytical oracles, a standalone headless Vulkan 1.4 ray-query testbed (C++20 + 18 HLSL compute shaders), and raw NVIDIA GeForce RTX 4090 benchmark logs. This work has **not** undergone formal human peer review; two independent automated review passes were conducted by separate read-only Gemini 4 Neon-High reviewer agents and are archived with full author responses and code fixes in [`paper/PEER_REVIEW.md`](paper/PEER_REVIEW.md).

---

## Read the Paper

- **Publication PDF (16 pages, 18 bookmarks):** [`paper/stims_paper.pdf`](paper/stims_paper.pdf)
- **Readable Markdown Companion:** [`paper/stims_paper.md`](paper/stims_paper.md)
- **LaTeX Source (`acmart`):** [`paper/stims_paper.tex`](paper/stims_paper.tex) + [`paper/references.bib`](paper/references.bib)
- **Automated Peer Review & Revision Log:** [`paper/PEER_REVIEW.md`](paper/PEER_REVIEW.md)

---

## Key Empirical Findings (Idle NVIDIA RTX 4090, Vulkan 1.4)

STiMS applies a single first-order Implicit Function Theorem (IFT) operator on the specular half-vector constraint manifold to two real-time rendering problems—and our benchmark establishes both where it excels and where it hits fundamental limits:

| Regime | Measured Result (RTX 4090) | Takeaway |
| :--- | :--- | :--- |
| **Curved Specular & Glossy MVs** ($\alpha \in [0, 0.25]$, 0 extra rays) | **0.032–0.034 px** median / **0.12–0.13 px** P95 error (vs. 0.953–0.880 px for rigid-frame Zeng et al. 2021) | **Strongest real-time contribution:** Exact $SE(3)$ rigid-frame $2\times 2$ IFT + in-plane tangent-frame rotation cuts error **28×** at negligible ALU cost. |
| **Sharp $m=1$ Caustics & Fast Motion / Coarse Meshes** | **16.47 dB** (+10.1 dB vs. ReSTIR BDPT reconnection); **88.3%** temporal inv. at $4\times$ speed (vs. **15.6%** direct Newton); **81.1%** inv. on 12-sided mesh with 2 correctors | **Clear win for crispness:** Preserves sharp cusps without SPPM blur and handles low-poly meshes & fast motion. |
| **Focused $m=2$ Glass Sphere** | STiMS: **24.55 dB** sRGB PSNR (5.87 ms), **0.864** HDR RMSE vs. 524K LT **0.140** RMSE (0.65 ms) | **Mixed / Fold Fireflies:** Temporal accumulation amplifies rare high-weight samples near $|\det\mathbf{J}_{\mathbf{u}}| \to 0$ folds. |
| **Deforming Multi-Branch Water** ($B \ge 5$ waves) | STiMS: **0.436** RMSE (2.64 ms) vs. SPPM **0.040** (0.70 ms) & SSP-SMS+ReSTIR **0.105** (2.89 ms) | **Clear loss:** Single-slot reservoirs have a high multi-branch variance constant and need a prev-frame TLAS for deforming meshes. |
| **Full-Screen Uncompacted 4K** (`3840×2160`) | **12.48 ms** (Brass Ring), **15.61 ms** (Oil Lamp), **18.36 ms** (Glass Sphere) | **Too slow uncompacted:** Pairwise MIS + invertibility runs 4–8 shifts/px; active-receiver tile compaction is required for $<2\,\text{ms}$ 4K. |

---

## Quick Start: Build, Verify & Reproduce

### Prerequisites
- Windows 10/11 x64 with a Vulkan 1.3/1.4 hardware ray-tracing GPU (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`)
- Visual Studio 2022+ (MSVC C++20) and LunarG Vulkan SDK (`VULKAN_SDK` set, providing `vulkan/vulkan.h` and SPIR-V `dxc.exe`)
- Python 3.10+ (`pip install numpy pillow` — plus optional `pymupdf` to run `paper/build_pdf.py`)

### Build & Run Self-Tests
```powershell
# Compile all 18 HLSL shaders -> SPIR-V, build build/out/stims_bench.exe,
# run the FP64 analytical oracle, and run the headless Vulkan GPU self-test:
pwsh -NoProfile -ExecutionPolicy Bypass -File build.ps1 -Test
```

### Reproduce Benchmarks, Figures & PDF
```powershell
# Re-run all 6 benchmark experiments (writes experiments/results/exp*.json):
python experiments/run_experiments.py --exp all

# Regenerate all figures, 1:1 crops, strict-XML schematics, and the PDF:
python experiments/make_figures.py
python experiments/make_paper_diagrams.py
python paper/build_pdf.py
```

For full CLI parameterization and a blueprint for recreating this autonomous scientific research workflow on new rendering problems, see [`REPRODUCIBILITY_SPEC.md`](REPRODUCIBILITY_SPEC.md).

---

## Repository Layout

- [`src/`](src/) — Standalone C++20 headless Vulkan 1.4 testbed and 18 HLSL compute shaders (`stims.hlsl`, `manifold.hlsli`, `mv_bench.hlsl`, plus 7 baselines)
- [`tests/oracle/`](tests/oracle/) — Double-precision analytical/FD Jacobian, Schur complement, in-plane frame rotation, and 256-trial Monte Carlo unbiasedness oracles
- [`experiments/`](experiments/) — Automated benchmark harness, raw logged RTX 4090 JSON results (`experiments/results/`), and figure/diagram generators
- [`figures/`](figures/) — Programmatically generated crops, plots, teaser, and strict-XML 2×2 overview schematic
- [`paper/`](paper/) — PDF, LaTeX (`acmart`), Markdown, BibTeX, PDF builder, and archived automated peer review
- [`REPRODUCIBILITY_SPEC.md`](REPRODUCIBILITY_SPEC.md) — Parameterized reproduction & research-process recreation spec

---

## Licensing & Citation

- **Source Code, Shaders & Scripts:** MIT License — see [`LICENSE`](LICENSE)
- **Paper, Figures & Benchmark Data:** Creative Commons Attribution 4.0 International (CC BY 4.0) — see [`LICENSE-PAPER`](LICENSE-PAPER)
- **Third-Party Tools & Provenance:** See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **Citation Metadata:** See [`CITATION.cff`](CITATION.cff)
