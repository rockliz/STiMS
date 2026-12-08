# STiMS — Living Research Log

## NOW
- **Date:** 2026-12-08
- **Phase:** **PUBLIC RELEASE READY — Post-Peer-Review Revisions Applied, Idle-RTX 4090 Benchmarks Re-Run, 16-Page PDF/LaTeX/Markdown Suite Verified.**
- **Deliverables:**
  - **Publication PDF (16 pp., 18 bookmarks):** `paper/stims_paper.pdf` (built via `paper/build_pdf.py` directly from `experiments/results/*.json`)
  - **LaTeX Paper (`acmart`):** `paper/stims_paper.tex` + `paper/references.bib`
  - **Markdown Companion Paper:** `paper/stims_paper.md`
  - **Automated Peer Review & Author Response Archive:** `paper/PEER_REVIEW.md` (independent read-only Gemini 4 Neon-High reviewer audit + verbatim point-by-point fixes; explicitly not formal human peer review)
  - **Reproducibility Specification:** `REPRODUCIBILITY_SPEC.md`
  - **Programmatically Generated Figures (all SVGs strict-XML verified):** `figures/fig_teaser.png`, `figures/fig_overview.svg` (physically exact 2×2 Old-vs.-Ours schematic), `figures/fig1_strip_{glass_sphere,curved_ring,oil_lamp,water_pool}.png`, `figures/fig2_unbiasedness_conv.svg`, `figures/fig4a_coarse_mesh.svg`, `figures/fig4b_velocity_cliff.svg`, `figures/fig5_temporal_{glass_sphere,curved_ring,water_pool}.svg`, `figures/fig6_curved_mv.svg`, `figures/fig6_mv_visual.png`
  - **Raw Verified Experiment Logs (Idle RTX 4090, 0–13% background GPU load):** `experiments/results/exp{1..6}_*.json`
  - **FP64 Oracle Suite:** `tests/oracle/stims_fp64_oracle.py`, `tests/oracle/stims_mc_unbiasedness_oracle.py` (all tests passed, `<1.17e-9` Jacobian error)
  - **Standalone Headless Vulkan 1.4 Testbed:** `src/core/`, `src/scenes/`, `src/shaders/` (18 HLSL shaders, `0` NaNs/Infs)

---

## Final Hypothesis Verdicts (Idle RTX 4090 Silicon + FP64 Oracles)

| Hypothesis | Verdict | Verified Key Evidence (Post-Peer-Review Idle GPU) |
| :--- | :--- | :--- |
| **H1 (Unbiasedness)** | **Partially Confirmed (FP64 Exact; FP32 Near-Unbiased)** | FP64 256-trial oracle: `z = +0.33` (`+0.42%`). RTX 4090 Exp 1 (`N=32`, fixed moving-camera `prevCam` temporal shift): symmetric invertibility cuts fold/cusp bias by `4.3×` (`-5.04% → -1.16%`, `z = -2.21` on `glass_sphere`) and `5.9×` (`-4.77% → +0.81%`, `z = +4.06` on `curved_ring`) and tracks $O(1/\sqrt{N})$, while FP32 Newton tolerances (`5e-4`) + `|det J_u| < 1e-7` guards leave a `0.81%–2.37%` whole-image residual (`-2.37%` on `oil_lamp`). |
| **H2 (Continuation vs. Reconnection & Direct Newton)** | **Confirmed (with Fold-Firefly & Multi-Branch Caveats)** | Exp 2 (`curved_ring`, `1024×1024`, independent ROI mask): STiMS 2-corr. (`16.47 dB`, `E_rat=1.007`, `RelMSE 0.362`, `1.74 ms`) beats fixed ReSTIR BDPT reconnection (`6.41 dB`, `E_rat=0.820`, `RelMSE 3.293`, `1.44 ms`) by **`+10.1 dB`** (`9.1×` lower RelMSE) and `524K` LT by `+6.3 dB` without SPPM's cusp blur. Exp 3B (`4×` speed): IFT holds `88.3%` temporal InvOK (`RelMSE 0.260`, `16.58 dB`) vs. Direct Newton collapse to `15.6%` (`RelMSE 1.235`, `4.8×` worse). Caveats: on `glass_sphere`, fold fireflies raise STiMS linear HDR RMSE (`0.864`) above `524K` LT (`0.140`) and fixed ReSTIR BDPT (`0.390`) despite higher sRGB PSNR (`24.55` vs `23.64` / `18.87 dB`); on `water_pool`, STiMS (`0.436` RMSE, `E_rat=0.994`) beats spatial-only ReSTIR BDPT (`0.746` RMSE, `E_rat=0.992`) but loses decisively to SPPM (`0.040` RMSE, `0.70 ms`) and tile-stratified SSP-SMS+ReSTIR (`0.105` RMSE, `2.89 ms`), though Exp 3C confirms STiMS scales cleanly at $O(1/\sqrt{N_p})$ (`0.446 → 0.226 → 0.114` from 16K to 262K photons). |
| **H3 (Coarse Game-Mesh Robustness)** | **Confirmed (with 2 Correctors)** | Exp 3A (`12`-sided `curved_ring`): `ncorr=1` drops to `64.2%` spatial InvOK (`RelMSE 0.783`, `11.85 dB`), while `ncorr=2` restores `81.1%` (`RelMSE 0.431`, `-45%`, `14.30 dB`) at nearly identical runtime (`0.47` vs `0.48 ms`). `oil_lamp` stays `≥96.7%` (`98.9%` with 2 correctors) down to 12 segments. |
| **H4 (Zero-Extra-Ray Curved MVs)** | **Decisively Confirmed (Strengthened by Exact Frame Rotation)** | Exp 6 (`1280×720`, orbiting cam + static sphere + rotating hyperbolic torus, exact $SE(3)$ rigid-frame conjugation + exact GPU in-plane tangent-frame rotation): STiMS $2\times 2$ IFT holds **`0.032–0.034 px` median and `0.12–0.13 px` P95** across the entire roughness sweep $\alpha \in [0.00, 0.25]$ at **0 extra rays** (`6.4×` P95 improvement at $\alpha=0.25$ over parallel-transport GPU approximation), beating rigid-frame-aligned Zeng et al. 2021 (`0.953 → 0.880 px`) by **`28.0×`** ($\alpha=0$) and **`27.5×`** ($\alpha=0.25$), Primary (`2.124 → 2.084 px`) by `62.5×`, and microfacet Planar Virtual (`9.181 → 9.315 px`) by `270×`. Matches 10-iteration Newton GT warp PSNR (`20.78` vs `20.80 dB` at $\alpha=0$; hits identical GGX noise floor `16.92 → 12.17 dB` for glossy $\alpha$). |
| **H5 (Sub-ms 4K Feasibility)** | **Refuted (Uncompacted Full-Screen)** | Exp 4B (idle RTX 4090, `0–13%` utilization): full-screen uncompacted STiMS takes **`12.48 ms`** (`curved_ring`), **`15.61 ms`** (`oil_lamp`), and **`18.36 ms`** (`glass_sphere`) at 4K (`3840×2160`). Pairwise MIS + symmetric invertibility executes `4–8` manifold shifts per active pixel (`cs_stims_spat` = `51–64%` of total time). Reaching `< 2 ms` at 4K requires indirect active-receiver tile compaction. |

---

## Notable Technical Discoveries & Post-Peer-Review Revisions
1. **Exact GPU In-Plane Tangent-Frame Rotation (`src/shaders/manifold.hlsli`):** Omitting the in-plane frame-rotation (spin-connection) term $\tau_u = \mathbf{t}\cdot\partial\mathbf{s}/\partial u$ on rough glossy microfacets ($\mathbf{h}^* \neq \mathbf{0}$) caused a `2.02%` FP64 Jacobian bias and `0.77 px` GPU P95 drift at $\alpha=0.25$. Activating exact `MakeOnb` in-plane frame rotation on GPU flattened glossy MV error to **`0.032–0.034 px` median / `0.12–0.13 px` P95** across all $\alpha \in [0, 0.25]$.
2. **Exact $SE(3)$ Conjugation for Rotating Reflector MVs (`src/shaders/mv_bench.hlsl`):** Replacing a pure-translation endpoint delta with exact $\mathbf{M}_k(t)\mathbf{M}_k(t-1)^{-1}$ conjugation eliminated a `2.64 px` rigid-rotation residual on the spinning torus (`3.94 px → 0.13 px` P95).
3. **Caster-Masked Opaque BLAS Snapping (`src/shaders/manifold.hlsli`):** Assigning specular casters TLAS mask `0x02` + `RAY_FLAG_FORCE_OPAQUE` eliminated software candidate-loop VGPR bloat, speeding up `cs_stims_spat` by `>3×`.
4. **Peer-Review Shader & Baseline Fairness Fixes (`paper/PEER_REVIEW.md`):**
   - Fixed `cs_stims_temp` moving-camera temporal shifts via `EvalPrevSubpixelReceiver` (`oil_lamp` bias `-3.39% → -2.37%`) and added damped Levenberg–Marquardt fallback to `Solve4x4Schur`.
   - Fixed `cs_bdpt_temp` backward canonical Pairwise MIS (`TryReconnectCausticBack`), restoring ReSTIR BDPT flux from `0.460 → 0.997` (`glass_sphere`), `0.133 → 0.819` (`curved_ring`), and `0.248 → 0.783` (`oil_lamp`).
   - Upgraded `SMS` cap `16 → 64`, wired `cs_ssp_sms` to genuine $8\times 8$ screen-tile angular sector stratification (`g_frame.sspTileDim`) with fixed canonical MIS in `cs_ssp_reuse`, and fixed double-division in `cs_restir_pt_reuse`.
   - Fixed `Planar Virtual` to reflect across the sampled microfacet normal `hPrev` (removing artificial `>100 px` glossy blowup) and rotated Zeng et al. (2021)'s direction into frame $t-1$'s rigid reflector frame (`1.047 → 0.953 px`).
   - Added independent-seed ROI masks + 134M-photon `oil_lamp` reference, counterbalanced interleaved `ABBA/BAAB` timing blocks (`n=6` Exp 2, `n=3` Exp 4A), and exact median-run stage breakdowns in Exp 4B.
   - Re-ran `water_pool` seed-budget scaling (Exp 3C) on the fixed codebase, correcting a stale-log artifact and confirming clean $O(1/\sqrt{N_p})$ convergence (`0.446 → 0.226 → 0.114`) while confirming STiMS still trails SPPM (`4.2×` higher error).
