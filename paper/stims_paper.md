# Spacetime Manifold Surfing: Differential Continuation for Real-Time Caustics and Curved Specular Motion Vectors

**Rockliz** (`rockliz@protonmail.com`) · **Gemini 4 Neon-High (Agent Researcher)** — *Independent Open-Source Study · Vulkan 1.4 / NVIDIA GeForce RTX 4090*

![Figure 1: Teaser](../figures/fig_teaser.png)
*Figure 1. Spacetime Manifold Surfing (STiMS) applies a single first-order differential operator on the specular half-vector manifold to two real-time rendering problems. (a) On the Brass Ring under an orbiting light (1024×1024, 1:1 crop and 4× sRGB error heatmap), sliding specular vertices along the manifold preserves the sharp cardioid cusp without photon-mapping blur and recovers caustic sharpness missed by zeroth-order reconnection. (b) For curved reflections (1280×720, orbiting camera viewing a static sphere and rotating hyperbolic torus), the exact same 2×2 operator predicts anisotropic virtual-image motion vectors at zero extra ray cost, lowering median optical flow error from 0.953 px (rigid-frame-aligned spherical mean-curvature approximation [Zeng et al. 2021]) to 0.034 px.*

---

## Abstract

Real-time ray tracing still struggles with two geometrically coupled specular transport problems: dynamic caustics through curved refractive or reflective surfaces, and temporally coherent reflections on moving curved geometry. Standard spatiotemporal reuse treats paths as piecewise static—pinning intermediate vertices in world space or tracking primary-surface motion—which violates the law of reflection or refraction as soon as a curved surface or endpoint moves.

We study **Spacetime Manifold Surfing (STiMS)**, a first-order approach that tracks specular paths continuously across pixels and frames via the Implicit Function Theorem on the half-vector constraint manifold. Seeded by sparse forward light rays to avoid randomized manifold searches, STiMS predicts each shifted reflection or refraction vertex along the local tangent plane, snaps back onto arbitrary triangle meshes with a single masked hardware ray query, refines with one or two Newton iterations, and checks symmetric invertibility to reject caustic fold crossings. Applied to primary specular and glossy reflections with exact in-plane tangent-frame rotation derivatives, the same 2×2 derivative yields anisotropic curved-surface motion vectors at zero extra ray cost.

We evaluate STiMS against seven real-time baselines in a unified Vulkan 1.4 testbed on an idle NVIDIA RTX 4090, including stress tests chosen to probe its geometric assumptions. For curved reflection motion vectors, the rigid-frame 2×2 predictor reduces median optical flow error to 0.034 px (28.0× lower than a rigid-frame-aligned spherical mean-curvature approximation) and holds 0.032 px median / 0.12 px 95th-percentile error across GGX roughness $\alpha \in [0, 0.25]$. For single-bounce moving caustics, differential continuation outperforms zeroth-order reconnection by +10.1 dB without photon-mapping blur and remains stable on coarse 12-sided meshes and 4× animation speeds. At the same time, our evaluation establishes clear practical limits: uncompacted full-screen 4K resampling takes 12.5–18.4 ms, multi-branch rippling water caustics remain far faster and cleaner with photon mapping or tile-stratified manifold sampling, and temporal accumulation amplifies rare high-weight samples near double-refraction fold singularities. We conclude with a practical guide outlining where differential continuation is effective and where alternative integrators remain preferable.

**Keywords:** real-time ray tracing, caustics, specular manifold sampling, reservoir resampling, curved reflection motion vectors

---

## 1. Introduction

Hardware ray tracing and spatiotemporal reservoir resampling (ReSTIR) [Bitterli et al. 2020; Ouyang et al. 2021; Lin et al. 2022] have made interactive path tracing practical for diffuse and moderately glossy global illumination. However, two closely related specular phenomena remain difficult at 60 FPS budgets: dynamic refractive and reflective caustics, and temporally stable reflections on curved moving surfaces.

Both difficulties stem from the same geometric limitation. Conventional spatiotemporal reuse is *zeroth-order in path space*. Standard motion vectors track primary-surface points, implicitly assuming reflected radiance is attached to the surface; on curved mirrors and glossy metals, the reflected virtual image instead slides across the surface at depths governed by local principal curvatures, causing severe temporal smearing or ghosting [Zeng et al. 2021]. Likewise, Generalized Resampled Importance Sampling (GRIS) [Lin et al. 2022] typically shifts paths between neighboring pixels or frames by pinning an intermediate vertex in world space (a *reconnection shift*). When that vertex lies on a curved or moving specular surface, holding it fixed breaks Snell's law or the law of reflection, collapsing the specular BSDF and preventing reuse.

Offline renderers resolve specular chains through Manifold Exploration [Jakob and Marschner 2012], Manifold Next Event Estimation (MNEE) [Hanika et al. 2015], and Specular Manifold Sampling (SMS) [Zeltner et al. 2020], which locate valid paths via Newton walks on the half-vector constraint manifold. More recently, ReSTIR BDPT [Hedstrom et al. 2025] combined bidirectional path tracing with caustic reservoirs, and SSP-SMS+ReSTIR [Hong et al. 2025] accelerated SMS with tile-based sample-space partitioning and spatiotemporal resampling. Yet neither directly exploits the smooth local differential structure of the specular manifold across small screen-space and frame-to-frame perturbations.

In this paper, we formulate and evaluate **Spacetime Manifold Surfing (STiMS)**, which replaces zeroth-order vertex pinning and blind Newton restarts with first-order predictor-corrector continuation grounded in the Implicit Function Theorem (IFT). We use the term *spacetime manifold surfing* as geometric shorthand for two concrete properties of this operator: it treats screen-space pixel shifts and frame-to-frame motion uniformly as parameter perturbations along one joint spatiotemporal constraint manifold, and it slides existing specular vertices smoothly along that manifold rather than restarting searches from scratch. Once a sparse forward light ray discovers a valid caustic path, neighboring pixels and subsequent frames already lie inside the local quadratic convergence basin of that branch. Our main contributions are:

- **Zero-Extra-Ray Anisotropic & Glossy Curved Reflection Motion Vectors (Sec. 3.5):** Bridging offline temporal manifold exploration [Zimmer et al. 2015] and real-time scalar thin-lens proxies [Hirvonen et al. 2019; Zeng et al. 2021], we collapse rigid-body curved reflection tracking into a single zero-extra-ray 2×2 IFT solve in the reflector's $SE(3)$ frame with exact in-plane tangent-frame rotation derivatives, holding 0.032–0.034 px median (0.12–0.13 px 95th-percentile) optical flow error across roughness $\alpha \in [0, 0.25]$.
- **GPU Design-Space Study of Manifold Continuation in GRIS (Sec. 3.2–3.4):** Adapting classical specular path perturbation [Chen and Arvo 2000] and manifold exploration [Jakob and Marschner 2012] into Vulkan 1.4 ray-query GRIS [Lin et al. 2022], we pair forward caustic-reservoir seeding [Kern et al. 2024; Hedstrom et al. 2025] with a closed-form 2×2 / 4×4 Schur-complement IFT predictor, caster-masked hardware-opaque ray snapping, 1–2 damped Newton correctors, and symmetric invertibility guards, and quantify the 2.02% Jacobian / 6.4× glossy MV error caused when GPU shaders omit the in-plane tangent-frame rotation (spin-connection) derivative.
- **Systematic Empirical Characterization of Practical Limits (Sec. 5–6):** A controlled, uncontended Vulkan 1.4 comparison against seven baselines across five animated scenes, documenting both where differential continuation excels and four concrete failure mechanisms—multi-branch reservoir variance, fold-singularity firefly amplification, Pairwise MIS shift multiplication at 4K, and single-precision tolerance residuals—that bound real-time manifold resampling in practice.

---

## 2. Background and Related Work

### 2.1 Specular Manifold Transport
A path connecting a diffuse receiver and a light source through one or more smooth specular vertices must satisfy reflection or refraction constraints at every intermediate bounce. Chen and Arvo [2000] derived closed-form first- and second-order Implicit Function Theorem perturbations for moving specular reflections on curved surfaces. Jakob and Marschner [2012] generalized these constraints to half-vector tangent planes with block-tridiagonal Jacobians, meshless ray-shooting projection onto arbitrary triangle meshes, Newton-Raphson walks, and reversibility checks inside Markov Chain Monte Carlo rendering (with full shading-frame differentiation for glossy microfacets further studied in [Kaplanyan et al. 2014; Zeltner et al. 2020]). Hanika et al. [2015] adapted manifold walks to unidirectional path tracing as MNEE, which is fast but biased whenever multiple valid paths connect the same endpoints: on a solid dielectric sphere, spherical aberration creates a three-branch interior bounded by a circular caustic fold where single-seed MNEE misses over 60% of caustic energy. Zeltner et al. [2020] removed this bias in Specular Manifold Sampling (SMS) by seeding Newton walks randomly and estimating inverse probability via repeated Bernoulli trials. At SIGGRAPH Asia 2025, Hong et al. [2025] reduced SMS's search cost through tile-based Sample Space Partitioning (SSP-SMS) combined with spatiotemporal ReSTIR resampling.

### 2.2 Bidirectional, Photon-Based, and Resampled Caustics
Bidirectional path tracing [Veach 1997] and forward Light Tracing discover caustic chains naturally and without bias, but converge slowly when photons are sparse. Stochastic Progressive Photon Mapping (SPPM) [Hachisuka and Jensen 2009] gathers nearby photons within a spatial radius, trading high variance for localized kernel blur; despite its bias, SPPM remains a strong equal-time baseline for dense caustics. Reservoir resampling [Bitterli et al. 2020; Ouyang et al. 2021] was unified by Lin et al. [2022] under GRIS, which proves that shifting paths across pixels or frames via any bijective mapping $T_{a\to b}$ with exact Jacobian determinant and symmetric invertibility preserves unbiasedness (building on spatial and temporal half-vector manifold shifts from gradient-domain rendering [Kettunen et al. 2015; Manzi et al. 2016]). Seeding per-pixel caustic reservoirs from forward light subpaths or photons was introduced in ReSTIR FG [Kern et al. 2024] and ReSTIR BDPT [Hedstrom et al. 2025]. Our caustic study adapts Jakob and Marschner's manifold-exploration shift directly into Vulkan ray-query GRIS with forward caustic-reservoir seeding, evaluating its real-time GPU trade-offs against zeroth-order reconnection, photon mapping, and partitioned SMS. Complementary work on compatibility-guided neighbor selection [Junkins et al. 2026] addresses sample reuse across geometric discontinuities.

### 2.3 Curved-Surface Reflection Motion Vectors
Temporal anti-aliasing and neural denoisers rely on accurate screen-space motion vectors to reproject shading across frames. Primary-surface motion vectors track the reflector geometry rather than the reflected virtual image, smearing specular highlights, while planar virtual reflection formulas assume zero curvature. In offline animation filtering, Zimmer et al. [2015] introduced path-space motion estimation for curved specular and glossy reflections using multi-ray temporal Manifold Exploration walks across frames. For zero-extra-ray real-time rendering, Hirvonen et al. [2019] introduced a local curvature thin-lens virtual-depth proxy, which Zeng et al. [2021] extended for glossy reflections. Because a scalar mean curvature cannot distinguish principal curvature directions on saddle-shaped (hyperbolic) surfaces or grazing viewing angles, STiMS bridges Zimmer et al. [2015] and Hirvonen/Zeng [2019, 2021] by collapsing rigid-body temporal manifold continuation into a single zero-extra-ray 2×2 anisotropic $SE(3)$ solve across roughness $\alpha \in [0, 0.25]$.

---

## 3. Spacetime Manifold Surfing

### 3.1 Overview
Figure 2 illustrates the geometric principle behind STiMS. Suppose pixel $a$ holds a valid specular path from receiver $\mathbf{x}_{0,a}$ through specular vertex $\mathbf{x}_{1,a}$ to light point $\mathbf{x}_2$. When shifting this path to a neighboring pixel or new frame with perturbed endpoints $\Delta\mathbf{q}$, pinning $\mathbf{x}_{1,a}$ in place violates Snell's law or the law of reflection. Instead, STiMS treats the specular constraint $C(\mathbf{u}; \mathbf{q}) = \mathbf{0}$ as an implicit surface in spacetime and takes a first-order tangent step $\Delta\mathbf{u}_{\text{IFT}}$ predicted by the Implicit Function Theorem.

![Figure 2: Method Overview](../figures/fig_overview.svg)
*Figure 2. Comparison of existing zeroth-order baselines (left column) against our first-order manifold continuation (right column). (a) Pinning a caustic vertex $\mathbf{x}_{1,a}$ during a reconnection shift violates the law of reflection or Snell's law ($\theta_i \neq \theta_r$), collapsing the specular BSDF to zero. (b) STiMS slides $\mathbf{x}_1$ via an IFT tangent step $\Delta\mathbf{u}$, snaps back onto the triangle mesh with a single masked hardware ray query, refines with 1–2 Newton steps onto a valid path ($\theta_i = \theta_r$), and verifies symmetric invertibility to guard caustic folds. (c) For moving curved reflections, reprojecting the static surface hit $\mathbf{x}_1(t)$ causes the previous-frame reflected ray to miss $\mathbf{x}_2$, smearing highlights. (d) Applying the exact same 2×2 IFT solve in the reflector's rigid frame predicts the sliding reflection point $\mathbf{x}_1'(t-1)$ at zero extra ray cost, tracking $\mathbf{x}_2$ accurately.*

To operate directly on standard triangulated game assets without precomputed half-edge adjacency tables, STiMS projects the tangent-predicted point back onto the mesh using a single hardware-opaque ray query masked exclusively to specular casters. One or two damped Newton iterations then pull the vertex onto the exact constraint manifold, followed by a reverse shift from target back to source to verify bijectivity across caustic folds. For primary specular reflections (Fig. 2c–d), no search, snap, or reverse check is required: a single 2×2 linear solve in the reflector's local rigid frame predicts the previous-frame reflection point directly.

**Algorithm 1: First-Order Manifold Continuation Shift $T_{a\to b}$**
1. **Predict:** Evaluate on-manifold Jacobians $\mathbf{J}_{\mathbf{u}}, \partial C/\partial\mathbf{q}$ at source; solve $\Delta\mathbf{u}_{\text{IFT}} = -\mathbf{J}_{\mathbf{u}}^{-1}(\partial C/\partial\mathbf{q})\Delta\mathbf{q}$.
2. **Snap:** Displace each specular vertex along its tangent frame and snap to the mesh via one caster-masked opaque hardware ray query.
3. **Correct:** For $k = 1 \dots n_{\text{corr}} \in \{1,2\}$, evaluate $C(\mathbf{u};\mathbf{q}_b)$, take a damped Levenberg–Marquardt Newton step, and re-snap to the mesh.
4. **Validate:** Reject if $\|C\| > 5\times 10^{-4}$, $|\det \mathbf{J}_{\mathbf{u}}| < 10^{-7}$, or any path segment is occluded.
5. **Fold Guard:** Execute reverse shift $T_{b\to a}$ from the converged target path; reject if $\|T_{b\to a}(\mathbf{x}_b) - \mathbf{x}_a\| > \epsilon_{\text{inv}}$.

### 3.2 Half-Vector Constraint and Exact Surface Derivatives
For $m \in \{1, 2\}$ specular or glossy vertices $\mathbf{x}_i(\mathbf{u}_i)$ with local orthonormal tangent frames $(\mathbf{s}_i, \mathbf{t}_i, \mathbf{n}_i)$ and local microfacet target half-vector projections $\mathbf{h}_i^* = (h_{i,x}^*, h_{i,y}^*)^T$ ($\mathbf{h}_i^* = \mathbf{0}$ for ideal delta surfaces):

$$\tilde{\mathbf{h}}_i = \eta_{i,-}\omega_{i,-} + \eta_{i,+}\omega_{i,+}, \qquad \mathbf{h}_i = \frac{\sigma_i}{\|\tilde{\mathbf{h}}_i\|}\tilde{\mathbf{h}}_i, \qquad C_i(\mathbf{u}; \mathbf{q}) = \begin{bmatrix} \mathbf{s}_i \cdot \mathbf{h}_i - h_{i,x}^* \\ \mathbf{t}_i \cdot \mathbf{h}_i - h_{i,y}^* \end{bmatrix} = \mathbf{0}. \tag{1}$$

Differentiating along $(\mathbf{s}_i, \mathbf{t}_i)$ yields the $2\times 2$ diagonal block $\mathbf{J}_{\mathbf{u},i} = \partial C_i/\partial \mathbf{u}_i$ via

$$\frac{\partial \mathbf{h}_i}{\partial \mathbf{x}_i} = -\frac{\sigma_i}{\|\tilde{\mathbf{h}}_i\|}(I - \mathbf{h}_i\mathbf{h}_i^T)\left(\frac{\eta_{i,-}}{d_{i,-}}(I - \omega_{i,-}\omega_{i,-}^T) + \frac{\eta_{i,+}}{d_{i,+}}(I - \omega_{i,+}\omega_{i,+}^T)\right), \tag{2}$$

combined with surface normal derivatives $(\partial\mathbf{n}_i/\partial u, \partial\mathbf{n}_i/\partial v)$ computed analytically from each triangle's smooth vertex normals via the triangle's $2\times 2$ edge Gram matrix. For $m=2$ double-refraction chains, $\mathbf{J}_{\mathbf{u}}$ forms a $4\times 4$ block-tridiagonal matrix $[A, B; C, D]$ inverted in closed form via the $2\times 2$ Schur complement $S = D - C A^{-1} B$ (with damped LM fallback near folds) and $\det \mathbf{J}_{\mathbf{u}} = \det A \cdot \det S$.

**In-Plane Tangent-Frame Rotation (Spin Connection) on Glossy Surfaces.** When a constructed orthonormal tangent frame $(\mathbf{s},\mathbf{t},\mathbf{n})$ moves across a curved surface, $\partial\mathbf{s}/\partial u = -(\mathbf{s}\cdot\partial\mathbf{n}/\partial u)\mathbf{n} + \tau_u \mathbf{t}$, where $\tau_u = \mathbf{t}\cdot(\partial\mathbf{s}/\partial u)$ is the intrinsic in-plane frame rotation (spin connection, distinct from extrinsic geodesic torsion $-\mathbf{t}\cdot\partial\mathbf{n}/\partial u$). While full shading-frame differentiation is standard in offline manifold solvers [Jakob and Marschner 2012; Kaplanyan et al. 2014; Zeltner et al. 2020], real-time shaders derived for ideal delta surfaces ($\mathbf{h}=\mathbf{n}$, where $\tau_u,\tau_v$ vanish identically) often assume a parallel-transported frame. On rough glossy microfacets ($\mathbf{h}^* \neq \mathbf{0}$), omitting $\tau_u, \tau_v$ causes a 2.02% systematic Jacobian bias; including the exact spin-connection term restores FP64 agreement to $2.89\times 10^{-11}$ (Table 1) and cuts GPU glossy 95th-percentile reflection flow error at $\alpha=0.25$ by 6.4× (0.77 px → 0.12 px, Sec. 5.2).

### 3.3 First-Order Manifold Continuation vs. Direct Newton
Differentiating $C(\mathbf{u}(\mathbf{q}); \mathbf{q}) = \mathbf{0}$ yields the first-order IFT tangent step:

$$\Delta\mathbf{u}_{\text{IFT}} = -\mathbf{J}_{\mathbf{u}}(\mathbf{u}_a; \mathbf{q}_a)^{-1}\left(\frac{\partial C}{\partial \mathbf{q}}(\mathbf{u}_a; \mathbf{q}_a)\,\Delta\mathbf{q}\right). \tag{3}$$

Unlike a direct Newton step evaluated off-manifold after moving endpoints to $\mathbf{q}_b$, Eq. (3) linearizes the manifold *on the constraint surface* where $C = \mathbf{0}$. Across a 2.9 cm/frame glass sphere displacement, one IFT predictor step alone yields a 150× smaller constraint residual than one direct Newton step (Table 1).

### 3.4 Sparse Forward Seeding and Reservoir Resampling
Integrating out the Dirac delta normal distribution [Walter et al. 2007] in area-light measure yields the delta caustic integrand:

$$f_{\Delta}^{(m)}(\mathbf{x}_0,\dots,\mathbf{x}_{m+1}) = \frac{\rho_d}{\pi} L_e \frac{\prod_{i=1}^m \gamma_i \, \prod_{i=0}^m G(\mathbf{x}_i,\mathbf{x}_{i+1})}{|\det \mathbf{J}_{\mathbf{u}}| \prod_{i=1}^m \|\tilde{\mathbf{h}}_i\|^2}, \tag{4}$$

with $\gamma_i = (1-F_i)\eta_{i,-}^2$ for refraction and $\gamma_i = F_i$ for reflection (since $\|\tilde{\mathbf{h}}_i\|^2 = 4\cos^2\theta_i$ supplies the $1/4$ half-vector factor). Rather than running randomized camera-side searches and Bernoulli trials [Zeltner et al. 2020], STiMS traces $N_p = 65{,}536$ cone-aimed forward light rays toward each specular caster. Each photon's forward flux cancels $|\det \mathbf{J}_{\mathbf{u}}|^{-1}$ identically and initializes a 96-byte canonical reservoir ($M_{\text{seed}}=1$) with exact unbiased weight and zero initial snaps. Temporal resampling maps previous-frame reservoirs using both previous and current camera rays at subpixel offset $\xi$ ($M_{\max}=20$), followed by spatial resampling ($K \in \{1,2,4\}$, 1.5–8.0 pixel annulus) under Pairwise MIS [Lin et al. 2022].

### 3.5 Curved-Surface Virtual-Image Motion Vectors
For primary reflections on moving rigid reflector $k$ with world transform $\mathbf{M}_k(t) \in SE(3)$, we map the previous frame's camera and secondary hit into frame $t$'s reflector-local coordinate system:

$$\Delta\mathbf{x}_0 = \mathbf{M}_k(t)\mathbf{M}_k(t-1)^{-1}\mathbf{x}_0(t-1) - \mathbf{x}_0(t), \qquad \Delta\mathbf{x}_2 = \mathbf{M}_k(t)\mathbf{M}_k(t-1)^{-1}\mathbf{x}_2(t-1) - \mathbf{x}_2(t). \tag{5}$$

Evaluating Eq. (3) at $\mathbf{x}_1(t)$ with exact in-plane tangent-frame rotation predicts $\mathbf{x}_1'(t) = \mathbf{x}_1(t) + \Delta u\,\mathbf{s}_1 + \Delta v\,\mathbf{t}_1$ in a single 2×2 linear solve with **zero additional rays**. Transforming back to frame $t-1$ and projecting through the previous camera yields a first-order anisotropic motion vector. Full $SE(3)$ rigid-frame conjugation eliminates rigid-rotation error on spinning geometry, reducing 95th-percentile error on our rotating hyperbolic torus from 3.94 px to 0.13 px.

---

## 4. Verification and Experimental Setup

### 4.1 Double-Precision Analytical Verification

**Table 1.** Double-precision analytical verification summary prior to GPU shader implementation.

| Verification Check | Geometry / Configuration | Measured Result |
| :--- | :--- | ---: |
| Analytical vs. central-FD Jacobians | $m=1$ refl./refr. (delta & glossy), $m=2$ double refr. | $<1.17\times 10^{-9}$ rel. err. |
| Closed-form 2×2 Schur complement | $m=2$ 4×4 block-tridiagonal vs. dense inverse | $1.32\times 10^{-15}$ sol., $1.46\times 10^{-15}$ det. |
| Oblique $m=2$ delta integrand | Solid sphere ($R=0.40\,\text{m}, \eta=1.5$) vs. 2M-photon LT | $+0.69\%$ ($z=+0.34$); beam ratio $1.00000009$ |
| Glossy GRIS Jacobian (with / without frame twist) | Rough microfacet shift vs. FD area ratio | $2.89\times 10^{-11}$ (with) vs. $2.02\%$ bias (without) |
| IFT predictor vs. direct Newton (1 step) | Moving $m=2$ sphere ($2.9\,\text{cm/frame}$) $\|C\|$ | $2.03\times 10^{-3}$ vs. $3.05\times 10^{-1}$ ($150\times$ lower) |
| Curved virtual-image MV (1 step) | Mirror sphere ($R=0.40\,\text{m}, 8.5\,\text{cm}$ cam shift) | $0.030\,\text{mrad}$ vs. $4.51$ primary / $20.13$ planar |
| 256-trial Monte Carlo unbiasedness | Animated 1D caustic strip (4-frame reuse) | $+0.42\%$ ($z=+0.33$), $2.92\times$ RMSE drop |

### 4.2 Unified Vulkan 1.4 Testbed, Baselines, and Scenes
STiMS and all seven baselines execute inside a single standalone C++20 + HLSL headless Vulkan 1.4 ray-query testbed on an isolated NVIDIA GeForce RTX 4090 (Windows 11; 0–13% background GPU utilization across all six experiments, 2–3% during Table 2, steady 2580–2745 MHz clocks), with counterbalanced interleaved ABBA/BAAB timing blocks and zero `NaN`/`Inf` pixels. Two narrow caustic-shader shortcuts are noted explicitly: $m=2$ vertex-2 normals are reconstructed radially for the spherical Glass Sphere caster, and caustic temporal shifts use pure instance translation (whereas curved reflection MVs use full $SE(3)$ conjugation). All baselines are clean-room re-implementations of their published core mechanisms inside our shared testbed.

We evaluate five animated scenes against converged Forward Light Tracing references (134M photons on Oil Lamp at 1024×1024; 33.6M on all other scenes) and 10-iteration Newton ground truth for specular flow: **Glass Sphere** ($m=2$ moving dielectric sphere, three-branch interior + fold ring), **Brass Ring** ($m=1$ static reflective metal ring under an orbiting light), **Oil Lamp** ($m=1$ glass chimney and brass base viewed by an orbiting camera), **Water Pool** (adversarial deforming multi-wave surface with $B \ge 5$ overlapping branches; temporal MIS disabled for both STiMS and ReSTIR BDPT due to single-frame TLAS), and **Curved Reflectors** (orbiting camera viewing a static sphere and rotating hyperbolic torus across GGX VNDF [Heitz 2018] $\alpha \in [0, 0.25]$).

---

## 5. Results

### 5.1 Comparison Against Real-Time Caustic Baselines

**Table 2.** Comparison against real-time baselines on an idle RTX 4090 (1024×1024, animated frame 11, 6-run interleaved ABBA median GPU time ± 95% CI, independent ROI mask). Equal-time efficiency is $(\text{RelMSE}_{\text{ROI}} \cdot t_{\text{ms}})^{-1}$. †Unidirectional Path Tracing and ReSTIR PT integrate direct and caustic illumination jointly against the full-lighting reference; all other rows evaluate caustics-only against the caustics-only reference, with per-scene best caustic metrics in **bold**.

| Scene | Method | GPU (ms) | ROI RMSE | ROI RelMSE | sRGB PSNR | Flux Ratio | Eff. ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glass Sphere | Path Tracing (4 SPP)† | 1.47 ± 0.00 | 2.6718 | 24.5089 | 12.69 | 1.103 | 0.0 |
| Glass Sphere | ReSTIR PT† | 1.06 ± 0.00 | 5.0614 | 57.8491 | 11.85 | 0.985 | 0.0 |
| Glass Sphere | Light Tracing (65K) | 0.46 ± 0.00 | 0.3867 | 0.1980 | 18.29 | 0.999 | 11.0 |
| Glass Sphere | Light Tracing (524K) | 0.65 ± 0.02 | **0.1398** | **0.0247** | 23.64 | 1.000 | **61.9** |
| Glass Sphere | SPPM (*r* = 2.5 cm, biased) | 12.20 ± 0.64 | 0.1701 | 0.0826 | **26.35** | 0.938 | 1.0 |
| Glass Sphere | SPPM (*r* = 4.5 cm, biased) | 12.42 ± 0.31 | 0.8494 | 0.2232 | 22.83 | 0.445 | 0.4 |
| Glass Sphere | SMS (Bounded-64) | 6.02 ± 1.31 | 8.9211 | 41.3461 | 13.21 | 0.944 | 0.0 |
| Glass Sphere | SSP-SMS + ReSTIR (Tile) | 7.38 ± 0.37 | 2.7019 | 5.2395 | 18.27 | 0.696 | 0.0 |
| Glass Sphere | ReSTIR BDPT (Reconn.) | 1.41 ± 0.04 | 0.3902 | 0.1502 | 18.87 | 0.996 | 4.7 |
| Glass Sphere | ***STiMS (1 corr., Ours)*** | 3.55 ± 0.12 | 0.8882 | 0.0477 | 23.62 | 0.985 | 5.9 |
| Glass Sphere | ***STiMS (2 corr., Ours)*** | 5.87 ± 0.23 | 0.8639 | 0.0687 | 24.55 | 0.969 | 2.5 |
| Brass Ring | Path Tracing (4 SPP)† | 1.59 ± 0.00 | 2.7180 | 30.4249 | 12.44 | 0.998 | 0.0 |
| Brass Ring | ReSTIR PT† | 1.02 ± 0.00 | 5.8292 | 114.3324 | 12.39 | 1.110 | 0.0 |
| Brass Ring | Light Tracing (65K) | 0.43 ± 0.00 | 0.6760 | 5.6499 | 5.51 | 0.996 | 0.4 |
| Brass Ring | Light Tracing (524K) | 0.48 ± 0.00 | 0.2387 | 0.6822 | 10.17 | 1.001 | 3.1 |
| Brass Ring | SPPM (*r* = 2.5 cm, biased) | 1.52 ± 0.02 | **0.0899** | **0.0430** | **24.61** | 0.942 | **15.3** |
| Brass Ring | SPPM (*r* = 4.5 cm, biased) | 2.64 ± 0.04 | 0.1326 | 0.0759 | 21.84 | 0.872 | 5.0 |
| Brass Ring | SMS (Bounded-64) | 0.95 ± 0.03 | 44.3667 | 2775.0282 | 5.11 | 1.765 | 0.0 |
| Brass Ring | SSP-SMS + ReSTIR (Tile) | 1.20 ± 0.01 | 1.6825 | 13.7480 | 8.87 | 0.833 | 0.1 |
| Brass Ring | ReSTIR BDPT (Reconn.) | 1.44 ± 0.00 | 0.5818 | 3.2933 | 6.41 | 0.820 | 0.2 |
| Brass Ring | ***STiMS (1 corr., Ours)*** | 1.70 ± 0.01 | 0.3305 | 0.4354 | 15.20 | 1.008 | 1.3 |
| Brass Ring | ***STiMS (2 corr., Ours)*** | 1.74 ± 0.01 | 0.3026 | 0.3619 | 16.47 | 1.007 | 1.6 |
| Oil Lamp | Path Tracing (4 SPP)† | 1.45 ± 0.04 | 0.7677 | 18.6912 | 17.25 | 1.116 | 0.0 |
| Oil Lamp | ReSTIR PT† | 0.99 ± 0.02 | 1.3579 | 32.4279 | 18.00 | 1.090 | 0.0 |
| Oil Lamp | Light Tracing (65K) | 0.43 ± 0.00 | 0.1798 | 2.2297 | 20.26 | 0.992 | 1.1 |
| Oil Lamp | Light Tracing (524K) | 0.48 ± 0.00 | 0.0625 | 0.2859 | 18.80 | 1.002 | 7.3 |
| Oil Lamp | SPPM (*r* = 2.5 cm, biased) | 0.54 ± 0.01 | **0.0297** | 0.0081 | **28.44** | 0.852 | **228.2** |
| Oil Lamp | SPPM (*r* = 4.5 cm, biased) | 0.66 ± 0.01 | 0.0334 | **0.0073** | 27.63 | 0.799 | 208.9 |
| Oil Lamp | SMS (Bounded-64) | 2.56 ± 0.06 | 0.0622 | 0.2187 | 18.95 | 0.615 | 1.8 |
| Oil Lamp | SSP-SMS + ReSTIR (Tile) | 2.62 ± 0.02 | 0.2604 | 6.5763 | 22.25 | 0.677 | 0.1 |
| Oil Lamp | ReSTIR BDPT (Reconn.) | 1.38 ± 0.12 | 0.1430 | 1.3656 | 20.46 | 0.777 | 0.5 |
| Oil Lamp | ***STiMS (1 corr., Ours)*** | 2.38 ± 0.01 | 0.0831 | 0.0813 | 24.52 | 0.941 | 5.2 |
| Oil Lamp | ***STiMS (2 corr., Ours)*** | 2.46 ± 0.02 | 0.0828 | 0.0768 | 24.60 | 0.962 | 5.3 |
| Water Pool | Path Tracing (4 SPP)† | 1.56 ± 0.00 | 2.0192 | 106.6927 | 9.31 | 0.774 | 0.0 |
| Water Pool | ReSTIR PT† | 1.09 ± 0.24 | 4.3635 | 514.3252 | 8.23 | 0.831 | 0.0 |
| Water Pool | Light Tracing (65K) | 0.43 ± 0.00 | 0.7521 | 16.8333 | 6.12 | 0.991 | 0.1 |
| Water Pool | Light Tracing (524K) | 0.50 ± 0.01 | 0.2679 | 2.1339 | 7.50 | 0.999 | 0.9 |
| Water Pool | SPPM (*r* = 2.5 cm, biased) | 0.70 ± 0.00 | 0.0396 | 0.0464 | 22.84 | 0.999 | **30.8** |
| Water Pool | SPPM (*r* = 4.5 cm, biased) | 1.30 ± 0.17 | **0.0359** | **0.0384** | **23.59** | 0.994 | 20.1 |
| Water Pool | SMS (Bounded-64) | 3.17 ± 0.43 | 0.3732 | 4.0239 | 8.53 | 0.995 | 0.1 |
| Water Pool | SSP-SMS + ReSTIR (Tile) | 2.89 ± 0.01 | 0.1045 | 0.3130 | 14.83 | 0.979 | 1.1 |
| Water Pool | ReSTIR BDPT (Reconn.) | 1.40 ± 0.01 | 0.7464 | 16.3138 | 6.12 | 0.992 | 0.0 |
| Water Pool | ***STiMS (1 corr., Ours)*** | 2.72 ± 0.02 | 0.4362 | 5.6283 | 6.43 | 0.994 | 0.1 |
| Water Pool | ***STiMS (2 corr., Ours)*** | 2.64 ± 0.12 | 0.4363 | 5.6327 | 6.43 | 0.994 | 0.1 |

![Glass Sphere 1:1 Crops](../figures/fig1_strip_glass_sphere.png)
![Brass Ring 1:1 Crops](../figures/fig1_strip_curved_ring.png)
*Figure 3. Native 1:1 magnified crops and 4× sRGB Inferno error heatmaps on Glass Sphere and Brass Ring.*

![Oil Lamp 1:1 Crops](../figures/fig1_strip_oil_lamp.png)
![Water Pool 1:1 Crops](../figures/fig1_strip_water_pool.png)
*Figure 4. Native 1:1 crops and 4× error heatmaps on Oil Lamp and Water Pool.*

---

### 5.2 Curved-Surface Specular Motion Vectors

**Table 3.** Curved-surface reflection motion vector error on Curved Reflectors (1280×720; 0.107–0.110 ms for the combined 5-estimator benchmark pass) across GGX roughness $\alpha$. All reflective estimators account for rigid reflector rotation; Planar Virtual reflects across the sampled microfacet plane.

| $\alpha$ | Motion Vector Estimator | Median (px) | Mean (px) | 95th Pct. (px) | Warp PSNR (dB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 0.00 | Primary Surface | 2.124 | 2.357 | 4.17 | 19.70 |
| 0.00 | Planar Virtual (microfacet) | 9.181 | 8.170 | 13.43 | 16.26 |
| 0.00 | Zeng et al. (2021) (mean-curv.) | 0.953 | 1.462 | 3.66 | 20.38 |
| 0.00 | **STiMS 2×2 IFT (Ours)** | **0.034** | **0.224** | **0.13** | **20.78** |
| 0.00 | Ground Truth (10-iter Newton) | 0.000 | 0.000 | 0.00 | 20.80 |
| 0.03 | Primary / Planar / Zeng / **STiMS** | 2.128 / 9.177 / 0.947 / **0.034** | 2.350 / 8.179 / 1.455 / **0.226** | 4.17 / 13.43 / 3.63 / **0.13** | 16.91 / 15.73 / 16.87 / **16.92** |
| 0.08 | Primary / Planar / Zeng / **STiMS** | 2.127 / 9.191 / 0.930 / **0.033** | 2.330 / 8.225 / 1.433 / **0.231** | 4.09 / 13.44 / 3.48 / **0.13** | 14.73 / 14.36 / 14.70 / **14.73** |
| 0.15 | Primary / Planar / Zeng / **STiMS** | 2.114 / 9.234 / 0.907 / **0.033** | 2.300 / 8.302 / 1.403 / **0.240** | 4.01 / 13.48 / 3.28 / **0.12** | 13.26 / 13.12 / 13.25 / **13.29** |
| 0.25 | Primary / Planar / Zeng / **STiMS** | 2.084 / 9.315 / 0.880 / **0.032** | 2.275 / 8.424 / 1.380 / **0.254** | 3.93 / 13.52 / 3.09 / **0.12** | 12.17 / 12.11 / 12.16 / **12.17** |

![Visual Flow Error Maps](../figures/fig6_mv_visual.png)
![Roughness Sweep](../figures/fig6_curved_mv.svg)

With exact in-plane tangent-frame rotation enabled on GPU, STiMS stays flat at **0.032–0.034 px median and 0.12–0.13 px 95th percentile** across $\alpha \in [0, 0.25]$ (28.0× lower than rigid-frame-aligned Zeng et al. at $\alpha=0.00$ and 27.5× lower at $\alpha=0.25$; 6.4× lower glossy P95 error than omitting the spin-connection term).

---

### 5.3 Statistical Unbiasedness and Single-Precision Limits

**Table 4.** Statistical bias test over $N=32$ independent seeds (512×512, caustics-only, frame 7) against 33.6M-photon ground truth.

| Scene | Estimator | Whole-Image Bias | Whole *z* | ROI Bias | ROI *z* |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Glass Sphere | **STiMS (Invertibility ON)** | **−1.16%** | **−2.21** | **−1.17%** | **−2.22** |
| Glass Sphere | STiMS (Invertibility OFF) | −5.04% | −9.25 | −5.06% | −9.25 |
| Glass Sphere | Forward Light Tracing | −0.06% | −2.28 | −0.06% | −2.22 |
| Brass Ring | **STiMS (Invertibility ON)** | **+0.81%** | **+4.06** | **+0.99%** | **+4.43** |
| Brass Ring | STiMS (Invertibility OFF) | −4.77% | −24.53 | −5.56% | −25.92 |
| Brass Ring | Forward Light Tracing | −0.06% | −1.22 | −0.04% | −0.68 |
| Oil Lamp | **STiMS (Invertibility ON)** | **−2.37%** | **−4.84** | **−3.31%** | **−5.50** |
| Oil Lamp | STiMS (Invertibility OFF) | −1.07% | −2.15 | −2.44% | −4.06 |
| Oil Lamp | Forward Light Tracing | −0.19% | −0.90 | −0.04% | −0.17 |

![Unbiasedness Convergence](../figures/fig2_unbiasedness_conv.svg)

---

### 5.4 Stress Tests: Coarse Meshes, Fast Motion, and Multi-Branch Water

![Coarse Mesh Stress](../figures/fig4a_coarse_mesh.svg)
![Velocity Cliff](../figures/fig4b_velocity_cliff.svg)

- **Coarse meshes:** On 12-sided Brass Ring, 2 Newton correctors restore spatial invertibility from 64.2% to 81.1% and cut RelMSE 45% (0.783 → 0.431, PSNR 11.85 → 14.30 dB) at nearly identical runtime (0.47 vs. 0.48 ms).
- **Velocity cliff:** At 4× 60 FPS on Brass Ring, direct Newton without IFT collapses to 15.6% temporal invertibility (RelMSE 1.235), while STiMS holds 82.6% (1 corr.) and 88.3% (2 corr., RelMSE 0.260, 4.8× lower). On Glass Sphere at 4×, IFT holds 98.3% vs. 56.2%, while direct Newton has lower linear HDR RMSE (0.086 vs. 0.328) because lower survival drops fold fireflies.
- **Water seed budget:** Scaling forward rays 16× (16K → 262K) on Water Pool scales STiMS cleanly at $O(1/\sqrt{N_p})$ (0.446 → 0.226 → 0.114 RMSE, 1.7× better than raw LT), while still trailing SPPM (0.076 → 0.042 → 0.027) by 4.2× in error at 2.2× higher cost (0.65 vs. 0.30 ms).

---

### 5.5 Component Ablations, Temporal Dynamics, and 4K Scaling

**Table 5.** Component ablation study on an idle RTX 4090 (1024×1024, animated frame 11, 3-run interleaved median GPU ms, 65K initial forward rays).

| Scene | Configuration | GPU (ms) | Temp. Inv. | Spat. Inv. | ROI RelMSE | Flux Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Glass Sphere | **Full STiMS (1 corr., 2 taps)** | **3.60** | **99.0%** | **99.0%** | **0.0421** | **0.994** |
| Glass Sphere | 2 Newton Correctors | 6.10 | 99.5% | 99.5% | 0.0480 | 0.988 |
| Glass Sphere | Direct Newton (No IFT) | 2.85 | 93.1% | 86.4% | 0.1097 | 0.997 |
| Glass Sphere | No Invertibility Check | 2.48 | 99.2% | 99.2% | 0.0400 | 0.938 |
| Glass Sphere | No Temporal Reuse | 2.14 | 0.0% | 56.1% | 0.0672 | 0.999 |
| Glass Sphere | No Spatial Reuse | 1.60 | 88.4% | 0.0% | 0.1662 | 0.990 |
| Glass Sphere | 1 Spatial Tap | 2.47 | 98.8% | 98.8% | 0.0590 | 0.966 |
| Glass Sphere | 4 Spatial Taps | 5.37 | 99.1% | 99.1% | 0.0319 | 1.014 |
| Brass Ring | **Full STiMS (1 corr., 2 taps)** | **1.70** | **95.5%** | **93.5%** | **0.4517** | **1.009** |
| Brass Ring | 2 Newton Correctors | 1.75 | 96.2% | 94.9% | 0.3677 | 0.999 |
| Brass Ring | Direct Newton (No IFT) | 1.64 | 89.5% | 72.4% | 1.8728 | 1.085 |
| Brass Ring | No Invertibility Check | 1.62 | 95.6% | 93.9% | 0.4366 | 0.925 |
| Brass Ring | No Temporal Reuse | 1.72 | 0.0% | 80.8% | 2.1215 | 0.986 |
| Brass Ring | No Spatial Reuse | 1.30 | 95.9% | 0.0% | 1.1062 | 1.000 |
| Brass Ring | 1 Spatial Tap | 1.49 | 95.9% | 93.9% | 0.5408 | 1.001 |
| Brass Ring | 4 Spatial Taps | 2.16 | 95.1% | 93.0% | 0.3879 | 1.012 |

![Temporal Brass Ring](../figures/fig5_temporal_curved_ring.svg)
![Temporal Glass Sphere](../figures/fig5_temporal_glass_sphere.svg)

**Table 6.** Full-screen uncompacted STiMS resolution scaling on an idle RTX 4090 (3-run median total frame time in ms, with per-pass breakdown from the median run).

| Scene | Resolution | Total (ms) | G-Buf | Seed | Temp. | Spat. | Shade |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brass Ring | 720p | 1.58 | 0.23 | 0.02 | 0.34 | 0.80 | 0.20 |
| Brass Ring | 1080p | 3.36 | 0.51 | 0.02 | 0.70 | 1.71 | 0.42 |
| Brass Ring | 1440p | 6.01 | 0.83 | 0.02 | 1.24 | 2.94 | 0.98 |
| Brass Ring | **4K** | **12.48** | 1.87 | 0.02 | 2.61 | 6.38 | 1.60 |
| Glass Sphere | 720p | 3.20 | 0.22 | 0.04 | 0.60 | 2.13 | 0.21 |
| Glass Sphere | 1080p | 6.62 | 0.51 | 0.05 | 1.10 | 4.54 | 0.43 |
| Glass Sphere | 1440p | 10.01 | 0.83 | 0.04 | 1.66 | 6.75 | 0.74 |
| Glass Sphere | **4K** | **18.36** | 1.87 | 0.05 | 3.06 | 11.76 | 1.63 |
| Oil Lamp | 720p | 2.55 | 0.22 | 0.01 | 0.40 | 1.73 | 0.20 |
| Oil Lamp | 1080p | 5.90 | 0.51 | 0.02 | 0.77 | 4.20 | 0.41 |
| Oil Lamp | 1440p | 9.50 | 0.88 | 0.02 | 1.34 | 6.55 | 0.71 |
| Oil Lamp | **4K** | **15.61** | 1.87 | 0.01 | 2.49 | 9.68 | 1.55 |

---

## 6. Discussion and Limitations

**Table 7.** Practical regime guide synthesized from our idle RTX 4090 Vulkan 1.4 evaluation.

| Rendering Scenario | Preferred Approach | Measured Behavior (RTX 4090) | Key Geometric / System Trade-Off |
| :--- | :--- | :--- | :--- |
| Curved specular & glossy motion vectors ($\alpha \le 0.25$) | **STiMS 2×2 IFT** | 0.032–0.034 px med., 0.12–0.13 px P95, 0 extra rays | Full anisotropic curvature + in-plane frame rotation + exact $SE(3)$ frame beats spherical proxy 28× at negligible ALU cost. |
| Sharp $m=1$ hero caustics, moving or coarse ($\ge 12$ segs) meshes | **STiMS (2 corr.)** for crisp cusps; **SPPM** if blur OK | STiMS: 16.47 dB, 1.007 flux, 88.3% inv. at 4× speed; SPPM: 1.52 ms | STiMS avoids SPPM cusp blur and beats ReSTIR BDPT (+10.1 dB); SPPM is faster when kernel smoothing is acceptable. |
| Focused $m=2$ solid glass props | **Light Tracing (524K)** or regularized STiMS | LT: 0.65 ms, RMSE 0.140, eff. 61.9; STiMS: 24.55 dB PSNR; SPPM: 12.20 ms | Focused beams concentrate photons efficiently for LT; dense hash cells stall SPPM; fold singularities trigger STiMS fireflies. |
| Deforming multi-branch water ripples ($B \ge 5$) | **SPPM** (biased) or **SSP-SMS + ReSTIR** | SPPM: 0.040 RMSE (0.70 ms); SSP-SMS: 0.105 RMSE (2.89 ms) | Single-reservoir STiMS has a high inter-branch variance constant (0.436 RMSE at 65K) and lacks prev-frame geometry. |
| Full-screen 4K caustics (<2 ms budget) | **SPPM / LT** (or future tile-compacted STiMS) | Uncompacted STiMS: 12.5–18.4 ms at 4K | Pairwise MIS + invertibility runs 4–8 manifold shifts/px; active-receiver compaction or half-res execution is required. |

---

## 7. Conclusion

We presented Spacetime Manifold Surfing, a unified first-order formulation that applies the Implicit Function Theorem on the specular half-vector manifold to both dynamic caustic resampling and curved-surface specular motion vectors. Implemented alongside seven baselines in a unified Vulkan 1.4 testbed on an RTX 4090, our evaluation clarifies both the genuine value and the practical boundaries of differential manifold continuation.

For curved specular and glossy reflections, the exact $SE(3)$ rigid-frame 2×2 IFT motion vector with in-plane tangent-frame rotation is the paper's strongest practical real-time contribution: bridging offline temporal manifold exploration [Zimmer et al. 2015] and real-time scalar thin-lens proxies [Hirvonen et al. 2019; Zeng et al. 2021], it requires no additional rays, adds negligible ALU overhead, and holds 0.032–0.034 px median (0.12–0.13 px 95th-percentile) optical flow error across roughness $\alpha \in [0, 0.25]$—28× lower than a rigid-frame-aligned spherical mean-curvature approximation across both isotropic and saddle-curved surfaces. For caustics, our empirical GPU design-space study shows that adapting manifold-continuation shifts [Chen and Arvo 2000; Jakob and Marschner 2012] into GRIS [Lin et al. 2022] substantially outperforms zeroth-order reconnection (+10.1 dB on Brass Ring) and off-manifold Newton steps (4.8× lower error at 4× speed) and remains robust on coarse 12-sided game meshes, yet full-screen uncompacted 4K execution remains too expensive (12.5–18.4 ms), multi-branch water caustics favor SPPM or SSP-SMS+ReSTIR, and double-refraction fold singularities require variance regularization. Consequently, real-time renderers stand to benefit most from a hybrid strategy: adopting STiMS's zero-extra-ray curved motion vectors broadly for temporal denoising, pairing tile-compacted continuation with fold regularization for sharp hero caustics, and relying on photon mapping or partitioned manifold sampling for dense multi-branch water.

> **Authorship & Review Transparency Note:** This technical report is an independent open-source study co-authored by **Rockliz** and a **Gemini 4 Neon-High** agent researcher. It has *not* undergone formal human peer review. Prior to release, two independent read-only Gemini 4 Neon-High reviewer agents audited the manuscript, FP64 oracles, GPU shaders, and raw JSON logs in fresh contexts (archived verbatim with author responses in [PEER_REVIEW.md](PEER_REVIEW.md)).
