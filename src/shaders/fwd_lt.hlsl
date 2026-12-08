#include "manifold.hlsli"

// ---------------------------------------------------------------------------
// Exact-PDF Forward Light Tracing & STiMS / ReSTIR-BDPT Spark Seeder
//
// Each GPU thread shoots 1 forward light ray from the disk area light into the
// bounding cone of a specular/refractive caster (exact solid-angle PDF p_omega!).
// Traces exact specular reflection (m=1) or refraction (m=1 water/thin shell,
// m=2 solid glass sphere) until hitting a visible diffuse receiver pixel p!
//
// Outputs (controlled by g_frame.flags):
//   - Always computes exact unbiased radiance contribution tau_j (zero radius, zero bias!)
//   - If (flags & 128u): atomic-splats RGB directly into g_ltSplat for pure LT / Ground-Truth Ref
//   - If (flags & 256u): appends exact-PDF spark into lock-free per-pixel linked list
//     (g_sppmHead[pixIdx] -> g_resSeed / g_sppmPhotons) for STiMS & ReSTIR-BDPT!
// ---------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void cs_seed_lt(uint3 tid : SV_DispatchThreadID) {
    uint pid = tid.x;
    if (pid >= g_frame.numPhotons || g_frame.numCasters == 0u) return;

    uint rng = PcgHash(pid ^ (g_frame.frameIdx * 747796405u) ^ (g_frame.seed * 2891336453u));
    InterlockedAdd(g_diag[DIAG_PHOTONS_SHOT], 1u);

    // Pick caster uniformly among scene's specular casters
    uint cIdx = min(g_frame.numCasters - 1u, uint(RngNext(rng) * float(g_frame.numCasters)));
    float pCaster = 1.0f / float(g_frame.numCasters);
    GpuCasterBounds cb = g_casters[cIdx];

    // Sample point xL on disk area light
    float3 xLightLoc;
    float3 xL = SampleDiskLight(float2(RngNext(rng), RngNext(rng)), g_frame.light, xLightLoc);

    // Sample direction uniformly inside the solid-angle cone subtending caster's bounding sphere
    float3 toC = cb.center - xL;
    float distC = length(toC);
    float3 axis = toC / max(1e-6f, distC);
    float sinMax = min(0.999f, (cb.radius * 1.04f) / max(1e-4f, distC));
    float cosMax = sqrt(max(0.0f, 1.0f - sinMax * sinMax));

    float u1 = RngNext(rng), u2 = RngNext(rng);
    float cosT = 1.0f - u1 * (1.0f - cosMax);
    float sinT = sqrt(max(0.0f, 1.0f - cosT * cosT));
    float phi = 2.0f * kPi * u2;
    float3 sA, tA;
    MakeOnb(axis, sA, tA);
    float3 rd = normalize((sinT * cos(phi)) * sA + (sinT * sin(phi)) * tA + cosT * axis);
    float pOmega = 1.0f / max(1e-8f, 2.0f * kPi * (1.0f - cosMax));

    float cosL = dot(rd, g_frame.light.normal);
    if (cosL <= 1e-5f) return;

    // Initial flux weight per photon (w.r.t. 1 trial of N_photons, NOT yet divided by pixArea or N_photons)
    float3 flux = (g_frame.light.color * g_frame.light.intensity) * (g_frame.light.area * cosL) / (pCaster * pOmega);

    // Trace first ray from xL toward caster
    SurfaceHit h1 = TraceClosest(xL + g_frame.light.normal * 1e-4f, rd, 1e-4f, 1e4f);
    if (!h1.hit || h1.instId != cb.instId) return;

    GpuMaterial m1 = g_mats[h1.matId];
    bool front1 = (dot(h1.nrm, -rd) >= 0.0f);
    float3 n1 = front1 ? h1.nrm : -h1.nrm;
    float3 wi1 = -rd;

    SurfaceHit h2 = (SurfaceHit)0;
    float3 xVert1 = h1.pos;
    float3 nVert1 = h1.nrm;
    float3 xVert2 = float3(0, 0, 0);
    float3 nVert2 = float3(0, 0, 0);
    uint chainDepth = 1u;
    bool isRefr = (m1.kind == MAT_DIELECTRIC);

    float3 nextRo, nextRd;
    if (m1.kind == MAT_CONDUCTOR) {
        if (!front1) return;
        float3 F = FresnelConductorSchlick(max(0.0f, dot(wi1, n1)), m1.albedo);
        flux *= F;
        nextRd = reflect(-wi1, n1);
        nextRo = h1.pos + n1 * 1e-4f;
    } else if (m1.kind == MAT_DIELECTRIC) {
        if (cb.chainDepth == 1u) {
            // Single-interface refraction (water surface or thin glass chimney)
            float etaI = front1 ? 1.0f : m1.ior;
            float etaT = front1 ? m1.ior : 1.0f;
            float F = FresnelDielectric(dot(wi1, n1), etaI, etaT);
            float3 wt;
            if (!RefractVec(wi1, n1, etaI, etaT, wt)) return;
            flux *= (1.0f - F) * m1.albedo;
            nextRd = wt;
            nextRo = h1.pos - n1 * 1e-4f;
        } else {
            // m=2 Double refraction (solid glass sphere: entry at h1 -> exit at h2!)
            if (!front1) return;
            float F_in = FresnelDielectric(dot(wi1, n1), 1.0f, m1.ior);
            float3 wt1;
            if (!RefractVec(wi1, n1, 1.0f, m1.ior, wt1)) return;
            flux *= (1.0f - F_in) * m1.albedo;

            // Trace inside glass to exit surface
            h2 = TraceClosest(h1.pos - n1 * 2e-4f, wt1, 2e-4f, 1e3f);
            if (!h2.hit || h2.instId != cb.instId) return;
            float3 n2Out = h2.nrm; // outward sphere normal
            float3 n2Face = (dot(n2Out, -wt1) >= 0.0f) ? n2Out : -n2Out;
            float F_out = FresnelDielectric(dot(-wt1, n2Face), m1.ior, 1.0f);
            float3 wt2;
            if (!RefractVec(-wt1, n2Face, m1.ior, 1.0f, wt2)) return;
            flux *= (1.0f - F_out);

            // Convention: xVert1 is closest to diffuse receiver x0 (exit!), xVert2 is closest to light xL (entry!)
            xVert1 = h2.pos; nVert1 = h2.nrm;
            xVert2 = h1.pos; nVert2 = h1.nrm;
            chainDepth = 2u;
            nextRd = wt2;
            nextRo = h2.pos + n2Out * 2e-4f;
        }
    } else {
        return;
    }

    // Trace caustic ray to diffuse receiver x0
    SurfaceHit hRecv = TraceClosest(nextRo, nextRd, 1e-4f, 1e4f);
    if (!hRecv.hit) return;
    GpuMaterial m0 = g_mats[hRecv.matId];
    if (m0.kind != MAT_DIFFUSE) return;
    float3 n0 = (dot(hRecv.nrm, -nextRd) >= 0.0f) ? hRecv.nrm : -hRecv.nrm;
    if (dot(-nextRd, n0) <= 1e-5f) return;

    // Project x0 to camera screen & check camera visibility!
    float2 pixPos; float camDepth;
    if (!ProjectToScreen(hRecv.pos, g_frame.camPos_fovY, g_frame.camFwd_aspect,
                         g_frame.camRight_pad, g_frame.camUp_pad,
                         g_frame.width, g_frame.height, pixPos, camDepth)) {
        return;
    }
    uint2 px = uint2(floor(pixPos));
    if (px.x >= g_frame.width || px.y >= g_frame.height) return;
    if (!TraceVisible(hRecv.pos + n0 * 2e-4f, g_frame.camPos_fovY.xyz)) return;

    uint pixIdx = px.y * g_frame.width + px.x;
    float3 alb0 = EvalDiffuseAlbedo(m0, hRecv.pos);

    // Exact world-space pixel footprint area A_pix at x0
    float3 toCam = g_frame.camPos_fovY.xyz - hRecv.pos;
    float camDist = length(toCam);
    float3 viewDir = -toCam / max(1e-6f, camDist);
    float dOm = ComputePixelSolidAngle(pixPos, g_frame.camPos_fovY, g_frame.camFwd_aspect,
                                       g_frame.camRight_pad, g_frame.camUp_pad,
                                       g_frame.width, g_frame.height, viewDir);
    float cosV = max(1e-3f, abs(dot(n0, -viewDir)));
    float pixArea = (camDist * camDist * dOm) / cosV;

    // Exact unbiased radiance estimate for this 1 photon trial (divided by numPhotons)
    float3 contrib = (alb0 * kInvPi) * flux / max(1e-10f, pixArea * float(g_frame.numPhotons));
    if (!all(isfinite(contrib))) {
        InterlockedAdd(g_diag[DIAG_NAN_GUARDED], 1u);
        return;
    }

    InterlockedAdd(g_diag[DIAG_PHOTONS_HIT_PIX], 1u);

    // Mode 1: Pure Light Tracing / Ground-Truth Reference splat
    if ((g_frame.flags & 128u) != 0u) {
        AtomicAddFloat(pixIdx * 3u + 0u, contrib.r);
        AtomicAddFloat(pixIdx * 3u + 1u, contrib.g);
        AtomicAddFloat(pixIdx * 3u + 2u, contrib.b);
    }

    // Mode 2: Exact-PDF Spark Seeding into lock-free per-pixel reservoir list (for STiMS & ReSTIR-BDPT!)
    if ((g_frame.flags & 256u) != 0u) {
        // Use exact ray-traced hits h1 (and h2 for m=2) directly — zero redundant BLAS snap misses on grazing rims!
        float detJ = 0.0f;
        float3 fVal = float3(0, 0, 0);
        if (chainDepth == 1u) {
            float etaM = isRefr ? ((dot(hRecv.pos - h1.pos, h1.nrm) < 0.0f) ? m1.ior : 1.0f) : 1.0f;
            float etaP = isRefr ? ((dot(xL - h1.pos, h1.nrm) < 0.0f) ? m1.ior : 1.0f) : 1.0f;
            HalfVecEval e1 = EvalHalfVector(hRecv.pos, h1.pos, xL, h1.nrm, h1.s, h1.tVec, h1.dn_du, h1.dn_dv,
                                            etaM, etaP, isRefr, float2(0, 0));
            if (!e1.valid) return;
            detJ = abs(e1.J_u[0][0] * e1.J_u[1][1] - e1.J_u[0][1] * e1.J_u[1][0]);
            if (detJ < 1e-8f) return;
            fVal = EvalDeltaM1(hRecv.pos, n0, alb0, h1.pos, h1.nrm, h1.matId, xL, g_frame.light.normal, detJ, isRefr);
        } else {
            HalfVecEval e1 = EvalHalfVector(hRecv.pos, h2.pos, h1.pos, h2.nrm, h2.s, h2.tVec, h2.dn_du, h2.dn_dv,
                                            1.0f, m1.ior, true, float2(0, 0));
            HalfVecEval e2 = EvalHalfVector(h2.pos, h1.pos, xL, h1.nrm, h1.s, h1.tVec, h1.dn_du, h1.dn_dv,
                                            m1.ior, 1.0f, true, float2(0, 0));
            if (!e1.valid || !e2.valid) return;
            float2x2 B = float2x2(dot(e1.dC_dxn_0, h1.s), dot(e1.dC_dxn_0, h1.tVec),
                                  dot(e1.dC_dxn_1, h1.s), dot(e1.dC_dxn_1, h1.tVec));
            float2x2 C = float2x2(dot(e2.dC_dxp_0, h2.s), dot(e2.dC_dxp_0, h2.tVec),
                                  dot(e2.dC_dxp_1, h2.s), dot(e2.dC_dxp_1, h2.tVec));
            float2 d1, d2; float det4;
            if (!Solve4x4Schur(e1.J_u, B, C, e2.J_u, float2(0,0), float2(0,0), d1, d2, det4)) return;
            detJ = abs(det4);
            if (detJ < 1e-8f) return;
            fVal = EvalDeltaM2(hRecv.pos, n0, alb0, h2.pos, h2.nrm, h1.pos, h1.nrm, h1.matId, xL, g_frame.light.normal, detJ);
        }
        float pHat = Luminance(fVal);
        float wTrial = Luminance(contrib);
        if (pHat < 1e-8f || wTrial < 1e-10f || !isfinite(pHat) || !isfinite(wTrial)) return;

        // Lock-free append to spark pool (g_resSeed used as spark pool, g_sppmHead[pixIdx] = head pointer!)
        uint maxSparks = g_frame.width * g_frame.height;
        uint slot;
        InterlockedAdd(g_diag[DIAG_RAYS_TRACED], 1u, slot);
        if (slot >= maxSparks) return;

        uint prevHead;
        InterlockedExchange(g_sppmHead[pixIdx], slot, prevHead);

        SmsReservoir sp = (SmsReservoir)0;
        sp.x1 = xVert1;
        sp.inst1 = cb.instId;
        sp.n1 = nVert1;
        sp.detJ = detJ;
        sp.x2 = (chainDepth == 2u) ? xVert2 : float3(0, 0, 0);
        sp.inst2 = prevHead; // reuse inst2 as lock-free next-pointer in spark list!
        sp.xLightLoc = xLightLoc;
        sp.chainFlags = (chainDepth & 3u) | (isRefr ? 4u : 0u) | 8u;
        sp.subpixXi = frac(pixPos) - 0.5f;
        sp.pHat = pHat;
        sp.wSum = wTrial; // exact unbiased trial weight w_j = |tau_j| / N_photons
        sp.W = wTrial / pHat;
        sp.M = 1.0f;
        g_resSeed[slot] = sp;
    }
}

// Resolve pure Light Tracing splat buffer + direct illumination into g_hdrOut
[numthreads(8, 8, 1)]
void cs_resolve_lt(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 53u);

    float3 caust = float3(
        asfloat(g_ltSplat[idx * 3u + 0u]),
        asfloat(g_ltSplat[idx * 3u + 1u]),
        asfloat(g_ltSplat[idx * 3u + 2u])
    );

    float3 base = float3(0, 0, 0);
    if (g.valid != 0u && ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u)) {
        GpuMaterial m = g_mats[g.matId];
        if (m.kind == MAT_DIFFUSE) {
            base = EvalDirectAreaLight(g.pos, g.nrm, g.albedo, rng);
        } else {
            base = ShadeSpecularPrimary(tid.xy, rng);
        }
    }

    float3 col = base + caust;
    if ((g_frame.flags & 64u) != 0u) {
        float4 prev = g_accumBuf[idx];
        float w = prev.w + 1.0f;
        float3 merged = (prev.rgb * prev.w + col) / w;
        g_accumBuf[idx] = float4(merged, w);
        g_hdrOut[idx] = float4(merged, 1.0f);
    } else {
        g_hdrOut[idx] = float4(col, 1.0f);
    }
}
