#include "common.hlsli"

// ---------------------------------------------------------------------------
// Stochastic Progressive Photon Mapping (SPPM — Hachisuka & Jensen 2009)
// Fair GPU baseline: spatial hash grid of forward caustic photons + Epanechnikov/uniform
// disk kernel gather at radius g_frame.sppmRadius (with progressive shrinking across frames!).
// ---------------------------------------------------------------------------

uint SppmHashCell(int3 c) {
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
    return h & g_frame.sppmGridMask;
}

[numthreads(256, 1, 1)]
void cs_sppm_clear(uint3 tid : SV_DispatchThreadID) {
    uint n = g_frame.sppmGridMask + 1u;
    if (tid.x < n) g_sppmHead[tid.x] = 0xFFFFFFFFu;
}

[numthreads(256, 1, 1)]
void cs_sppm_splat(uint3 tid : SV_DispatchThreadID) {
    uint pid = tid.x;
    if (pid >= g_frame.numPhotons || g_frame.numCasters == 0u) return;

    uint rng = PcgHash(pid ^ (g_frame.frameIdx * 747796405u) ^ (g_frame.seed * 2891336453u));
    uint cIdx = min(g_frame.numCasters - 1u, uint(RngNext(rng) * float(g_frame.numCasters)));
    float pCaster = 1.0f / float(g_frame.numCasters);
    GpuCasterBounds cb = g_casters[cIdx];

    float3 xLightLoc;
    float3 xL = SampleDiskLight(float2(RngNext(rng), RngNext(rng)), g_frame.light, xLightLoc);
    float3 toC = cb.center - xL;
    float distC = length(toC);
    float3 axis = toC / max(1e-6f, distC);
    float sinMax = min(0.999f, (cb.radius * 1.04f) / max(1e-4f, distC));
    float cosMax = sqrt(max(0.0f, 1.0f - sinMax * sinMax));

    float u1 = RngNext(rng), u2 = RngNext(rng);
    float cosT = 1.0f - u1 * (1.0f - cosMax);
    float sinT = sqrt(max(0.0f, 1.0f - cosT * cosT));
    float phi = 2.0f * kPi * u2;
    float3 sA, tA; MakeOnb(axis, sA, tA);
    float3 rd = normalize((sinT * cos(phi)) * sA + (sinT * sin(phi)) * tA + cosT * axis);
    float pOmega = 1.0f / max(1e-8f, 2.0f * kPi * (1.0f - cosMax));
    float cosL = dot(rd, g_frame.light.normal);
    if (cosL <= 1e-5f) return;

    float3 flux = (g_frame.light.color * g_frame.light.intensity) * (g_frame.light.area * cosL) / (pCaster * pOmega * float(g_frame.numPhotons));

    SurfaceHit h1 = TraceClosest(xL + g_frame.light.normal * 1e-4f, rd, 1e-4f, 1e4f);
    if (!h1.hit || h1.instId != cb.instId) return;

    GpuMaterial m1 = g_mats[h1.matId];
    bool front1 = (dot(h1.nrm, -rd) >= 0.0f);
    float3 n1 = front1 ? h1.nrm : -h1.nrm;
    float3 wi1 = -rd;
    float3 nextRo, nextRd;

    if (m1.kind == MAT_CONDUCTOR) {
        if (!front1) return;
        flux *= FresnelConductorSchlick(max(0.0f, dot(wi1, n1)), m1.albedo);
        nextRd = reflect(-wi1, n1);
        nextRo = h1.pos + n1 * 1e-4f;
    } else if (m1.kind == MAT_DIELECTRIC) {
        if (cb.chainDepth == 1u) {
            float etaI = front1 ? 1.0f : m1.ior;
            float etaT = front1 ? m1.ior : 1.0f;
            float F = FresnelDielectric(dot(wi1, n1), etaI, etaT);
            float3 wt;
            if (!RefractVec(wi1, n1, etaI, etaT, wt)) return;
            flux *= (1.0f - F) * m1.albedo;
            nextRd = wt;
            nextRo = h1.pos - n1 * 1e-4f;
        } else {
            if (!front1) return;
            float F_in = FresnelDielectric(dot(wi1, n1), 1.0f, m1.ior);
            float3 wt1;
            if (!RefractVec(wi1, n1, 1.0f, m1.ior, wt1)) return;
            flux *= (1.0f - F_in) * m1.albedo;
            SurfaceHit h2 = TraceClosest(h1.pos - n1 * 2e-4f, wt1, 2e-4f, 1e3f);
            if (!h2.hit || h2.instId != cb.instId) return;
            float3 n2Out = h2.nrm;
            float3 n2Face = (dot(n2Out, -wt1) >= 0.0f) ? n2Out : -n2Out;
            float F_out = FresnelDielectric(dot(-wt1, n2Face), m1.ior, 1.0f);
            float3 wt2;
            if (!RefractVec(-wt1, n2Face, m1.ior, 1.0f, wt2)) return;
            flux *= (1.0f - F_out);
            nextRd = wt2;
            nextRo = h2.pos + n2Out * 2e-4f;
        }
    } else return;

    SurfaceHit hRecv = TraceClosest(nextRo, nextRd, 1e-4f, 1e4f);
    if (!hRecv.hit || g_mats[hRecv.matId].kind != MAT_DIFFUSE) return;

    uint slot;
    InterlockedAdd(g_diag[DIAG_PHOTONS_HIT_PIX], 1u, slot);
    if (slot >= g_frame.numPhotons) return;

    float cellSize = max(1e-3f, g_frame.sppmRadius);
    int3 cell = int3(floor(hRecv.pos / cellSize));
    uint bucket = SppmHashCell(cell);
    uint prevHead;
    InterlockedExchange(g_sppmHead[bucket], slot, prevHead);

    SppmPhoton ph = (SppmPhoton)0;
    ph.pos = hRecv.pos;
    ph.flux = flux;
    ph.nextIdx = prevHead;
    ph.wi = -nextRd;
    g_sppmPhotons[slot] = ph;
}

[numthreads(8, 8, 1)]
void cs_sppm_gather(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 97u);

    if (g.valid == 0u) { g_hdrOut[idx] = float4(0,0,0,1); return; }
    GpuMaterial m0 = g_mats[g.matId];
    if (m0.kind != MAT_DIFFUSE) {
        float3 col = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u) ? ShadeSpecularPrimary(tid.xy, rng) : float3(0, 0, 0);
        g_hdrOut[idx] = float4(col, 1.0f);
        return;
    }

    float R = max(1e-3f, g_frame.sppmRadius);
    float R2 = R * R;
    int3 c0 = int3(floor(g.pos / R));
    float3 sumFlux = float3(0, 0, 0);

    // Search 3x3x3 neighboring hash cells around g.pos
    [loop] for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint bucket = SppmHashCell(c0 + int3(dx, dy, dz));
                uint cur = g_sppmHead[bucket];
                uint guard = 0u;
                while (cur != 0xFFFFFFFFu && guard < 8192u) {
                    SppmPhoton ph = g_sppmPhotons[cur];
                    float3 diff = ph.pos - g.pos;
                    float d2 = dot(diff, diff);
                    if (d2 <= R2 && dot(ph.wi, g.nrm) > 0.0f) {
                        // Cone / Epanechnikov kernel: K(r) = (2 / (pi R^2)) * (1 - r^2 / R^2)
                        float kW = 2.0f * (1.0f - d2 / R2);
                        sumFlux += ph.flux * kW;
                    }
                    cur = ph.nextIdx;
                    guard++;
                }
            }
        }
    }

    float3 caust = (g.albedo * kInvPi) * sumFlux / (kPi * R2);
    float3 direct = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u)
                  ? EvalDirectAreaLight(g.pos, g.nrm, g.albedo, rng) : float3(0, 0, 0);
    g_hdrOut[idx] = float4(direct + caust, 1.0f);
}
