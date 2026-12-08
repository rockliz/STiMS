#include "common.hlsli"

// Trace a single unidirectional path (supports diffuse, ideal/glossy conductor, ideal/glossy dielectric + NEE)
float3 TraceUnidirectionalPath(float3 ro, float3 rd, inout uint rng, bool includeDirectOnDiffuse) {
    float3 L = float3(0, 0, 0);
    float3 beta = float3(1, 1, 1);
    bool prevSpecular = true;

    [loop] for (uint bounce = 0u; bounce < 6u; ++bounce) {
        SurfaceHit h = TraceClosest(ro, rd, 1e-4f, 1e4f);
        if (!h.hit) {
            L += beta * g_frame.envIntensity;
            break;
        }
        GpuMaterial m = g_mats[h.matId];
        bool front = (dot(h.nrm, -rd) >= 0.0f);
        float3 N = front ? h.nrm : -h.nrm;
        float3 wo = -rd;

        if (m.kind == MAT_DIFFUSE) {
            float3 alb = EvalDiffuseAlbedo(m, h.pos);
            if (bounce > 0u || includeDirectOnDiffuse) {
                L += beta * EvalDirectAreaLight(h.pos, N, alb, rng);
            }
            // Indirect diffuse bounce (for reference completeness on walls/reflections)
            if (bounce < 4u) {
                float3 wi = SampleCosineHemisphere(float2(RngNext(rng), RngNext(rng)), N);
                beta *= alb;
                ro = h.pos + N * 1e-4f;
                rd = wi;
                prevSpecular = false;
            } else {
                break;
            }
        } else if (m.kind == MAT_CONDUCTOR) {
            float3 F;
            float3 wi;
            if (m.roughness < 1e-3f) {
                wi = reflect(-wo, N);
                F = FresnelConductorSchlick(max(0.0f, dot(wo, N)), m.albedo);
                prevSpecular = true;
            } else {
                float3 s, t; MakeOnb(N, s, t);
                float3 woLoc = float3(dot(wo, s), dot(wo, t), max(1e-4f, dot(wo, N)));
                float3 hLoc = SampleGgxVndf(float2(RngNext(rng), RngNext(rng)), woLoc, m.roughness);
                float3 H = normalize(hLoc.x * s + hLoc.y * t + hLoc.z * N);
                wi = reflect(-wo, H);
                if (dot(wi, N) <= 0.0f) break;
                float g1 = GgxG1(dot(wi, N), m.roughness);
                F = FresnelConductorSchlick(max(0.0f, dot(wo, H)), m.albedo) * g1;
                prevSpecular = (m.roughness < 0.08f);
            }
            // Direct disk-light intersection check for specular reflection
            float denom = dot(wi, g_frame.light.normal);
            if (denom < -1e-5f) {
                float tL = dot(g_frame.light.pos - h.pos, g_frame.light.normal) / denom;
                if (tL > 1e-4f) {
                    float3 pL = h.pos + tL * wi;
                    if (length(pL - g_frame.light.pos) <= g_frame.light.radius && TraceVisible(h.pos + N * 1e-4f, pL)) {
                        L += beta * F * (g_frame.light.color * g_frame.light.intensity);
                        break;
                    }
                }
            }
            beta *= F;
            ro = h.pos + N * 1e-4f;
            rd = wi;
        } else if (m.kind == MAT_DIELECTRIC) {
            bool thinShell = ((m.flags & 2u) != 0u) || (g_insts[h.instId].chainDepth == 1u);
            float etaI = front ? 1.0f : m.ior;
            float etaT = front ? m.ior : 1.0f;
            float3 H = N;
            if (m.roughness >= 1e-3f) {
                float3 s, t; MakeOnb(N, s, t);
                float3 woLoc = float3(dot(wo, s), dot(wo, t), max(1e-4f, dot(wo, N)));
                float3 hLoc = SampleGgxVndf(float2(RngNext(rng), RngNext(rng)), woLoc, m.roughness);
                H = normalize(hLoc.x * s + hLoc.y * t + hLoc.z * N);
            }
            float F = FresnelDielectric(dot(wo, H), etaI, etaT);
            float3 wi;
            if (RngNext(rng) < F) {
                wi = reflect(-wo, H);
                ro = h.pos + N * 1e-4f;
            } else {
                if (!RefractVec(wo, H, etaI, etaT, wi)) {
                    wi = reflect(-wo, H);
                    ro = h.pos + N * 1e-4f;
                } else {
                    // Notice: in thinShell mode (e.g. water surface or single glass sheet), eta scales radiance by (etaI/etaT)^2
                    // Wait: for camera ray traveling from air (etaI=1) -> water (etaT=1.333) toward light,
                    // light travels water->air, or air->water? In water_pool, light is in air (above) and floor is underwater (below)!
                    // Camera is in air, looking through water onto floor: ray goes air->water->floor->water->air!
                    // For radiance along camera ray (air->water->floor), standard adjoint factor is (etaI/etaT)^2.
                    beta *= m.albedo;
                    ro = h.pos - N * 1e-4f;
                }
            }
            // Check direct hit on disk area light along refracted/reflected ray
            float denom = dot(wi, g_frame.light.normal);
            if (denom < -1e-5f) {
                float tL = dot(g_frame.light.pos - h.pos, g_frame.light.normal) / denom;
                if (tL > 1e-4f) {
                    float3 pL = h.pos + tL * wi;
                    if (length(pL - g_frame.light.pos) <= g_frame.light.radius && TraceVisible(ro, pL)) {
                        L += beta * (g_frame.light.color * g_frame.light.intensity);
                        break;
                    }
                }
            }
            rd = wi;
            prevSpecular = true;
        }
    }
    return L;
}

// ---------------------------------------------------------------------------
// Entry 1: Standard Unidirectional Path Tracing (also used for Direct+Ref base)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_pt(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 11u);

    float3 acc = float3(0, 0, 0);
    uint spp = max(1u, g_frame.spp);
    [loop] for (uint s = 0u; s < spp; ++s) {
        float2 jit = float2(RngNext(rng), RngNext(rng));
        float3 ro, rd;
        GenCameraRay(float2(tid.xy) + jit, g_frame.camPos_fovY, g_frame.camFwd_aspect,
                     g_frame.camRight_pad, g_frame.camUp_pad, g_frame.width, g_frame.height, ro, rd);
        bool inclDirect = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u);
        acc += TraceUnidirectionalPath(ro, rd, rng, inclDirect);
    }
    float3 col = acc / float(spp);
    if ((g_frame.flags & 64u) != 0u) {
        // Accumulate mode (for converged ground truth)
        float4 prev = g_accumBuf[idx];
        float w = prev.w + float(spp);
        float3 merged = (prev.rgb * prev.w + acc) / w;
        g_accumBuf[idx] = float4(merged, w);
        g_hdrOut[idx] = float4(merged, 1.0f);
    } else {
        g_hdrOut[idx] = float4(col, 1.0f);
    }
}

// ---------------------------------------------------------------------------
// Entry 2 & 3: ReSTIR PT (Lin et al., SIGGRAPH 2022) — Reconnection Shift Baseline
// Generates 1-bounce specular/indirect candidate paths from primary diffuse hit x0,
// storing reconnection vertex x1 + radiance in SmsReservoir, then performs
// temporal + spatial Reconnection Shift (pinning x1 fixed in world space!).
// This honestly demonstrates ReSTIR PT's exact failure mode on curved specular/caustic paths!
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_restir_pt_gen(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 37u);

    SmsReservoir r = (SmsReservoir)0;
    r.M = 1.0f;
    if (g.valid == 0u) { g_resSeed[idx] = r; return; }

    GpuMaterial m0 = g_mats[g.matId];
    if (m0.kind != MAT_DIFFUSE) {
        // Direct specular view ray evaluated cleanly
        float3 ro, rd;
        GenCameraRay(float2(tid.xy) + 0.5f, g_frame.camPos_fovY, g_frame.camFwd_aspect,
                     g_frame.camRight_pad, g_frame.camUp_pad, g_frame.width, g_frame.height, ro, rd);
        g_hdrOut[idx] = float4(TraceUnidirectionalPath(ro, rd, rng, true), 1.0f);
        g_resSeed[idx] = r;
        return;
    }

    // Cosine-sample bounce from x0 toward scene (can hit specular caster -> caustic path!)
    float3 wi = SampleCosineHemisphere(float2(RngNext(rng), RngNext(rng)), g.nrm);
    SurfaceHit h1 = TraceClosest(g.pos + g.nrm * 1e-4f, wi, 1e-4f, 1e4f);
    if (h1.hit) {
        // Trace continuation from h1 to get incoming radiance L_i(h1 -> x0)
        float3 L_i = TraceUnidirectionalPath(g.pos + g.nrm * 1e-4f, wi, rng, true);
        //Wait: TraceUnidirectionalPath from x0 along wi already traces h1 and onward!
        float3 f = g.albedo * L_i; // cosine pdf = cos/pi cancels diffuse (alb/pi)*cos!
        float pHat = Luminance(f);
        if (pHat > 1e-6f && isfinite(pHat)) {
            r.x1 = h1.pos;
            r.n1 = h1.nrm;
            r.x2 = L_i;         // store outgoing radiance at x1 for reconnection shift!
            r.inst1 = h1.instId;
            r.detJ = max(1e-4f, abs(dot(h1.nrm, -wi))) / max(1e-6f, h1.t * h1.t); // G1 factor for reconnection Jacobian
            r.chainFlags = 8u | ((g_insts[h1.instId].isCaster != 0u) ? 4u : 0u);
            r.pHat = pHat;
            r.W = 1.0f; // unbiased weight for 1-spp candidate where p_hat == |f| / p_pdf
            r.wSum = pHat;
        }
    }
    g_resSeed[idx] = r;
}

// ReSTIR PT Temporal + Spatial Reconnection Shift (Lin et al. 2022)
[numthreads(8, 8, 1)]
void cs_restir_pt_reuse(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 71u);
    if (g.valid == 0u) { g_hdrOut[idx] = float4(0,0,0,1); return; }
    GpuMaterial m0 = g_mats[g.matId];
    if (m0.kind != MAT_DIFFUSE) return;

    SmsReservoir cur = g_resSeed[idx];
    float3 directL = EvalDirectAreaLight(g.pos, g.nrm, g.albedo, rng);

    // Temporal + 2 spatial reconnection shifts (pinning x1 fixed in world space!)
    // On a curved specular/dielectric caster (chainFlags & 4), pinning x1 violates Snell/Reflection,
    // so the true shifted target pHat drops to 0 (rejecting reuse — exact GRIS unbiased behavior!).
    float wSum = ((cur.chainFlags & 8u) != 0u) ? (cur.pHat * cur.W) : 0.0f;
    float Mtot = cur.M;
    SmsReservoir best = cur;

    int2 offsets[3];
    offsets[0] = int2(0, 0); // temporal
    float a1 = RngNext(rng) * 2.0f * kPi;
    float r1 = 2.0f + RngNext(rng) * 6.0f;
    offsets[1] = int2(round(r1 * cos(a1)), round(r1 * sin(a1)));
    offsets[2] = -offsets[1];

    const uint kTaps = (g_frame.frameIdx == 0u) ? 2u : 3u;
    float mcAcc = 0.0f;
    wSum = 0.0f;
    bool hasBest = false;

    [loop] for (int k = 0; k < 3; ++k) {
        if (k == 0 && g_frame.frameIdx == 0u) continue;
        int2 q;
        SmsReservoir nr;
        if (k == 0) {
            float2 pp = float2(tid.xy) + 0.5f + g.primMv;
            q = int2(floor(pp));
            if (q.x < 0 || q.y < 0 || q.x >= int(g_frame.width) || q.y >= int(g_frame.height)) { mcAcc += 1.0f / float(kTaps); continue; }
            nr = g_resPrev[uint(q.y) * g_frame.width + uint(q.x)];
        } else {
            q = int2(tid.xy) + offsets[k];
            if (q.x < 0 || q.y < 0 || q.x >= int(g_frame.width) || q.y >= int(g_frame.height)) { mcAcc += 1.0f / float(kTaps); continue; }
            nr = g_resSeed[uint(q.y) * g_frame.width + uint(q.x)];
        }
        Mtot += nr.M;
        if ((nr.chainFlags & 8u) != 0u && (nr.chainFlags & 4u) == 0u) {
            float3 toX1 = nr.x1 - g.pos;
            float d2 = dot(toX1, toX1);
            float dist = sqrt(max(1e-6f, d2));
            float3 wi = toX1 / dist;
            float cos0 = dot(wi, g.nrm);
            float cos1 = dot(-wi, nr.n1);
            if (cos0 > 1e-4f && cos1 > 1e-4f && TraceVisible(g.pos + g.nrm * 1e-4f, nr.x1 + nr.n1 * 1e-4f)) {
                float gNew = cos1 / max(1e-6f, d2);
                float jac = clamp(gNew / max(1e-6f, nr.detJ), 0.0f, 10.0f);
                float pHatNew = Luminance(g.albedo * kInvPi * cos0 * nr.x2) * kPi;
                if (pHatNew > 1e-8f) {
                    float m_n = (1.0f / float(kTaps)) * (nr.M * nr.pHat) / max(1e-10f, nr.M * nr.pHat + (cur.M / float(kTaps)) * pHatNew * jac);
                    float w = m_n * pHatNew * jac * nr.W;
                    wSum += w;
                    if (wSum > 0.0f && RngNext(rng) * wSum < w) {
                        best = nr;
                        best.pHat = pHatNew;
                        best.detJ = gNew;
                        hasBest = true;
                    }
                }
            }
        }
        // Canonical Pairwise MIS complement: specular canonical samples cannot be reconnected from neighbor -> m_c = 1!
        if ((cur.chainFlags & 8u) != 0u) {
            if ((cur.chainFlags & 4u) != 0u) {
                mcAcc += 1.0f / float(kTaps);
            } else {
                mcAcc += (1.0f / float(kTaps)) * ((cur.M / float(kTaps)) * cur.pHat) / max(1e-10f, (cur.M / float(kTaps)) * cur.pHat + nr.M * cur.pHat);
            }
        }
    }
    if ((cur.chainFlags & 8u) != 0u) {
        float w_c = mcAcc * cur.pHat * cur.W;
        wSum += w_c;
        if (wSum > 0.0f && RngNext(rng) * wSum < w_c) {
            best = cur;
            hasBest = true;
        }
    }
    best.M = min(Mtot, float(g_frame.maxM));
    best.W = (hasBest && best.pHat > 1e-7f) ? (wSum / best.pHat) : 0.0f;
    if (!hasBest) best.chainFlags = 0u;
    g_resCurr[idx] = best;

    float3 indir = ((best.chainFlags & 8u) != 0u) ? (g.albedo * best.x2 * best.W) : float3(0, 0, 0);
    g_hdrOut[idx] = float4(directL + indir, 1.0f);
}
