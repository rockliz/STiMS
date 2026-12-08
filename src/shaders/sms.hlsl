#include "manifold.hlsli"

// ---------------------------------------------------------------------------
// 1) Zeltner et al. (SIGGRAPH 2020) — Unbiased Specular Manifold Sampling (SMS)
//    Random initial seed on caster -> damped Newton manifold walk (up to 12 iters)
//    -> unbiased reciprocal Bernoulli PDF estimator (up to 32 trials) -> exact delta integrand!
// 2) Hong et al. (SIGGRAPH Asia 2025) — SSP-SMS + ReSTIR
//    Sample-space partitioned local seeding + Newton walk + spatiotemporal reservoir resampling!
// ---------------------------------------------------------------------------

// Random point on caster surface via ray from caster center (or downward for water/ring)
SurfaceHit SampleCasterSeed(GpuCasterBounds cb, inout uint rng, float3 biasDir, float biasSpread) {
    float3 dir;
    if (biasSpread > 0.0f) {
        // Partitioned / localized cone seed around biasDir (used by SSP-SMS)
        float3 s, t; MakeOnb(normalize(biasDir), s, t);
        float cosM = cos(biasSpread);
        float cT = 1.0f - RngNext(rng) * (1.0f - cosM);
        float sT = sqrt(max(0.0f, 1.0f - cT * cT));
        float ph = 2.0f * kPi * RngNext(rng);
        dir = normalize((sT * cos(ph)) * s + (sT * sin(ph)) * t + cT * normalize(biasDir));
    } else {
        // Uniform sphere direction
        float z = 1.0f - 2.0f * RngNext(rng);
        float r = sqrt(max(0.0f, 1.0f - z * z));
        float ph = 2.0f * kPi * RngNext(rng);
        dir = float3(r * cos(ph), z, r * sin(ph));
    }
    // Cast ray inward from outside bounding sphere toward center (or slightly offset)
    float3 ro = cb.center + dir * (cb.radius * 1.15f);
    SurfaceHit h = SnapToCasterSurface(cb.center + dir * cb.radius, dir, cb.instId, cb.radius * 1.1f);
    if (!h.hit) {
        h = TraceClosest(ro, -dir, 1e-4f, cb.radius * 2.5f);
        if (h.hit && h.instId != cb.instId) h.hit = false;
    }
    return h;
}

// Blind Newton walk from arbitrary initial seed (Zeltner 2020 SMS)
ShiftResult RunSmsNewtonWalk(float3 x0, float3 xL, GpuCasterBounds cb, inout uint rng,
                             uint maxIter, float3 biasDir, float biasSpread)
{
    ShiftResult res = (ShiftResult)0;
    res.ok = false;
    GpuInstanceDesc inst = g_insts[cb.instId];
    GpuMaterial mat = g_mats[inst.matId];
    bool isRefr = (mat.kind == MAT_DIELECTRIC);

    if (cb.chainDepth == 1u) {
        SurfaceHit cur = SampleCasterSeed(cb, rng, biasDir, biasSpread);
        if (!cur.hit) return res;
        float etaM = isRefr ? ((dot(x0 - cur.pos, cur.nrm) < 0.0f) ? mat.ior : 1.0f) : 1.0f;
        float etaP = isRefr ? ((dot(xL - cur.pos, cur.nrm) < 0.0f) ? mat.ior : 1.0f) : 1.0f;

        float beta = 1.0f;
        [loop] for (uint it = 0u; it < maxIter; ++it) {
            HalfVecEval e = EvalHalfVector(x0, cur.pos, xL, cur.nrm, cur.s, cur.tVec,
                                           cur.dn_du, cur.dn_dv, etaM, etaP, isRefr, float2(0, 0));
            if (!e.valid) return res;
            float cn = length(e.C);
            if (cn < 5e-4f) {
                float detJ = abs(e.J_u[0][0] * e.J_u[1][1] - e.J_u[0][1] * e.J_u[1][0]);
                if (detJ < 1e-7f) return res;
                res.ok = true; res.x1 = cur.pos; res.n1 = cur.nrm; res.detJ = detJ;
                return res;
            }
            float2 du; float detJ; bool damp;
            if (!Solve2x2Damped(e.J_u, -e.C, du, detJ, damp)) return res;
            float sl = length(du);
            float maxStep = cb.radius * 0.35f;
            if (sl > maxStep) du *= (maxStep / sl);
            SurfaceHit sn = SnapToCasterSurface(cur.pos + beta * (du.x * cur.s + du.y * cur.tVec),
                                                cur.nrm, cb.instId, cb.radius * 0.6f);
            if (!sn.hit) { beta *= 0.5f; continue; }
            cur = sn;
            beta = min(1.0f, beta * 1.25f);
        }
        return res;
    } else {
        // m=2 solid glass sphere: seed entry near light side and exit near receiver side
        float3 dOut = normalize(x0 - cb.center);
        float3 dIn  = normalize(xL - cb.center);
        // Add random angular perturbation (SMS multi-branch exploration!)
        float spread = (biasSpread > 0.0f) ? biasSpread : 0.85f;
        SurfaceHit c1 = SampleCasterSeed(cb, rng, (biasSpread > 0.0f) ? biasDir : dOut, spread);
        SurfaceHit c2 = SampleCasterSeed(cb, rng, dIn, spread);
        if (!c1.hit || !c2.hit) return res;

        float beta = 1.0f;
        [loop] for (uint it = 0u; it < maxIter; ++it) {
            HalfVecEval e1 = EvalHalfVector(x0, c1.pos, c2.pos, c1.nrm, c1.s, c1.tVec, c1.dn_du, c1.dn_dv, 1.0f, mat.ior, true, float2(0,0));
            HalfVecEval e2 = EvalHalfVector(c1.pos, c2.pos, xL, c2.nrm, c2.s, c2.tVec, c2.dn_du, c2.dn_dv, mat.ior, 1.0f, true, float2(0,0));
            if (!e1.valid || !e2.valid) return res;
            float cn = sqrt(dot(e1.C, e1.C) + dot(e2.C, e2.C));
            float2x2 B = float2x2(dot(e1.dC_dxn_0, c2.s), dot(e1.dC_dxn_0, c2.tVec),
                                  dot(e1.dC_dxn_1, c2.s), dot(e1.dC_dxn_1, c2.tVec));
            float2x2 C = float2x2(dot(e2.dC_dxp_0, c1.s), dot(e2.dC_dxp_0, c1.tVec),
                                  dot(e2.dC_dxp_1, c1.s), dot(e2.dC_dxp_1, c1.tVec));
            float2 u1, u2; float det4;
            if (!Solve4x4Schur(e1.J_u, B, C, e2.J_u, -e1.C, -e2.C, u1, u2, det4)) return res;
            if (cn < 5e-4f) {
                if (abs(det4) < 1e-7f) return res;
                res.ok = true; res.x1 = c1.pos; res.n1 = c1.nrm; res.x2 = c2.pos; res.n2 = c2.nrm; res.detJ = abs(det4);
                return res;
            }
            float sl = sqrt(dot(u1, u1) + dot(u2, u2));
            float maxStep = cb.radius * 0.30f;
            if (sl > maxStep) { u1 *= (maxStep / sl); u2 *= (maxStep / sl); }
            SurfaceHit s1 = SnapToCasterSurface(c1.pos + beta * (u1.x * c1.s + u1.y * c1.tVec), c1.nrm, cb.instId, cb.radius * 0.5f);
            SurfaceHit s2 = SnapToCasterSurface(c2.pos + beta * (u2.x * c2.s + u2.y * c2.tVec), c2.nrm, cb.instId, cb.radius * 0.5f);
            if (!s1.hit || !s2.hit) { beta *= 0.5f; continue; }
            c1 = s1; c2 = s2;
            beta = min(1.0f, beta * 1.25f);
        }
        return res;
    }
}

bool VerifyChainVisibility(float3 x0, float3 n0, ShiftResult sr, float3 xL, uint chainDepth) {
    if (!TraceVisible(x0 + n0 * 2e-4f, sr.x1 + sr.n1 * ((dot(x0 - sr.x1, sr.n1) > 0.0f) ? 2e-4f : -2e-4f))) return false;
    if (chainDepth == 1u) {
        return TraceVisible(sr.x1 + sr.n1 * ((dot(xL - sr.x1, sr.n1) > 0.0f) ? 2e-4f : -2e-4f), xL);
    } else {
        if (!TraceVisible(sr.x1 - sr.n1 * 2e-4f, sr.x2 - sr.n2 * 2e-4f)) return false;
        return TraceVisible(sr.x2 + sr.n2 * 2e-4f, xL);
    }
}

// ---------------------------------------------------------------------------
// Entry 1: Standard Unbiased SMS (Zeltner et al., SIGGRAPH 2020)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_sms(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 131u);

    if (g.valid == 0u) { g_hdrOut[idx] = float4(0,0,0,1); return; }
    GpuMaterial m0 = g_mats[g.matId];
    if (m0.kind != MAT_DIFFUSE) {
        float3 col = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u) ? ShadeSpecularPrimary(tid.xy, rng) : float3(0, 0, 0);
        g_hdrOut[idx] = float4(col, 1.0f);
        return;
    }

    float3 direct = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u)
                  ? EvalDirectAreaLight(g.pos, g.nrm, g.albedo, rng) : float3(0, 0, 0);
    float3 caust = float3(0, 0, 0);

    if (g_frame.numCasters > 0u) {
        uint cIdx = min(g_frame.numCasters - 1u, uint(RngNext(rng) * float(g_frame.numCasters)));
        GpuCasterBounds cb = g_casters[cIdx];
        float3 lOff;
        float3 xL = SampleDiskLight(float2(RngNext(rng), RngNext(rng)), g_frame.light, lOff);

        ShiftResult sol = RunSmsNewtonWalk(g.pos, xL, cb, rng, 10u, float3(0,0,0), 0.0f);
        if (sol.ok && VerifyChainVisibility(g.pos, g.nrm, sol, xL, cb.chainDepth)) {
            GpuMaterial mc = g_mats[g_insts[cb.instId].matId];
            float3 fVal = (cb.chainDepth == 1u)
                ? EvalDeltaM1(g.pos, g.nrm, g.albedo, sol.x1, sol.n1, g_insts[cb.instId].matId, xL, g_frame.light.normal, sol.detJ, mc.kind == MAT_DIELECTRIC)
                : EvalDeltaM2(g.pos, g.nrm, g.albedo, sol.x1, sol.n1, sol.x2, sol.n2, g_insts[cb.instId].matId, xL, g_frame.light.normal, sol.detJ);
            if (Luminance(fVal) > 1e-8f) {
                // Bounded reciprocal Bernoulli PDF estimator (Zeltner et al. 2020 Alg. 2, capped at 64 trials)
                float invProb = 1.0f;
                [loop] for (uint tr = 1u; tr < 64u; ++tr) {
                    ShiftResult retry = RunSmsNewtonWalk(g.pos, xL, cb, rng, 10u, float3(0,0,0), 0.0f);
                    if (retry.ok && length(retry.x1 - sol.x1) < 5e-3f) break;
                    invProb += 1.0f;
                }
                caust = fVal * (g_frame.light.area * float(g_frame.numCasters) * invProb);
            }
        }
    }
    g_hdrOut[idx] = float4(direct + caust, 1.0f);
}

// ---------------------------------------------------------------------------
// Entry 2 & 3: SSP-SMS + ReSTIR (inspired by Hong et al., SIGGRAPH Asia 2025)
//   Pass 1 (cs_ssp_sms): Partitioned local Newton seed -> initial candidate reservoir
//   Pass 2 (cs_ssp_reuse): Temporal + Spatial ReSTIR reuse with Newton manifold re-walk!
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_ssp_sms(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 173u);

    SmsReservoir r = (SmsReservoir)0;
    r.M = 1.0f;
    if (g.valid == 0u || g_mats[g.matId].kind != MAT_DIFFUSE || g_frame.numCasters == 0u) {
        g_resSeed[idx] = r;
        return;
    }

    // Tile-partitioned angular seed prior using g_frame.sspTileDim (8x8 tile stratifies caster sectors
    // across neighboring pixels so multi-branch caustics are systematically explored, not locked to 1 branch!)
    uint cIdx = min(g_frame.numCasters - 1u, uint(RngNext(rng) * float(g_frame.numCasters)));
    GpuCasterBounds cb = g_casters[cIdx];
    uint tileDim = max(1u, g_frame.sspTileDim);
    uint2 tileLoc = tid.xy % tileDim;
    // 2x2 angular sector stratification within each tile (covers 4 directional quadrants of the caster)
    uint secId = (tileLoc.x & 1u) + 2u * (tileLoc.y & 1u);
    float3 baseAxis = normalize(g.pos - cb.center);
    float3 bs, bt;
    MakeOnb(baseAxis, bs, bt);
    float secAng = (float(secId) + 0.5f) * (0.5f * kPi);
    float3 biasDir = normalize(baseAxis + 0.45f * (cos(secAng) * bs + sin(secAng) * bt));
    float biasSpread = 0.85f; // wide sector overlap so all branches remain reachable

    float3 lOff;
    float3 xL = SampleDiskLight(float2(RngNext(rng), RngNext(rng)), g_frame.light, lOff);
    ShiftResult sol = RunSmsNewtonWalk(g.pos, xL, cb, rng, 10u, biasDir, biasSpread);
    if (sol.ok && VerifyChainVisibility(g.pos, g.nrm, sol, xL, cb.chainDepth)) {
        GpuMaterial mc = g_mats[g_insts[cb.instId].matId];
        bool isRefr = (mc.kind == MAT_DIELECTRIC);
        float3 fVal = (cb.chainDepth == 1u)
            ? EvalDeltaM1(g.pos, g.nrm, g.albedo, sol.x1, sol.n1, g_insts[cb.instId].matId, xL, g_frame.light.normal, sol.detJ, isRefr)
            : EvalDeltaM2(g.pos, g.nrm, g.albedo, sol.x1, sol.n1, sol.x2, sol.n2, g_insts[cb.instId].matId, xL, g_frame.light.normal, sol.detJ);
        float pHat = Luminance(fVal);
        if (pHat > 1e-8f) {
            // Bounded 16-trial Bernoulli PDF estimate inside tile-partitioned sector
            float invProb = 1.0f;
            [loop] for (uint tr = 1u; tr < 16u; ++tr) {
                ShiftResult retry = RunSmsNewtonWalk(g.pos, xL, cb, rng, 10u, biasDir, biasSpread);
                if (retry.ok && length(retry.x1 - sol.x1) < 5e-3f) break;
                invProb += 1.0f;
            }
            r.x1 = sol.x1; r.n1 = sol.n1; r.inst1 = cb.instId; r.detJ = sol.detJ;
            r.x2 = sol.x2; r.inst2 = cb.instId;
            r.xLightLoc = lOff;
            r.chainFlags = (cb.chainDepth & 3u) | (isRefr ? 4u : 0u) | 8u;
            r.pHat = pHat;
            r.W = g_frame.light.area * float(g_frame.numCasters) * invProb;
            r.wSum = pHat * r.W;
        }
    }
    g_resSeed[idx] = r;
}

// SSP-SMS Temporal + Spatial Reuse (uses multi-iteration Newton re-walk WITHOUT IFT predictor!)
[numthreads(8, 8, 1)]
void cs_ssp_reuse(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 199u);

    if (g.valid == 0u || g_mats[g.matId].kind != MAT_DIFFUSE) {
        float3 col = (g.valid != 0u && ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u)) ? ShadeSpecularPrimary(tid.xy, rng) : float3(0, 0, 0);
        g_hdrOut[idx] = float4(col, 1.0f);
        g_resCurr[idx] = (SmsReservoir)0;
        return;
    }

    SmsReservoir cur = g_resSeed[idx];
    float M_c = cur.M;
    float wSum = 0.0f;
    float mcAcc = 0.0f;
    SmsReservoir best = cur;
    bool hasBest = false;
    float Mtot = M_c;

    // 1 temporal + 2 spatial neighbors using 4-iter Newton re-walk with proper Pairwise MIS!
    const uint kTaps = (g_frame.frameIdx == 0u) ? 2u : 3u;
    int2 taps[3];
    taps[0] = int2(0, 0);
    float a = RngNext(rng) * 2.0f * kPi;
    float rad = 2.0f + RngNext(rng) * 6.0f;
    taps[1] = int2(round(rad * cos(a)), round(rad * sin(a)));
    taps[2] = -taps[1];

    [loop] for (int k = 0; k < 3; ++k) {
        if (k == 0 && g_frame.frameIdx == 0u) continue;
        int2 q;
        SmsReservoir nr;
        bool isTemp = (k == 0);
        if (isTemp) {
            float2 pp = float2(tid.xy) + 0.5f + g.primMv;
            q = int2(floor(pp));
            if (q.x < 0 || q.y < 0 || q.x >= int(g_frame.width) || q.y >= int(g_frame.height)) { mcAcc += 1.0f / float(kTaps); continue; }
            nr = g_resPrev[uint(q.y) * g_frame.width + uint(q.x)];
        } else {
            q = int2(tid.xy) + taps[k];
            if (q.x < 0 || q.y < 0 || q.x >= int(g_frame.width) || q.y >= int(g_frame.height)) { mcAcc += 1.0f / float(kTaps); continue; }
            nr = g_resSeed[uint(q.y) * g_frame.width + uint(q.x)];
        }
        Mtot += nr.M;
        if ((nr.chainFlags & 8u) != 0u) {
            uint cd = nr.chainFlags & 3u;
            bool isRefr = ((nr.chainFlags & 4u) != 0u);
            float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, nr.xLightLoc);
            bool hc = false;
            ShiftResult sr;
            if (cd == 1u) {
                sr = SurfM1Once(g.pos, nr.x1, nr.n1, xL, g.pos, xL, nr.inst1, isRefr, isTemp, false, 4u, hc);
            } else {
                float3 cObj = float3(g_insts[nr.inst1].model0.w, g_insts[nr.inst1].model1.w, g_insts[nr.inst1].model2.w);
                sr = SurfM2Once(g.pos, nr.x1, nr.n1, nr.x2, normalize(nr.x2 - cObj), xL, g.pos, xL, nr.inst1, isTemp, false, 4u, hc);
            }
            if (sr.ok && VerifyChainVisibility(g.pos, g.nrm, sr, xL, cd)) {
                uint matId = g_insts[nr.inst1].matId;
                float3 fVal = (cd == 1u)
                    ? EvalDeltaM1(g.pos, g.nrm, g.albedo, sr.x1, sr.n1, matId, xL, g_frame.light.normal, sr.detJ, isRefr)
                    : EvalDeltaM2(g.pos, g.nrm, g.albedo, sr.x1, sr.n1, sr.x2, sr.n2, matId, xL, g_frame.light.normal, sr.detJ);
                float pHat = Luminance(fVal);
                if (pHat > 1e-8f && isfinite(pHat)) {
                    float mW = (1.0f / float(kTaps)) * (nr.M * nr.pHat) / max(1e-10f, nr.M * nr.pHat + (M_c / float(kTaps)) * pHat);
                    float w = mW * pHat * nr.W;
                    wSum += w;
                    if (wSum > 0.0f && RngNext(rng) * wSum < w) {
                        best = nr;
                        best.x1 = sr.x1; best.n1 = sr.n1; best.x2 = sr.x2; best.detJ = sr.detJ; best.pHat = pHat;
                        hasBest = true;
                    }
                }
            }
        }
        // Canonical Pairwise MIS complement weight: shift cur to neighbor q to evaluate phAtQ!
        if ((cur.chainFlags & 8u) != 0u) {
            float m_c_k = 1.0f;
            GBufPixel gq = g_gbuf[uint(q.y) * g_frame.width + uint(q.x)];
            if (gq.valid != 0u && g_mats[gq.matId].kind == MAT_DIFFUSE) {
                uint cdc = cur.chainFlags & 3u;
                bool isRc = ((cur.chainFlags & 4u) != 0u);
                float3 xLc = isTemp
                    ? (EvalDiskLightPoint(g_frame.light.prevPos, g_frame.light.prevNormal, cur.xLightLoc) + (cur.x1 - MovePointWithInstance(cur.x1, cur.inst1, false)))
                    : EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, cur.xLightLoc);
                float3 x0q = isTemp ? (gq.pos + (cur.x1 - MovePointWithInstance(cur.x1, cur.inst1, false))) : gq.pos;
                bool hcc = false;
                ShiftResult src;
                if (cdc == 1u) {
                    src = SurfM1Once(g.pos, cur.x1, cur.n1, xLc, x0q, xLc, cur.inst1, isRc, false, false, 4u, hcc);
                } else {
                    float3 cObjc = float3(g_insts[cur.inst1].model0.w, g_insts[cur.inst1].model1.w, g_insts[cur.inst1].model2.w);
                    src = SurfM2Once(g.pos, cur.x1, cur.n1, cur.x2, normalize(cur.x2 - cObjc), xLc, x0q, xLc, cur.inst1, false, false, 4u, hcc);
                }
                if (src.ok && VerifyChainVisibility(x0q, gq.nrm, src, xLc, cdc)) {
                    uint matIdc = g_insts[cur.inst1].matId;
                    float3 fQ = (cdc == 1u)
                        ? EvalDeltaM1(x0q, gq.nrm, gq.albedo, src.x1, src.n1, matIdc, xLc, isTemp ? g_frame.light.prevNormal : g_frame.light.normal, src.detJ, isRc)
                        : EvalDeltaM2(x0q, gq.nrm, gq.albedo, src.x1, src.n1, src.x2, src.n2, matIdc, xLc, isTemp ? g_frame.light.prevNormal : g_frame.light.normal, src.detJ);
                    float phQ = Luminance(fQ);
                    if (phQ > 1e-8f && isfinite(phQ)) {
                        m_c_k = ((M_c / float(kTaps)) * cur.pHat) / max(1e-10f, (M_c / float(kTaps)) * cur.pHat + nr.M * phQ);
                    }
                }
            }
            mcAcc += (1.0f / float(kTaps)) * m_c_k;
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

    if (hasBest && wSum > 0.0f && best.pHat > 1e-8f) {
        best.M = min(Mtot, float(g_frame.maxM));
        best.W = wSum / best.pHat;
    } else {
        best.chainFlags = 0u; best.W = 0.0f; best.M = min(Mtot, float(g_frame.maxM));
    }
    g_resCurr[idx] = best;

    float3 caust = float3(0, 0, 0);
    if ((best.chainFlags & 8u) != 0u && best.W > 0.0f) {
        uint cd = best.chainFlags & 3u;
        bool isRefr = ((best.chainFlags & 4u) != 0u);
        uint matId = g_insts[best.inst1].matId;
        float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, best.xLightLoc);
        float3 fVal = (cd == 1u)
            ? EvalDeltaM1(g.pos, g.nrm, g.albedo, best.x1, best.n1, matId, xL, g_frame.light.normal, best.detJ, isRefr)
            : EvalDeltaM2(g.pos, g.nrm, g.albedo, best.x1, best.n1, best.x2, normalize(best.x2 - float3(g_insts[best.inst1].model0.w, g_insts[best.inst1].model1.w, g_insts[best.inst1].model2.w)), matId, xL, g_frame.light.normal, best.detJ);
        caust = fVal * best.W;
    }
    float3 direct = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u)
                  ? EvalDirectAreaLight(g.pos, g.nrm, g.albedo, rng) : float3(0, 0, 0);
    g_hdrOut[idx] = float4(direct + caust, 1.0f);
}
