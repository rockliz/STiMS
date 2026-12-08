#include "manifold.hlsli"

// ---------------------------------------------------------------------------
// ReSTIR BDPT-style Forward-Seeded Caustic Reservoirs (Hedstrom et al. 2025/2026 baseline)
// Uses the EXACT SAME fwd_lt.hlsl exact-PDF spark seeder as STiMS!
// Difference isolated cleanly: ReSTIR BDPT shifts caustic light subpaths using
// Hybrid/Reconnection Shift (fixed specular chain or simple rigid reconnection with
// solid-angle tolerance / no differential homotopy manifold surf!), allowing a direct
// apples-to-apples ablation of STiMS's differential manifold continuation!
// ---------------------------------------------------------------------------

// Collect per-pixel sparks from lock-free linked list g_sppmHead[idx] -> g_resSeed[slot]
SmsReservoir CollectPixelSparks(uint idx, inout uint rng) {
    SmsReservoir r = (SmsReservoir)0;
    r.M = 1.0f;
    uint cur = g_sppmHead[idx];
    float wSum = 0.0f;
    uint guard = 0u;
    while (cur != 0xFFFFFFFFu && guard < 64u) {
        SmsReservoir sp = g_resSeed[cur];
        uint nextPtr = sp.inst2; // saved next pointer
        float w = sp.wSum;
        wSum += w;
        if (wSum > 0.0f && RngNext(rng) * wSum < w) {
            r = sp;
            r.inst2 = sp.inst1;
        }
        cur = nextPtr;
        guard++;
    }
    if ((r.chainFlags & 8u) != 0u && r.pHat > 1e-8f) {
        r.wSum = wSum;
        r.W = wSum / r.pHat;
    }
    r.M = 1.0f;
    return r;
}

// Reconnection-only shift (no manifold continuation: tries reconnecting x0_dst -> x1_moved!)
// On a pure delta specular surface, moving x0 or the light breaks Snell/Reflection unless
// the shift is tiny (within angular tolerance) OR we reuse only the light subpath!
// Notice: for glossy/smooth surfaces, reconnection succeeds when |C| < eps_tol; on delta curved
// surfaces, reconnection quickly fails -> exposing the exact 0th-order shift failure!
bool TryReconnectCaustic(float3 x0Dst, float3 n0Dst, SmsReservoir src, bool isTemp, out float3 x1Out, out float3 n1Out, out float3 x2Out, out float detOut) {
    uint cd = src.chainFlags & 3u;
    bool isRefr = ((src.chainFlags & 4u) != 0u);
    float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, src.xLightLoc);
    float3 p1 = isTemp ? MovePointWithInstance(src.x1, src.inst1, true) : src.x1;
    SurfaceHit s1 = SnapToCasterSurface(p1, src.n1, src.inst1, 0.10f);
    if (!s1.hit) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }

    GpuMaterial mat = g_mats[g_insts[src.inst1].matId];
    if (cd == 1u) {
        float etaM = isRefr ? ((dot(x0Dst - s1.pos, s1.nrm) < 0.0f) ? mat.ior : 1.0f) : 1.0f;
        float etaP = isRefr ? ((dot(xL - s1.pos, s1.nrm) < 0.0f) ? mat.ior : 1.0f) : 1.0f;
        HalfVecEval e = EvalHalfVector(x0Dst, s1.pos, xL, s1.nrm, s1.s, s1.tVec, s1.dn_du, s1.dn_dv, etaM, etaP, isRefr, float2(0,0));
        // Without manifold surfing, reconnection only holds if half-vector constraint still nearly holds!
        if (!e.valid || length(e.C) > 8e-3f) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        detOut = abs(e.J_u[0][0] * e.J_u[1][1] - e.J_u[0][1] * e.J_u[1][0]);
        x1Out = s1.pos; n1Out = s1.nrm; x2Out = float3(0,0,0);
        return (detOut > 1e-7f) && TraceVisible(x0Dst + n0Dst * 2e-4f, s1.pos) && TraceVisible(s1.pos, xL);
    } else {
        float3 p2 = isTemp ? MovePointWithInstance(src.x2, src.inst1, true) : src.x2;
        float3 n2h = normalize(p2 - float3(g_insts[src.inst1].model0.w, g_insts[src.inst1].model1.w, g_insts[src.inst1].model2.w));
        SurfaceHit s2 = SnapToCasterSurface(p2, n2h, src.inst1, 0.10f);
        if (!s2.hit) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        HalfVecEval e1 = EvalHalfVector(x0Dst, s1.pos, s2.pos, s1.nrm, s1.s, s1.tVec, s1.dn_du, s1.dn_dv, 1.0f, mat.ior, true, float2(0,0));
        HalfVecEval e2 = EvalHalfVector(s1.pos, s2.pos, xL, s2.nrm, s2.s, s2.tVec, s2.dn_du, s2.dn_dv, mat.ior, 1.0f, true, float2(0,0));
        if (!e1.valid || !e2.valid || sqrt(dot(e1.C,e1.C)+dot(e2.C,e2.C)) > 8e-3f) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        float2x2 B = float2x2(dot(e1.dC_dxn_0, s2.s), dot(e1.dC_dxn_0, s2.tVec),
                              dot(e1.dC_dxn_1, s2.s), dot(e1.dC_dxn_1, s2.tVec));
        float2x2 C = float2x2(dot(e2.dC_dxp_0, s1.s), dot(e2.dC_dxp_0, s1.tVec),
                              dot(e2.dC_dxp_1, s1.s), dot(e2.dC_dxp_1, s1.tVec));
        float2 d1, d2; float det4;
        if (!Solve4x4Schur(e1.J_u, B, C, e2.J_u, float2(0,0), float2(0,0), d1, d2, det4)) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        detOut = abs(det4);
        x1Out = s1.pos; n1Out = s1.nrm; x2Out = s2.pos;
        return (detOut > 1e-7f);
    }
}

// Backward temporal reconnection check (frame t -> frame t-1 in current instance frame) for unbiased Pairwise MIS!
bool TryReconnectCausticBack(float3 x0Prev, float3 n0Prev, SmsReservoir src, out float3 x1Out, out float3 n1Out, out float3 x2Out, out float detOut) {
    uint cd = src.chainFlags & 3u;
    bool isRefr = ((src.chainFlags & 4u) != 0u);
    float3 x1MovedBack = MovePointWithInstance(src.x1, src.inst1, false);
    float3 dObjBack = src.x1 - x1MovedBack;
    float3 xLPrev = EvalDiskLightPoint(g_frame.light.prevPos, g_frame.light.prevNormal, src.xLightLoc) + dObjBack;
    float3 x0InCur = x0Prev + dObjBack;
    SurfaceHit s1 = SnapToCasterSurface(src.x1, src.n1, src.inst1, 0.10f);
    if (!s1.hit) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }

    GpuMaterial mat = g_mats[g_insts[src.inst1].matId];
    if (cd == 1u) {
        float etaM = isRefr ? ((dot(x0InCur - s1.pos, s1.nrm) < 0.0f) ? mat.ior : 1.0f) : 1.0f;
        float etaP = isRefr ? ((dot(xLPrev - s1.pos, s1.nrm) < 0.0f) ? mat.ior : 1.0f) : 1.0f;
        HalfVecEval e = EvalHalfVector(x0InCur, s1.pos, xLPrev, s1.nrm, s1.s, s1.tVec, s1.dn_du, s1.dn_dv, etaM, etaP, isRefr, float2(0,0));
        if (!e.valid || length(e.C) > 8e-3f) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        detOut = abs(e.J_u[0][0] * e.J_u[1][1] - e.J_u[0][1] * e.J_u[1][0]);
        x1Out = s1.pos; n1Out = s1.nrm; x2Out = float3(0,0,0);
        return (detOut > 1e-7f) && TraceVisible(x0InCur + n0Prev * 2e-4f, s1.pos) && TraceVisible(s1.pos, xLPrev);
    } else {
        float3 n2h = normalize(src.x2 - float3(g_insts[src.inst1].model0.w, g_insts[src.inst1].model1.w, g_insts[src.inst1].model2.w));
        SurfaceHit s2 = SnapToCasterSurface(src.x2, n2h, src.inst1, 0.10f);
        if (!s2.hit) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        HalfVecEval e1 = EvalHalfVector(x0InCur, s1.pos, s2.pos, s1.nrm, s1.s, s1.tVec, s1.dn_du, s1.dn_dv, 1.0f, mat.ior, true, float2(0,0));
        HalfVecEval e2 = EvalHalfVector(s1.pos, s2.pos, xLPrev, s2.nrm, s2.s, s2.tVec, s2.dn_du, s2.dn_dv, mat.ior, 1.0f, true, float2(0,0));
        if (!e1.valid || !e2.valid || sqrt(dot(e1.C,e1.C)+dot(e2.C,e2.C)) > 8e-3f) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        float2x2 B = float2x2(dot(e1.dC_dxn_0, s2.s), dot(e1.dC_dxn_0, s2.tVec),
                              dot(e1.dC_dxn_1, s2.s), dot(e1.dC_dxn_1, s2.tVec));
        float2x2 C = float2x2(dot(e2.dC_dxp_0, s1.s), dot(e2.dC_dxp_0, s1.tVec),
                              dot(e2.dC_dxp_1, s1.s), dot(e2.dC_dxp_1, s1.tVec));
        float2 d1, d2; float det4;
        if (!Solve4x4Schur(e1.J_u, B, C, e2.J_u, float2(0,0), float2(0,0), d1, d2, det4)) { x1Out=0; n1Out=0; x2Out=0; detOut=0; return false; }
        detOut = abs(det4);
        x1Out = s1.pos; n1Out = s1.nrm; x2Out = s2.pos;
        return (detOut > 1e-7f);
    }
}

[numthreads(8, 8, 1)]
void cs_bdpt_temp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 211u);

    SmsReservoir sr = CollectPixelSparks(idx, rng);
    if (g.valid == 0u || g_mats[g.matId].kind != MAT_DIFFUSE || g_frame.frameIdx == 0u) {
        g_resTemp[idx] = sr;
        return;
    }
    // On deforming meshes (animated water) without a previous-frame TLAS, temporal MIS cannot
    // evaluate symmetric backward reconnection onto frame t-1's geometry -> fall back cleanly to spatial-only.
    if (g_frame.numCasters > 0u && g_meshes[g_casters[0].meshId].isDeforming != 0u) {
        g_resTemp[idx] = sr;
        return;
    }

    float2 prevPix = float2(tid.xy) + 0.5f + g.primMv;
    int2 pq = int2(floor(prevPix));
    if (pq.x < 0 || pq.y < 0 || pq.x >= int(g_frame.width) || pq.y >= int(g_frame.height)) {
        g_resTemp[idx] = sr;
        return;
    }
    SmsReservoir pr = g_resPrev[uint(pq.y) * g_frame.width + uint(pq.x)];
    float M_c = sr.M;
    float M_n = pr.M;
    float w_n = 0.0f;
    float3 x1n, n1n, x2n; float detn; float phN = 0.0f;

    if ((pr.chainFlags & 8u) != 0u) {
        InterlockedAdd(g_diag[DIAG_TEMP_ATTEMPTS], 1u);
        if (TryReconnectCaustic(g.pos, g.nrm, pr, true, x1n, n1n, x2n, detn)) {
            InterlockedAdd(g_diag[DIAG_TEMP_INV_OK], 1u);
            uint cd = pr.chainFlags & 3u;
            bool isRefr = ((pr.chainFlags & 4u) != 0u);
            uint matId = g_insts[pr.inst1].matId;
            float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, pr.xLightLoc);
            float3 fVal = (cd == 1u)
                ? EvalDeltaM1(g.pos, g.nrm, g.albedo, x1n, n1n, matId, xL, g_frame.light.normal, detn, isRefr)
                : EvalDeltaM2(g.pos, g.nrm, g.albedo, x1n, n1n, x2n, normalize(x2n - float3(g_insts[pr.inst1].model0.w, g_insts[pr.inst1].model1.w, g_insts[pr.inst1].model2.w)), matId, xL, g_frame.light.normal, detn);
            phN = Luminance(fVal);
            if (phN > 1e-8f) {
                float m_n = (M_n * pr.pHat) / max(1e-10f, M_n * pr.pHat + M_c * phN);
                w_n = m_n * phN * pr.W;
            }
        }
    }
    // Exact Pairwise MIS weight m_c for canonical spark: test backward temporal reconnection to frame t-1!
    float m_c = 1.0f;
    if ((sr.chainFlags & 8u) != 0u) {
        float3 x1b, n1b, x2b; float detb;
        if (TryReconnectCausticBack(g.pos, g.nrm, sr, x1b, n1b, x2b, detb)) {
            uint cd = sr.chainFlags & 3u;
            bool isRefr = ((sr.chainFlags & 4u) != 0u);
            uint matId = g_insts[sr.inst1].matId;
            float3 dObjBack = sr.x1 - MovePointWithInstance(sr.x1, sr.inst1, false);
            float3 xLPrev = EvalDiskLightPoint(g_frame.light.prevPos, g_frame.light.prevNormal, sr.xLightLoc) + dObjBack;
            float3 x0Back = g.pos + dObjBack;
            float3 fBack = (cd == 1u)
                ? EvalDeltaM1(x0Back, g.nrm, g.albedo, x1b, n1b, matId, xLPrev, g_frame.light.prevNormal, detb, isRefr)
                : EvalDeltaM2(x0Back, g.nrm, g.albedo, x1b, n1b, x2b, normalize(x2b - float3(g_insts[sr.inst1].model0.w, g_insts[sr.inst1].model1.w, g_insts[sr.inst1].model2.w)), matId, xLPrev, g_frame.light.prevNormal, detb);
            float phBack = Luminance(fBack);
            if (phBack > 1e-8f && isfinite(phBack)) {
                m_c = (M_c * sr.pHat) / max(1e-10f, M_c * sr.pHat + M_n * phBack);
            }
        }
    }
    float w_c = ((sr.chainFlags & 8u) != 0u) ? (m_c * sr.pHat * sr.W) : 0.0f;
    float wTot = w_c + w_n;
    SmsReservoir outR = sr;
    if (wTot > 0.0f && RngNext(rng) * wTot < w_n) {
        outR = pr; outR.x1 = x1n; outR.n1 = n1n; outR.x2 = x2n; outR.detJ = detn; outR.pHat = phN;
        outR.W = wTot / phN;
    } else if (wTot > 0.0f && sr.pHat > 1e-8f) {
        outR.W = wTot / sr.pHat;
    } else {
        outR.chainFlags = 0u; outR.W = 0.0f;
    }
    outR.M = min(M_c + M_n, float(g_frame.maxM));
    g_resTemp[idx] = outR;
}

[numthreads(8, 8, 1)]
void cs_bdpt_spat(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 241u);

    SmsReservoir cr = g_resTemp[idx];
    if (g.valid == 0u || g_mats[g.matId].kind != MAT_DIFFUSE) {
        g_resCurr[idx] = cr;
        return;
    }

    uint taps = max(1u, g_frame.spatialTaps);
    float M_c = cr.M;
    float M_tot = M_c;
    float wSum = 0.0f;
    float mcAcc = 0.0f;
    SmsReservoir chosen = cr;
    bool hasChosen = false;

    [loop] for (uint k = 0u; k < taps; ++k) {
        float ang = (float(k) + RngNext(rng)) * (2.0f * kPi / float(taps));
        float rad = 1.5f + RngNext(rng) * 4.5f;
        int2 q = int2(tid.xy) + int2(round(rad * cos(ang)), round(rad * sin(ang)));
        if (q.x < 0 || q.y < 0 || q.x >= int(g_frame.width) || q.y >= int(g_frame.height)) {
            mcAcc += 1.0f / float(taps);
            continue;
        }
        uint qIdx = uint(q.y) * g_frame.width + uint(q.x);
        GBufPixel gq = g_gbuf[qIdx];
        if (gq.valid == 0u || g_mats[gq.matId].kind != MAT_DIFFUSE) {
            mcAcc += 1.0f / float(taps);
            continue;
        }
        SmsReservoir nr = g_resTemp[qIdx];
        M_tot += nr.M;
        if ((nr.chainFlags & 8u) != 0u) {
            InterlockedAdd(g_diag[DIAG_SPAT_ATTEMPTS], 1u);
            float3 x1n, n1n, x2n; float detn;
            if (TryReconnectCaustic(g.pos, g.nrm, nr, false, x1n, n1n, x2n, detn)) {
                InterlockedAdd(g_diag[DIAG_SPAT_INV_OK], 1u);
                uint cd = nr.chainFlags & 3u;
                bool isRefr = ((nr.chainFlags & 4u) != 0u);
                uint matId = g_insts[nr.inst1].matId;
                float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, nr.xLightLoc);
                float3 fVal = (cd == 1u)
                    ? EvalDeltaM1(g.pos, g.nrm, g.albedo, x1n, n1n, matId, xL, g_frame.light.normal, detn, isRefr)
                    : EvalDeltaM2(g.pos, g.nrm, g.albedo, x1n, n1n, x2n, normalize(x2n - float3(g_insts[nr.inst1].model0.w, g_insts[nr.inst1].model1.w, g_insts[nr.inst1].model2.w)), matId, xL, g_frame.light.normal, detn);
                float phN = Luminance(fVal);
                if (phN > 1e-8f) {
                    float m_n = (1.0f / float(taps)) * (nr.M * nr.pHat) / max(1e-10f, nr.M * nr.pHat + (M_c / float(taps)) * phN);
                    float w_n = m_n * phN * nr.W;
                    wSum += w_n;
                    if (wSum > 0.0f && RngNext(rng) * wSum < w_n) {
                        chosen = nr; chosen.x1 = x1n; chosen.n1 = n1n; chosen.x2 = x2n; chosen.detJ = detn; chosen.pHat = phN;
                        hasChosen = true;
                    }
                }
            }
        }
        // Canonical MIS contribution
        if ((cr.chainFlags & 8u) != 0u) {
            float3 d1, d2, d3; float detc;
            if (TryReconnectCaustic(gq.pos, gq.nrm, cr, false, d1, d2, d3, detc)) {
                uint cd = cr.chainFlags & 3u;
                bool isRefr = ((cr.chainFlags & 4u) != 0u);
                uint matId = g_insts[cr.inst1].matId;
                float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, cr.xLightLoc);
                float3 fC = (cd == 1u)
                    ? EvalDeltaM1(gq.pos, gq.nrm, gq.albedo, d1, d2, matId, xL, g_frame.light.normal, detc, isRefr)
                    : EvalDeltaM2(gq.pos, gq.nrm, gq.albedo, d1, d2, d3, normalize(d3 - float3(g_insts[cr.inst1].model0.w, g_insts[cr.inst1].model1.w, g_insts[cr.inst1].model2.w)), matId, xL, g_frame.light.normal, detc);
                float phC = Luminance(fC);
                mcAcc += (1.0f / float(taps)) * ((M_c / float(taps)) * cr.pHat) / max(1e-10f, (M_c / float(taps)) * cr.pHat + nr.M * phC);
            } else {
                mcAcc += 1.0f / float(taps);
            }
        }
    }

    if ((cr.chainFlags & 8u) != 0u) {
        float w_c = mcAcc * cr.pHat * cr.W;
        wSum += w_c;
        if (wSum > 0.0f && RngNext(rng) * wSum < w_c) {
            chosen = cr;
            hasChosen = true;
        }
    }
    if (hasChosen && wSum > 0.0f && chosen.pHat > 1e-8f) {
        chosen.W = wSum / chosen.pHat;
        chosen.M = min(M_tot, float(g_frame.maxM));
    } else {
        chosen.chainFlags = 0u; chosen.W = 0.0f; chosen.M = min(M_tot, float(g_frame.maxM));
    }
    g_resCurr[idx] = chosen;
}
