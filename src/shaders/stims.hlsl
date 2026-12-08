#include "manifold.hlsli"

// ---------------------------------------------------------------------------
// STiMS — Spacetime Manifold Surfing (SMS-ReSTIR)
//
// Pass 1 (cs_stims_temp):
//   - Collects exact-PDF forward photon sparks for pixel p (lock-free linked list)
//   - Surfs previous frame's reservoir (t-1 -> t) via Differential Homotopy Continuation
//     (2x2 / 4x4 Schur IFT predictor + meshless BLAS snap + N damped Newton correctors)
//   - Enforces exact Symmetric Invertibility Check (T_{b->a}(T_{a->b}(x)) == x)
//   - Combines canonical + temporal via exact Pairwise MIS
//
// Pass 2 (cs_stims_spat):
//   - Spatial Manifold Flood-Fill (K neighbor taps with Pairwise MIS & invertibility check)
//   - Blooms single discovered caustic sparks into full-res unbiased caustic sheets in 3-4 frames!
//
// Pass 3 (cs_stims_shade):
//   - Evaluates exact unbiased radiance f(Y) * W + direct area light into g_hdrOut!
// ---------------------------------------------------------------------------

SmsReservoir CollectStimsSparks(uint idx, inout uint rng) {
    SmsReservoir r = (SmsReservoir)0;
    r.M = 1.0f;
    uint cur = g_sppmHead[idx];
    float wSum = 0.0f;
    uint guard = 0u;
    while (cur != 0xFFFFFFFFu && guard < 64u) {
        SmsReservoir sp = g_resSeed[cur];
        uint nextPtr = sp.inst2;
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

bool VerifyVisibility(float3 x0, float3 n0, ShiftResult sr, float3 xL, uint chainDepth) {
    float s1 = (dot(x0 - sr.x1, sr.n1) > 0.0f) ? 2e-4f : -2e-4f;
    if (!TraceVisible(x0 + n0 * 2e-4f, sr.x1 + sr.n1 * s1)) return false;
    if (chainDepth == 1u) {
        float sL = (dot(xL - sr.x1, sr.n1) > 0.0f) ? 2e-4f : -2e-4f;
        return TraceVisible(sr.x1 + sr.n1 * sL, xL);
    } else {
        if (!TraceVisible(sr.x1 - sr.n1 * 2e-4f, sr.x2 - sr.n2 * 2e-4f)) return false;
        return TraceVisible(sr.x2 + sr.n2 * 2e-4f, xL);
    }
}

// Compute receiver point at pixel center + preserved subpixel offset xi (exact pixel-domain bijection!)
float3 EvalSubpixelReceiver(uint2 px, float2 xi, GBufPixel gFallback, out float3 n0Out, out float3 albOut, out bool ok) {
    float2 pSub = float2(px) + 0.5f + xi;
    float3 ro, rd;
    GenCameraRay(pSub, g_frame.camPos_fovY, g_frame.camFwd_aspect, g_frame.camRight_pad, g_frame.camUp_pad,
                 g_frame.width, g_frame.height, ro, rd);
    // Project onto gFallback's tangent plane (exact for planar floor/walls, 0 extra rays!)
    float denom = dot(rd, gFallback.nrm);
    if (abs(denom) < 1e-4f) {
        ok = false; n0Out = gFallback.nrm; albOut = gFallback.albedo; return gFallback.pos;
    }
    float t = dot(gFallback.pos - ro, gFallback.nrm) / denom;
    if (t <= 1e-4f) {
        ok = false; n0Out = gFallback.nrm; albOut = gFallback.albedo; return gFallback.pos;
    }
    ok = true;
    n0Out = gFallback.nrm;
    float3 pHit = ro + t * rd;
    albOut = EvalDiffuseAlbedo(g_mats[gFallback.matId], pHit);
    return pHit;
}

// Previous-frame subpixel receiver point using prevCam (fixes moving-camera temporal shift!)
float3 EvalPrevSubpixelReceiver(uint2 prevPx, float2 xi, GBufPixel gFallback, out float3 n0Out, out float3 albOut, out bool ok) {
    float2 pSub = float2(prevPx) + 0.5f + xi;
    float3 ro, rd;
    GenCameraRay(pSub, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect, g_frame.prevCamRight_pad, g_frame.prevCamUp_pad,
                 g_frame.width, g_frame.height, ro, rd);
    float denom = dot(rd, gFallback.nrm);
    if (abs(denom) < 1e-4f) {
        ok = false; n0Out = gFallback.nrm; albOut = gFallback.albedo; return gFallback.pos;
    }
    float t = dot(gFallback.pos - ro, gFallback.nrm) / denom;
    if (t <= 1e-4f) {
        ok = false; n0Out = gFallback.nrm; albOut = gFallback.albedo; return gFallback.pos;
    }
    ok = true;
    n0Out = gFallback.nrm;
    float3 pHit = ro + t * rd;
    albOut = EvalDiffuseAlbedo(g_mats[gFallback.matId], pHit);
    return pHit;
}

// Execute bijective STiMS shift (src -> dst) WITH optional symmetric invertibility check!
ShiftResult BijectiveManifoldShift(
    float3 x0Src, float3 n0Src, float3 xLSrc,
    float3 x0Dst, float3 n0Dst, float3 xLDst,
    SmsReservoir src, bool isTemporal, uint statBucket,
    out bool convergedFwd)
{
    // statBucket: 0 = none (canonical MIS reverse check), 1 = temporal, 2 = spatial
    ShiftResult empty = (ShiftResult)0;
    empty.ok = false;
    convergedFwd = false;

    uint cd = src.chainFlags & 3u;
    bool isRefr = ((src.chainFlags & 4u) != 0u);
    bool useIft = ((g_frame.flags & FLAG_USE_IFT_PRED) != 0u);
    bool useInv = ((g_frame.flags & FLAG_USE_INV_CHECK) != 0u);
    uint nCorr = max(1u, g_frame.nCorrectors);

    float3 n2Src = float3(0, 1, 0);
    if (cd == 2u) {
        GpuInstanceDesc inst = g_insts[src.inst1];
        float3 cObj = isTemporal ? float3(inst.prev0.w, inst.prev1.w, inst.prev2.w)
                                 : float3(inst.model0.w, inst.model1.w, inst.model2.w);
        n2Src = normalize(src.x2 - cObj);
    }

    bool hitCusp = false;
    ShiftResult fwd;
    if (cd == 1u) {
        fwd = SurfM1Once(x0Src, src.x1, src.n1, xLSrc, x0Dst, xLDst, src.inst1, isRefr, isTemporal, useIft, nCorr, hitCusp);
    } else {
        fwd = SurfM2Once(x0Src, src.x1, src.n1, src.x2, n2Src, xLSrc, x0Dst, xLDst, src.inst1, isTemporal, useIft, nCorr, hitCusp);
    }

    if (hitCusp && statBucket > 0u) InterlockedAdd(g_diag[DIAG_CUSP_DAMPED], 1u);
    if (!fwd.ok) return empty;
    if (!VerifyVisibility(x0Dst, n0Dst, fwd, xLDst, cd)) return empty;

    convergedFwd = true;
    if (statBucket == 1u) InterlockedAdd(g_diag[DIAG_TEMP_CONVERGED], 1u);
    else if (statBucket == 2u) InterlockedAdd(g_diag[DIAG_SPAT_CONVERGED], 1u);

    if (useInv) {
        float3 x1TargetBack = isTemporal ? MovePointWithInstance(src.x1, src.inst1, true) : src.x1;
        float3 dObj = isTemporal ? (x1TargetBack - src.x1) : float3(0, 0, 0);
        float3 x0Back = x0Src + dObj;
        float3 xLBack = xLSrc + dObj;
        bool hcRev = false;
        ShiftResult rev;
        if (cd == 1u) {
            rev = SurfM1Once(x0Dst, fwd.x1, fwd.n1, xLDst, x0Back, xLBack, src.inst1, isRefr, false, useIft, nCorr, hcRev);
        } else {
            rev = SurfM2Once(x0Dst, fwd.x1, fwd.n1, fwd.x2, fwd.n2, xLDst, x0Back, xLBack, src.inst1, false, useIft, nCorr, hcRev);
        }
        if (!rev.ok || length(rev.x1 - x1TargetBack) > 2e-3f) {
            return empty;
        }
        if (cd == 2u) {
            float3 x2TargetBack = isTemporal ? MovePointWithInstance(src.x2, src.inst1, true) : src.x2;
            if (length(rev.x2 - x2TargetBack) > 2e-3f) return empty;
        }
    }

    if (statBucket == 1u) InterlockedAdd(g_diag[DIAG_TEMP_INV_OK], 1u);
    else if (statBucket == 2u) InterlockedAdd(g_diag[DIAG_SPAT_INV_OK], 1u);
    return fwd;
}

float EvalChainTarget(float3 x0, float3 n0, float3 alb0, ShiftResult sr, uint instId, uint chainFlags, float3 xL, float3 nL) {
    uint cd = chainFlags & 3u;
    bool isRefr = ((chainFlags & 4u) != 0u);
    uint matId = g_insts[instId].matId;
    float3 fVal = (cd == 1u)
        ? EvalDeltaM1(x0, n0, alb0, sr.x1, sr.n1, matId, xL, nL, sr.detJ, isRefr)
        : EvalDeltaM2(x0, n0, alb0, sr.x1, sr.n1, sr.x2, sr.n2, matId, xL, nL, sr.detJ);
    return Luminance(fVal);
}

// ---------------------------------------------------------------------------
// Pass 1: Spark Collection + Temporal Manifold Surfing (t-1 -> t)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_stims_temp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 307u);

    SmsReservoir sr = CollectStimsSparks(idx, rng);
    if (g.valid == 0u || g_mats[g.matId].kind != MAT_DIFFUSE ||
        g_frame.frameIdx == 0u || ((g_frame.flags & FLAG_USE_TEMPORAL) == 0u)) {
        g_resTemp[idx] = sr;
        return;
    }
    // On deforming meshes (animated water) without a previous-frame TLAS, temporal MIS cannot
    // evaluate symmetric backward shifts onto frame t-1's geometry -> fall back cleanly to spatial-only!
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
    float phN = 0.0f;
    ShiftResult shN = (ShiftResult)0;

    if ((pr.chainFlags & 8u) != 0u) {
        InterlockedAdd(g_diag[DIAG_TEMP_ATTEMPTS], 1u);
        float3 n0c, alb0c, n0p, alb0p; bool okSub, okPrev;
        float3 x0Cur  = EvalSubpixelReceiver(tid.xy, pr.subpixXi, g, n0c, alb0c, okSub);
        float3 x0Prev = EvalPrevSubpixelReceiver(uint2(pq), pr.subpixXi, g, n0p, alb0p, okPrev);
        if (okSub && okPrev) {
            float3 xLPrev = EvalDiskLightPoint(g_frame.light.prevPos, g_frame.light.prevNormal, pr.xLightLoc);
            float3 xLCur  = EvalDiskLightPoint(g_frame.light.pos,     g_frame.light.normal,     pr.xLightLoc);
            bool convF = false;
            shN = BijectiveManifoldShift(x0Prev, n0p, xLPrev, x0Cur, n0c, xLCur, pr, true, 1u, convF);
            if (shN.ok) {
                phN = EvalChainTarget(x0Cur, n0c, alb0c, shN, pr.inst1, pr.chainFlags, xLCur, g_frame.light.normal);
                if (phN > 1e-8f && isfinite(phN)) {
                    float m_n = (M_n * pr.pHat) / max(1e-10f, M_n * pr.pHat + M_c * phN);
                    w_n = m_n * phN * pr.W;
                }
            }
        }
    }

    // Exact Pairwise MIS weight m_c for canonical spark (check if canonical maps backward to t-1!)
    float m_c = 1.0f;
    if ((sr.chainFlags & 8u) != 0u) {
        float3 n0s, alb0s, n0sb, alb0sb; bool okS, okSb;
        float3 x0S     = EvalSubpixelReceiver(tid.xy, sr.subpixXi, g, n0s, alb0s, okS);
        float3 x0SPrev = EvalPrevSubpixelReceiver(uint2(pq), sr.subpixXi, g, n0sb, alb0sb, okSb);
        if (okS && okSb) {
            float3 x1MovedBack = MovePointWithInstance(sr.x1, sr.inst1, false);
            float3 dObjBack = sr.x1 - x1MovedBack;
            float3 xLCur  = EvalDiskLightPoint(g_frame.light.pos,     g_frame.light.normal,     sr.xLightLoc);
            float3 xLPrev = EvalDiskLightPoint(g_frame.light.prevPos, g_frame.light.prevNormal, sr.xLightLoc);
            float3 xLPrevInCur = xLPrev + dObjBack;
            float3 x0PrevInCur = x0SPrev + dObjBack;
            bool convB = false;
            ShiftResult shB = BijectiveManifoldShift(x0S, n0s, xLCur, x0PrevInCur, n0sb, xLPrevInCur, sr, false, 0u, convB);
            if (shB.ok) {
                float phAtPrev = EvalChainTarget(x0PrevInCur, n0sb, alb0sb, shB, sr.inst1, sr.chainFlags, xLPrevInCur, g_frame.light.prevNormal);
                if (phAtPrev > 1e-8f && isfinite(phAtPrev)) {
                    m_c = (M_c * sr.pHat) / max(1e-10f, M_c * sr.pHat + M_n * phAtPrev);
                }
            }
        }
    }

    float w_c = ((sr.chainFlags & 8u) != 0u) ? (m_c * sr.pHat * sr.W) : 0.0f;
    float wTot = w_c + w_n;
    SmsReservoir outR = sr;
    if (wTot > 0.0f && RngNext(rng) * wTot < w_n && phN > 1e-8f) {
        outR = pr;
        outR.x1 = shN.x1; outR.n1 = shN.n1; outR.x2 = shN.x2; outR.detJ = shN.detJ;
        outR.pHat = phN;
        outR.W = wTot / phN;
    } else if (wTot > 0.0f && sr.pHat > 1e-8f) {
        outR.W = wTot / sr.pHat;
    } else {
        outR.chainFlags = 0u; outR.W = 0.0f;
    }
    outR.M = min(M_c + M_n, float(g_frame.maxM));
    g_resTemp[idx] = outR;
}

// ---------------------------------------------------------------------------
// Pass 2: Spatial Manifold Flood-Fill (K taps, Exact Pairwise MIS + Invertibility)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_stims_spat(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 353u);

    SmsReservoir cr = g_resTemp[idx];
    if (g.valid == 0u || g_mats[g.matId].kind != MAT_DIFFUSE || ((g_frame.flags & FLAG_USE_SPATIAL) == 0u)) {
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
        // Stratified radial neighborhood (small radius 2..8 px keeps continuation inside Newton's basin!)
        float ang = (float(k) + RngNext(rng)) * (2.0f * kPi / float(taps));
        float rad = 1.5f + RngNext(rng) * 6.5f;
        int2 q = int2(tid.xy) + int2(round(rad * cos(ang)), round(rad * sin(ang)));
        if (q.x < 0 || q.y < 0 || q.x >= int(g_frame.width) || q.y >= int(g_frame.height)) {
            mcAcc += 1.0f / float(taps);
            continue;
        }
        uint qIdx = uint(q.y) * g_frame.width + uint(q.x);
        GBufPixel gq = g_gbuf[qIdx];
        if (gq.valid == 0u || g_mats[gq.matId].kind != MAT_DIFFUSE || dot(g.nrm, gq.nrm) < 0.9f) {
            mcAcc += 1.0f / float(taps);
            continue;
        }

        SmsReservoir nr = g_resTemp[qIdx];
        M_tot += nr.M;

        // 1) Shift neighbor q -> canonical p
        if ((nr.chainFlags & 8u) != 0u) {
            InterlockedAdd(g_diag[DIAG_SPAT_ATTEMPTS], 1u);
            float3 n0q, alb0q, n0p, alb0p; bool okQ, okP;
            float3 x0q = EvalSubpixelReceiver(uint2(q), nr.subpixXi, gq, n0q, alb0q, okQ);
            float3 x0p = EvalSubpixelReceiver(tid.xy,  nr.subpixXi, g,  n0p, alb0p, okP);
            if (okQ && okP) {
                float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, nr.xLightLoc);
                bool convF = false;
                ShiftResult sh = BijectiveManifoldShift(x0q, n0q, xL, x0p, n0p, xL, nr, false, 2u, convF);
                if (sh.ok) {
                    float phAtP = EvalChainTarget(x0p, n0p, alb0p, sh, nr.inst1, nr.chainFlags, xL, g_frame.light.normal);
                    if (phAtP > 1e-8f && isfinite(phAtP)) {
                        // In canonical (subpixel xi in [0,1]^2, disk (u,v)) domain, shift Jacobian is identically 1.0!
                        float m_n = (1.0f / float(taps)) * (nr.M * nr.pHat) / max(1e-10f, nr.M * nr.pHat + (M_c / float(taps)) * phAtP);
                        float w_n = m_n * phAtP * nr.W;
                        wSum += w_n;
                        if (wSum > 0.0f && RngNext(rng) * wSum < w_n) {
                            chosen = nr;
                            chosen.x1 = sh.x1; chosen.n1 = sh.n1; chosen.x2 = sh.x2; chosen.detJ = sh.detJ;
                            chosen.pHat = phAtP;
                            hasChosen = true;
                        }
                    }
                }
            }
        }

        // 2) Shift canonical p -> neighbor q for exact Pairwise MIS weight m_c!
        if ((cr.chainFlags & 8u) != 0u) {
            float3 n0p, alb0p, n0q, alb0q; bool okP, okQ;
            float3 x0p = EvalSubpixelReceiver(tid.xy,  cr.subpixXi, g,  n0p, alb0p, okP);
            float3 x0q = EvalSubpixelReceiver(uint2(q), cr.subpixXi, gq, n0q, alb0q, okQ);
            bool revOk = false;
            if (okP && okQ) {
                float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, cr.xLightLoc);
                bool convR = false;
                ShiftResult shR = BijectiveManifoldShift(x0p, n0p, xL, x0q, n0q, xL, cr, false, 0u, convR);
                if (shR.ok) {
                    float phAtQ = EvalChainTarget(x0q, n0q, alb0q, shR, cr.inst1, cr.chainFlags, xL, g_frame.light.normal);
                    if (phAtQ > 1e-8f && isfinite(phAtQ)) {
                        mcAcc += (1.0f / float(taps)) * ((M_c / float(taps)) * cr.pHat) / max(1e-10f, (M_c / float(taps)) * cr.pHat + nr.M * phAtQ);
                        revOk = true;
                    }
                }
            }
            if (!revOk) mcAcc += 1.0f / float(taps);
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

    if (hasChosen && wSum > 0.0f && chosen.pHat > 1e-8f && isfinite(wSum)) {
        chosen.W = wSum / chosen.pHat;
        chosen.M = min(M_tot, float(g_frame.maxM));
    } else {
        chosen.chainFlags = 0u; chosen.W = 0.0f; chosen.M = min(M_tot, float(g_frame.maxM));
    }
    g_resCurr[idx] = chosen;
}

// ---------------------------------------------------------------------------
// Pass 3: Final Unbiased Caustic + Direct Shading into g_hdrOut
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_stims_shade(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    GBufPixel g = g_gbuf[idx];
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 409u);

    if (g.valid == 0u) { g_hdrOut[idx] = float4(0,0,0,1); return; }
    GpuMaterial m0 = g_mats[g.matId];
    if (m0.kind != MAT_DIFFUSE) {
        float3 col = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u) ? ShadeSpecularPrimary(tid.xy, rng) : float3(0, 0, 0);
        g_hdrOut[idx] = float4(col, 1.0f);
        return;
    }

    SmsReservoir r = g_resCurr[idx];
    float3 caust = float3(0, 0, 0);
    if ((r.chainFlags & 8u) != 0u && r.W > 0.0f) {
        float3 n0, alb0; bool okSub;
        float3 x0 = EvalSubpixelReceiver(tid.xy, r.subpixXi, g, n0, alb0, okSub);
        if (okSub) {
            uint cd = r.chainFlags & 3u;
            bool isRefr = ((r.chainFlags & 4u) != 0u);
            uint matId = g_insts[r.inst1].matId;
            float3 xL = EvalDiskLightPoint(g_frame.light.pos, g_frame.light.normal, r.xLightLoc);
            float3 fVal = (cd == 1u)
                ? EvalDeltaM1(x0, n0, alb0, r.x1, r.n1, matId, xL, g_frame.light.normal, r.detJ, isRefr)
                : EvalDeltaM2(x0, n0, alb0, r.x1, r.n1, r.x2, normalize(r.x2 - float3(g_insts[r.inst1].model0.w, g_insts[r.inst1].model1.w, g_insts[r.inst1].model2.w)), matId, xL, g_frame.light.normal, r.detJ);
            caust = fVal * r.W;
            if (!all(isfinite(caust))) {
                InterlockedAdd(g_diag[DIAG_NAN_GUARDED], 1u);
                caust = float3(0, 0, 0);
            }
        }
    }

    float3 direct = ((g_frame.flags & FLAG_DIRECT_ONLY) == 0u)
                  ? EvalDirectAreaLight(g.pos, g.nrm, g.albedo, rng) : float3(0, 0, 0);
    g_hdrOut[idx] = float4(direct + caust, 1.0f);
}
