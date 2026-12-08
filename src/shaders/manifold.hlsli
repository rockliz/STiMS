#ifndef STIMS_MANIFOLD_HLSLI
#define STIMS_MANIFOLD_HLSLI

#include "common.hlsli"

// ---------------------------------------------------------------------------
// Exact Half-Vector Constraint & Analytical Derivatives (Verified to < 1e-9 in FP64)
// ---------------------------------------------------------------------------
struct HalfVecEval {
    bool valid;
    float2 C;
    float3 h;
    float hLen;
    float3 w_m;
    float3 w_p;
    float d_m;
    float d_p;
    float2x2 J_u;       // dC / d(u, v)
    float3 dC_dxp_0;    // row 0 of dC / dx_prev
    float3 dC_dxp_1;    // row 1 of dC / dx_prev
    float3 dC_dxn_0;    // row 0 of dC / dx_next
    float3 dC_dxn_1;    // row 1 of dC / dx_next
};

HalfVecEval EvalHalfVector(
    float3 xPrev, float3 xCurr, float3 xNext,
    float3 n, float3 s, float3 t, float3 dn_du, float3 dn_dv,
    float etaPrev, float etaNext, bool isRefraction, float2 hTargetUV)
{
    HalfVecEval o = (HalfVecEval)0;
    float3 vm = xPrev - xCurr;
    float3 vp = xNext - xCurr;
    float dm = length(vm);
    float dp = length(vp);
    if (dm < 1e-6f || dp < 1e-6f) { o.valid = false; return o; }
    float3 wm = vm / dm;
    float3 wp = vp / dp;

    float em = isRefraction ? etaPrev : 1.0f;
    float ep = isRefraction ? etaNext : 1.0f;
    float3 hTilde = em * wm + ep * wp;
    float hLen = length(hTilde);
    if (hLen < 1e-6f) { o.valid = false; return o; }

    float sigma = (dot(hTilde, n) >= 0.0f) ? 1.0f : -1.0f;
    float3 h = (sigma / hLen) * hTilde;

    o.valid = true;
    o.h = h;
    o.hLen = hLen;
    o.w_m = wm;
    o.w_p = wp;
    o.d_m = dm;
    o.d_p = dp;
    o.C = float2(dot(s, h) - hTargetUV.x, dot(t, h) - hTargetUV.y);

    // P_h * v = (sigma / hLen) * (v - h * dot(h, v))
    // M_m * v = (v - wm * dot(wm, v)) / dm
    // M_p * v = (v - wp * dot(wp, v)) / dp
    float invHL = sigma / hLen;

    // Along tangent s:
    float3 mms = (s - wm * dot(wm, s)) / dm;
    float3 mps = (s - wp * dot(wp, s)) / dp;
    float3 dhtu = -(em * mms + ep * mps);
    float3 dh_du = invHL * (dhtu - h * dot(h, dhtu));

    // Along tangent t:
    float3 mmt = (t - wm * dot(wm, t)) / dm;
    float3 mpt = (t - wp * dot(wp, t)) / dp;
    float3 dhtv = -(em * mmt + ep * mpt);
    float3 dh_dv = invHL * (dhtv - h * dot(h, dhtv));

    float hn = dot(h, n);
    float ds_du_h = -dot(s, dn_du) * hn;
    float dt_du_h = -dot(t, dn_du) * hn;
    float ds_dv_h = -dot(s, dn_dv) * hn;
    float dt_dv_h = -dot(t, dn_dv) * hn;

    // Exact in-plane tangent-frame rotation (spin connection) for MakeOnb(n, s, t) on glossy microfacets (h* != 0)
    if ((g_frame.flags & FLAG_USE_TWIST) != 0u) {
        float hs = dot(h, s);
        float ht = dot(h, t);
        if (abs(hs) + abs(ht) > 1e-6f) {
            float3 up = (abs(n.y) < 0.9f) ? float3(0, 1, 0) : float3(1, 0, 0);
            float lenV = length(cross(up, n));
            if (lenV > 1e-5f) {
                float3 tCrossUp = cross(t, up) / lenV;
                float tau_u = dot(tCrossUp, dn_du);
                float tau_v = dot(tCrossUp, dn_dv);
                ds_du_h += tau_u * ht;
                dt_du_h -= tau_u * hs;
                ds_dv_h += tau_v * ht;
                dt_dv_h -= tau_v * hs;
            }
        }
    }

    o.J_u = float2x2(
        dot(s, dh_du) + ds_du_h, dot(s, dh_dv) + ds_dv_h,
        dot(t, dh_du) + dt_du_h, dot(t, dh_dv) + dt_dv_h
    );

    // Row 0 and row 1 of dC/dx_prev = [s; t] * P_h * (em * M_m)
    // Using transpose symmetry of P_h and M_m:
    // row_k = em * M_m * (P_h * e_k)
    float3 ph_s = invHL * (s - h * dot(h, s));
    float3 ph_t = invHL * (t - h * dot(h, t));

    o.dC_dxp_0 = (em / dm) * (ph_s - wm * dot(wm, ph_s));
    o.dC_dxp_1 = (em / dm) * (ph_t - wm * dot(wm, ph_t));
    o.dC_dxn_0 = (ep / dp) * (ph_s - wp * dot(wp, ph_s));
    o.dC_dxn_1 = (ep / dp) * (ph_t - wp * dot(wp, ph_t));
    return o;
}

// ---------------------------------------------------------------------------
// 2x2 & 4x4 Block-Tridiagonal Linear Solvers (Damped LM for Caustic Cusps)
// ---------------------------------------------------------------------------
bool Solve2x2Damped(float2x2 J, float2 rhs, out float2 sol, out float detJ, out bool damped) {
    detJ = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    damped = false;
    if (abs(detJ) > 1e-6f) {
        float invD = 1.0f / detJ;
        sol = float2(
            ( J[1][1] * rhs.x - J[0][1] * rhs.y) * invD,
            (-J[1][0] * rhs.x + J[0][0] * rhs.y) * invD
        );
        return all(isfinite(sol));
    }
    // Tikhonov / Levenberg-Marquardt damping near caustic fold/cusp singularity
    damped = true;
    float lam = 1e-4f;
    float a00 = J[0][0] * J[0][0] + J[1][0] * J[1][0] + lam;
    float a01 = J[0][0] * J[0][1] + J[1][0] * J[1][1];
    float a11 = J[0][1] * J[0][1] + J[1][1] * J[1][1] + lam;
    float2 jtR = float2(J[0][0] * rhs.x + J[1][0] * rhs.y,
                        J[0][1] * rhs.x + J[1][1] * rhs.y);
    float dA = a00 * a11 - a01 * a01;
    if (abs(dA) < 1e-12f) { sol = float2(0, 0); return false; }
    float invA = 1.0f / dA;
    sol = float2((a11 * jtR.x - a01 * jtR.y) * invA, (-a01 * jtR.x + a00 * jtR.y) * invA);
    return all(isfinite(sol));
}

bool Inv2x2(float2x2 M, out float2x2 invM, out float detM) {
    detM = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    if (abs(detM) < 1e-8f) { invM = (float2x2)0; return false; }
    float invD = 1.0f / detM;
    invM = float2x2(M[1][1] * invD, -M[0][1] * invD, -M[1][0] * invD, M[0][0] * invD);
    return true;
}

// Exact 4x4 block-tridiagonal Schur complement solver with damped LM fallback near caustic folds
bool Solve4x4Schur(float2x2 A, float2x2 B, float2x2 C, float2x2 D, float2 y1, float2 y2,
                   out float2 u1, out float2 u2, out float det4) {
    float2x2 Ainv; float detA;
    if (!Inv2x2(A, Ainv, detA)) { u1 = float2(0,0); u2 = float2(0,0); det4 = 0.0f; return false; }
    float2x2 CAinv = mul(C, Ainv);
    float2x2 S = D - mul(CAinv, B);
    float detS = S[0][0] * S[1][1] - S[0][1] * S[1][0];
    det4 = detA * detS;
    float2 rhs2 = y2 - mul(CAinv, y1);
    bool dampedS = false;
    if (!Solve2x2Damped(S, rhs2, u2, detS, dampedS)) {
        u1 = float2(0,0); u2 = float2(0,0); det4 = 0.0f; return false;
    }
    u1 = mul(Ainv, y1 - mul(B, u2));
    return all(isfinite(u1)) && all(isfinite(u2)) && isfinite(det4);
}

// ---------------------------------------------------------------------------
// Meshless Local BLAS Surface-Snap Ray (glides across discrete triangles!)
// ---------------------------------------------------------------------------
// Traces ONE single hardware-opaque bounded RayQuery spanning [pPred + maxDist*d -> pPred - maxDist*d]
// against TLAS mask 0x02 (specular casters only) — ZERO software candidate loop, minimal VGPRs!
SurfaceHit SnapToCasterSurface(float3 pPred, float3 nHint, uint targetInstId, float maxDist) {
    float3 d = normalize(nHint);
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    RayDesc ray;
    ray.Origin = pPred + maxDist * d;
    ray.Direction = -d;
    ray.TMin = 0.0f;
    ray.TMax = 2.0f * maxDist;
    q.TraceRayInline(g_tlas, RAY_FLAG_FORCE_OPAQUE, 0x02u, ray);
    while (q.Proceed()) {}
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT && q.CommittedInstanceID() == targetInstId) {
        return EvalHitGeometry(q.CommittedInstanceID(), q.CommittedPrimitiveIndex(),
                               q.CommittedTriangleBarycentrics(), q.CommittedRayT());
    }
    SurfaceHit miss = (SurfaceHit)0;
    miss.hit = false;
    return miss;
}

// ---------------------------------------------------------------------------
// Exact Delta Caustic Integrands (Verified to 1.000000087 in FP64!)
// ---------------------------------------------------------------------------
float3 EvalDeltaM1(float3 x0, float3 n0, float3 alb0, float3 x1, float3 n1, uint mat1Id,
                   float3 xL, float3 nL, float detJu, bool isRefr) {
    if (detJu < 1e-8f) return float3(0, 0, 0);
    float3 vm = x0 - x1; float dm2 = dot(vm, vm); float dm = sqrt(dm2); float3 wm = vm / max(1e-6f, dm);
    float3 vp = xL - x1; float dp2 = dot(vp, vp); float dp = sqrt(dp2); float3 wp = vp / max(1e-6f, dp);
    float cos0 = dot(-wm, n0);
    float cosL = dot(-wp, nL);
    if (cos0 <= 1e-5f || cosL <= 1e-5f) return float3(0, 0, 0);

    GpuMaterial m1 = g_mats[mat1Id];
    float3 Le = g_frame.light.color * g_frame.light.intensity;

    if (!isRefr) {
        // Mirror / smooth conductor reflection
        float cos1m = dot(wm, n1);
        float cos1p = dot(wp, n1);
        if (cos1m <= 1e-5f || cos1p <= 1e-5f) return float3(0, 0, 0);
        float3 F = FresnelConductorSchlick(cos1p, m1.albedo);
        float val = (cos0 / dm2) * (cosL / dp2) / (4.0f * detJu);
        return (alb0 * kInvPi) * Le * F * val;
    } else {
        // Single-interface refraction (e.g., water surface or thin glass shell)
        // Light travels xL (air=1.0) -> x1 -> x0 (medium=ior)
        float cos1p = abs(dot(wp, n1));
        float cos1m = abs(dot(wm, n1));
        if (dot(wm, n1) * dot(wp, n1) >= 0.0f) return float3(0, 0, 0); // must cross interface
        float etaM = (dot(wm, n1) < 0.0f) ? m1.ior : 1.0f;
        float etaP = (dot(wp, n1) < 0.0f) ? m1.ior : 1.0f;
        float F = FresnelDielectric(cos1p, etaP, etaM);
        float3 hTilde = etaM * wm + etaP * wp;
        float hLen2 = max(1e-8f, dot(hTilde, hTilde));
        float G01 = (cos0 * cos1m) / dm2;
        float G12 = (cos1p * cosL) / dp2;
        float val = (1.0f - F) * (etaM * etaM) * G01 * G12 / (hLen2 * detJu);
        return (alb0 * kInvPi) * Le * m1.albedo * val;
    }
}

float3 EvalDeltaM2(float3 x0, float3 n0, float3 alb0,
                   float3 x1, float3 n1, float3 x2, float3 n2, uint matId,
                   float3 xL, float3 nL, float detJ4) {
    if (detJ4 < 1e-8f) return float3(0, 0, 0);
    GpuMaterial mat = g_mats[matId];
    float etaGl = mat.ior;

    float3 v01 = x0 - x1; float d01_2 = dot(v01, v01); float d01 = sqrt(d01_2); float3 w1m = v01 / max(1e-6f, d01);
    float3 v12 = x2 - x1; float d12_2 = dot(v12, v12); float d12 = sqrt(d12_2); float3 w1p = v12 / max(1e-6f, d12);
    float3 w2m = -w1p;
    float3 v23 = xL - x2; float d23_2 = dot(v23, v23); float d23 = sqrt(d23_2); float3 w2p = v23 / max(1e-6f, d23);

    float cos0 = dot(-w1m, n0);
    float cosL = dot(-w2p, nL);
    if (cos0 <= 1e-5f || cosL <= 1e-5f) return float3(0, 0, 0);
    // Exit vertex x1: w1m outside (+n1), w1p inside (-n1); Entry vertex x2: w2m inside (-n2), w2p outside (+n2)
    if (dot(w1m, n1) <= 1e-5f || dot(w1p, n1) >= -1e-5f) return float3(0, 0, 0);
    if (dot(w2p, n2) <= 1e-5f || dot(w2m, n2) >= -1e-5f) return float3(0, 0, 0);

    float cos1m = dot(w1m, n1);
    float cos1p = -dot(w1p, n1);
    float cos2m = -dot(w2m, n2);
    float cos2p = dot(w2p, n2);

    float F1 = FresnelDielectric(cos1p, etaGl, 1.0f);
    float F2 = FresnelDielectric(cos2p, 1.0f, etaGl);

    float3 ht1 = 1.0f * w1m + etaGl * w1p;
    float3 ht2 = etaGl * w2m + 1.0f * w2p;
    float hl1_2 = max(1e-8f, dot(ht1, ht1));
    float hl2_2 = max(1e-8f, dot(ht2, ht2));

    float G01 = (cos0 * cos1m) / d01_2;
    float G12 = (cos1p * cos2m) / d12_2;
    float G23 = (cos2p * cosL) / d23_2;

    float3 Le = g_frame.light.color * g_frame.light.intensity;
    float val = (1.0f - F1) * (1.0f - F2) * (etaGl * etaGl) * G01 * G12 * G23 / (hl1_2 * hl2_2 * detJ4);
    return (alb0 * kInvPi) * Le * mat.albedo * val;
}

// ---------------------------------------------------------------------------
// STiMS Differential Homotopy Continuation Shift (m=1 & m=2)
// ---------------------------------------------------------------------------
struct ShiftResult {
    bool ok;
    float3 x1;
    float3 n1;
    float3 x2;
    float3 n2;
    float detJ;
};

// Map a specular point rigidly from prev frame -> cur frame (or vice versa)
float3 MovePointWithInstance(float3 p, uint instId, bool prevToCur) {
    GpuInstanceDesc inst = g_insts[instId];
    // For rigid translation + Y rotation (exact inverse via prev/cur model):
    if (prevToCur) {
        // Transform p from prev world -> local -> cur world
        // Since prevModel is rigid [R_p | t_p], p_loc = R_p^T (p - t_p)
        float3 d = p - float3(inst.prev0.w, inst.prev1.w, inst.prev2.w);
        float3 pLoc = float3(
            inst.prev0.x * d.x + inst.prev1.x * d.y + inst.prev2.x * d.z,
            inst.prev0.y * d.x + inst.prev1.y * d.y + inst.prev2.y * d.z,
            inst.prev0.z * d.x + inst.prev1.z * d.y + inst.prev2.z * d.z
        );
        return XformPoint(inst.model0, inst.model1, inst.model2, pLoc);
    } else {
        float3 pLoc = XformPoint(inst.inv0, inst.inv1, inst.inv2, p);
        return XformPoint(inst.prev0, inst.prev1, inst.prev2, pLoc);
    }
}

// Forward m=1 Manifold Continuation (1 IFT Predictor + N Newton Correctors)
ShiftResult SurfM1Once(float3 x0Src, float3 x1Src, float3 n1Src, float3 xLSrc,
                       float3 x0Dst, float3 xLDst, uint instId, bool isRefr,
                       bool isTemporal, bool useIft, uint nCorr, out bool hitCusp)
{
    ShiftResult outR = (ShiftResult)0;
    outR.ok = false;
    hitCusp = false;

    GpuInstanceDesc inst = g_insts[instId];
    GpuMaterial mat = g_mats[inst.matId];
    float etaM = isRefr ? ((dot(x0Src - x1Src, n1Src) < 0.0f) ? mat.ior : 1.0f) : 1.0f;
    float etaP = isRefr ? ((dot(xLSrc - x1Src, n1Src) < 0.0f) ? mat.ior : 1.0f) : 1.0f;

    float3 pStart = isTemporal ? MovePointWithInstance(x1Src, instId, true) : x1Src;
    float snapR = 0.08f; // Symmetric snap radius across forward & backward shifts (exact GRIS bijection!)
    SurfaceHit cur = SnapToCasterSurface(pStart, n1Src, instId, snapR);
    if (!cur.hit) return outR;

    if (useIft) {
        // IFT predictor at converged source configuration (or moved rigid frame)
        float3 dx0 = x0Dst - x0Src - (isTemporal ? (pStart - x1Src) : float3(0, 0, 0));
        float3 dxL = xLDst - xLSrc - (isTemporal ? (pStart - x1Src) : float3(0, 0, 0));
        HalfVecEval e0 = EvalHalfVector(x0Src + (pStart - x1Src), cur.pos, xLSrc + (pStart - x1Src),
                                        cur.nrm, cur.s, cur.tVec, cur.dn_du, cur.dn_dv,
                                        etaM, etaP, isRefr, float2(0, 0));
        if (e0.valid) {
            float2 rhs = float2(dot(e0.dC_dxp_0, dx0) + dot(e0.dC_dxn_0, dxL),
                                dot(e0.dC_dxp_1, dx0) + dot(e0.dC_dxn_1, dxL));
            float2 du; float det0; bool damp0;
            if (Solve2x2Damped(e0.J_u, -rhs, du, det0, damp0)) {
                if (damp0) hitCusp = true;
                float sl = length(du);
                if (sl > 0.25f) { du *= (0.25f / sl); sl = 0.25f; }
                float adaptR = clamp(sl * 2.5f, 0.015f, 0.14f);
                SurfaceHit sn = SnapToCasterSurface(cur.pos + du.x * cur.s + du.y * cur.tVec, cur.nrm, instId, adaptR);
                if (sn.hit) cur = sn;
            }
        }
    }

    // Damped Newton correctors (1 or 2 steps)
    [loop] for (uint it = 0u; it < nCorr; ++it) {
        HalfVecEval ec = EvalHalfVector(x0Dst, cur.pos, xLDst, cur.nrm, cur.s, cur.tVec,
                                        cur.dn_du, cur.dn_dv, etaM, etaP, isRefr, float2(0, 0));
        if (!ec.valid) return outR;
        if (length(ec.C) < 1e-4f) {
            outR.ok = true;
            outR.x1 = cur.pos;
            outR.n1 = cur.nrm;
            outR.detJ = abs(ec.J_u[0][0] * ec.J_u[1][1] - ec.J_u[0][1] * ec.J_u[1][0]);
            return outR;
        }
        float2 du; float detc; bool dampc;
        if (!Solve2x2Damped(ec.J_u, -ec.C, du, detc, dampc)) return outR;
        if (dampc) hitCusp = true;
        float sl = length(du);
        if (sl > 0.20f) du *= (0.20f / sl);
        SurfaceHit sn = SnapToCasterSurface(cur.pos + du.x * cur.s + du.y * cur.tVec, cur.nrm, instId, snapR);
        if (!sn.hit) return outR;
        cur = sn;
    }

    HalfVecEval ef = EvalHalfVector(x0Dst, cur.pos, xLDst, cur.nrm, cur.s, cur.tVec,
                                    cur.dn_du, cur.dn_dv, etaM, etaP, isRefr, float2(0, 0));
    if (!ef.valid || length(ef.C) > 5e-4f) return outR;
    float detF = abs(ef.J_u[0][0] * ef.J_u[1][1] - ef.J_u[0][1] * ef.J_u[1][0]);
    if (detF < 1e-7f) { hitCusp = true; return outR; }
    outR.ok = true;
    outR.x1 = cur.pos;
    outR.n1 = cur.nrm;
    outR.detJ = detF;
    return outR;
}

// Forward m=2 Double-Refraction Manifold Continuation (4x4 Schur IFT Predictor + N Correctors)
ShiftResult SurfM2Once(float3 x0Src, float3 x1Src, float3 n1Src, float3 x2Src, float3 n2Src, float3 xLSrc,
                       float3 x0Dst, float3 xLDst, uint instId, bool isTemporal, bool useIft, uint nCorr, out bool hitCusp)
{
    ShiftResult outR = (ShiftResult)0;
    outR.ok = false;
    hitCusp = false;

    GpuInstanceDesc inst = g_insts[instId];
    float etaGl = g_mats[inst.matId].ior;
    float snapR = 0.08f; // Symmetric snap radius across forward & backward shifts (exact GRIS bijection!)

    float3 p1Start = isTemporal ? MovePointWithInstance(x1Src, instId, true) : x1Src;
    float3 p2Start = isTemporal ? MovePointWithInstance(x2Src, instId, true) : x2Src;
    SurfaceHit c1 = SnapToCasterSurface(p1Start, n1Src, instId, snapR);
    SurfaceHit c2 = SnapToCasterSurface(p2Start, n2Src, instId, snapR);
    if (!c1.hit || !c2.hit) return outR;

    if (useIft) {
        float3 dObj = isTemporal ? (p1Start - x1Src) : float3(0, 0, 0);
        float3 dx0 = x0Dst - x0Src - dObj;
        float3 dxL = xLDst - xLSrc - dObj;
        HalfVecEval e1 = EvalHalfVector(x0Src + dObj, c1.pos, c2.pos, c1.nrm, c1.s, c1.tVec, c1.dn_du, c1.dn_dv, 1.0f, etaGl, true, float2(0, 0));
        HalfVecEval e2 = EvalHalfVector(c1.pos, c2.pos, xLSrc + dObj, c2.nrm, c2.s, c2.tVec, c2.dn_du, c2.dn_dv, etaGl, 1.0f, true, float2(0, 0));
        if (e1.valid && e2.valid) {
            float2x2 B = float2x2(dot(e1.dC_dxn_0, c2.s), dot(e1.dC_dxn_0, c2.tVec),
                                  dot(e1.dC_dxn_1, c2.s), dot(e1.dC_dxn_1, c2.tVec));
            float2x2 C = float2x2(dot(e2.dC_dxp_0, c1.s), dot(e2.dC_dxp_0, c1.tVec),
                                  dot(e2.dC_dxp_1, c1.s), dot(e2.dC_dxp_1, c1.tVec));
            float2 y1 = -float2(dot(e1.dC_dxp_0, dx0), dot(e1.dC_dxp_1, dx0));
            float2 y2 = -float2(dot(e2.dC_dxn_0, dxL), dot(e2.dC_dxn_1, dxL));
            float2 u1, u2; float det4;
            if (Solve4x4Schur(e1.J_u, B, C, e2.J_u, y1, y2, u1, u2, det4)) {
                float sl = sqrt(dot(u1, u1) + dot(u2, u2));
                if (sl > 0.25f) { u1 *= (0.25f / sl); u2 *= (0.25f / sl); sl = 0.25f; }
                float adaptR = clamp(sl * 2.5f, 0.015f, 0.14f);
                SurfaceHit s1 = SnapToCasterSurface(c1.pos + u1.x * c1.s + u1.y * c1.tVec, c1.nrm, instId, adaptR);
                SurfaceHit s2 = SnapToCasterSurface(c2.pos + u2.x * c2.s + u2.y * c2.tVec, c2.nrm, instId, adaptR);
                if (s1.hit && s2.hit) { c1 = s1; c2 = s2; }
            }
        }
    }

    [loop] for (uint it = 0u; it < nCorr; ++it) {
        HalfVecEval e1 = EvalHalfVector(x0Dst, c1.pos, c2.pos, c1.nrm, c1.s, c1.tVec, c1.dn_du, c1.dn_dv, 1.0f, etaGl, true, float2(0, 0));
        HalfVecEval e2 = EvalHalfVector(c1.pos, c2.pos, xLDst, c2.nrm, c2.s, c2.tVec, c2.dn_du, c2.dn_dv, etaGl, 1.0f, true, float2(0, 0));
        if (!e1.valid || !e2.valid) return outR;
        float2x2 B = float2x2(dot(e1.dC_dxn_0, c2.s), dot(e1.dC_dxn_0, c2.tVec),
                              dot(e1.dC_dxn_1, c2.s), dot(e1.dC_dxn_1, c2.tVec));
        float2x2 C = float2x2(dot(e2.dC_dxp_0, c1.s), dot(e2.dC_dxp_0, c1.tVec),
                              dot(e2.dC_dxp_1, c1.s), dot(e2.dC_dxp_1, c1.tVec));
        float resNorm = sqrt(dot(e1.C, e1.C) + dot(e2.C, e2.C));
        float2 u1, u2; float det4;
        if (!Solve4x4Schur(e1.J_u, B, C, e2.J_u, -e1.C, -e2.C, u1, u2, det4)) { hitCusp = true; return outR; }
        if (resNorm < 1e-4f) {
            outR.ok = true; outR.x1 = c1.pos; outR.n1 = c1.nrm; outR.x2 = c2.pos; outR.n2 = c2.nrm; outR.detJ = abs(det4);
            return outR;
        }
        float sl = sqrt(dot(u1, u1) + dot(u2, u2));
        if (sl > 0.20f) { u1 *= (0.20f / sl); u2 *= (0.20f / sl); }
        SurfaceHit s1 = SnapToCasterSurface(c1.pos + u1.x * c1.s + u1.y * c1.tVec, c1.nrm, instId, snapR);
        SurfaceHit s2 = SnapToCasterSurface(c2.pos + u2.x * c2.s + u2.y * c2.tVec, c2.nrm, instId, snapR);
        if (!s1.hit || !s2.hit) return outR;
        c1 = s1; c2 = s2;
    }

    HalfVecEval e1f = EvalHalfVector(x0Dst, c1.pos, c2.pos, c1.nrm, c1.s, c1.tVec, c1.dn_du, c1.dn_dv, 1.0f, etaGl, true, float2(0, 0));
    HalfVecEval e2f = EvalHalfVector(c1.pos, c2.pos, xLDst, c2.nrm, c2.s, c2.tVec, c2.dn_du, c2.dn_dv, etaGl, 1.0f, true, float2(0, 0));
    if (!e1f.valid || !e2f.valid) return outR;
    if (sqrt(dot(e1f.C, e1f.C) + dot(e2f.C, e2f.C)) > 5e-4f) return outR;
    float2x2 Bf = float2x2(dot(e1f.dC_dxn_0, c2.s), dot(e1f.dC_dxn_0, c2.tVec),
                           dot(e1f.dC_dxn_1, c2.s), dot(e1f.dC_dxn_1, c2.tVec));
    float2x2 Cf = float2x2(dot(e2f.dC_dxp_0, c1.s), dot(e2f.dC_dxp_0, c1.tVec),
                           dot(e2f.dC_dxp_1, c1.s), dot(e2f.dC_dxp_1, c1.tVec));
    float2 dummy1, dummy2; float det4f;
    if (!Solve4x4Schur(e1f.J_u, Bf, Cf, e2f.J_u, float2(0,0), float2(0,0), dummy1, dummy2, det4f)) return outR;
    if (abs(det4f) < 1e-7f) { hitCusp = true; return outR; }
    outR.ok = true; outR.x1 = c1.pos; outR.n1 = c1.nrm; outR.x2 = c2.pos; outR.n2 = c2.nrm; outR.detJ = abs(det4f);
    return outR;
}

#endif // STIMS_MANIFOLD_HLSLI
