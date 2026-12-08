#include "manifold.hlsli"

// ---------------------------------------------------------------------------
// Dedicated Curved-Surface Specular Motion Vector Benchmark (Hypothesis H4)
// Compares per-pixel reprojection errors (in pixels) on curved reflectors
// (sphere & torus across roughness alpha in {0.0, 0.03, 0.08, 0.15, 0.25}):
//   1) Primary-surface MV (standard TAA/DLSS)
//   2) Planar virtual-image MV (reflect x2 across tangent plane at x1)
//   3) Zeng et al. (EG 2021) Stochastic Glossy Reflection MV (secondary hit + lobe curvature)
//   4) STiMS 1-step 2x2 IFT Differential Manifold MV (0 extra rays!)
//   5) Exact Ground-Truth Converged Specular Flow MV (multi-iter Newton solved on prev frame!)
//
// Writes per-pixel 4x float4 records into g_mvOut[idx * 4 + k]:
//   [0]: (mvPrim.xy, mvPlanar.xy)
//   [1]: (mvZeng.xy, mvStims.xy)
//   [2]: (mvTrue.xy, validFlag, roughness)
//   [3]: (reflColor.rgb, hitDist)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void cs_mv_bench(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;
    uint rng = RngInit(tid.xy, g_frame.frameIdx, g_frame.seed + 509u);

    float2 pixPos = float2(tid.x + 0.5f, tid.y + 0.5f);
    float3 ro, rd;
    GenCameraRay(pixPos, g_frame.camPos_fovY, g_frame.camFwd_aspect, g_frame.camRight_pad, g_frame.camUp_pad,
                 g_frame.width, g_frame.height, ro, rd);

    SurfaceHit h1 = TraceClosest(ro, rd, 1e-4f, 1e4f);
    if (!h1.hit) {
        g_mvOut[idx * 4u + 2u] = float4(0, 0, 0, 0);
        g_hdrOut[idx] = float4(0, 0, 0, 1);
        return;
    }

    GpuMaterial m1 = g_mats[h1.matId];
    if (m1.kind != MAT_CONDUCTOR) {
        float3 col = EvalDirectAreaLight(h1.pos, (dot(h1.nrm, -rd) >= 0.0f) ? h1.nrm : -h1.nrm,
                                         EvalDiffuseAlbedo(m1, h1.pos), rng);
        g_mvOut[idx * 4u + 2u] = float4(0, 0, 0, 0);
        g_hdrOut[idx] = float4(col, 1.0f);
        return;
    }

    float3 N1 = (dot(h1.nrm, -rd) >= 0.0f) ? h1.nrm : -h1.nrm;
    float3 wo = -rd;
    float alpha = m1.roughness;

    // Sample reflection direction (ideal or GGX VNDF) & local target half-vector h*
    float3 H = N1;
    float2 hTgt = float2(0, 0);
    if (alpha >= 1e-3f) {
        float3 woLoc = float3(dot(wo, h1.s), dot(wo, h1.tVec), max(1e-4f, dot(wo, N1)));
        float3 hLoc = SampleGgxVndf(float2(RngNext(rng), RngNext(rng)), woLoc, alpha);
        H = normalize(hLoc.x * h1.s + hLoc.y * h1.tVec + hLoc.z * N1);
        hTgt = float2(dot(h1.s, H), dot(h1.tVec, H));
    }
    float3 wi = reflect(-wo, H);
    if (dot(wi, N1) <= 1e-4f) {
        g_mvOut[idx * 4u + 2u] = float4(0, 0, 0, 0);
        g_hdrOut[idx] = float4(0, 0, 0, 1);
        return;
    }

    SurfaceHit h2 = TraceClosest(h1.pos + N1 * 1e-4f, wi, 1e-4f, 1e4f);
    if (!h2.hit) {
        g_mvOut[idx * 4u + 2u] = float4(0, 0, 0, 0);
        g_hdrOut[idx] = float4(0, 0, 0, 1);
        return;
    }

    float3 reflCol = EvalDirectAreaLight(h2.pos, (dot(h2.nrm, -wi) >= 0.0f) ? h2.nrm : -h2.nrm,
                                         EvalDiffuseAlbedo(g_mats[h2.matId], h2.pos), rng);
    float3 F = FresnelConductorSchlick(max(0.0f, dot(wo, H)), m1.albedo);
    g_hdrOut[idx] = float4(F * reflCol, 1.0f);

    // Helper: project world point into previous frame screen coordinates
    float2 pp; float pd;

    // 1) Primary-surface MV
    float2 mvPrim = float2(0, 0);
    if (ProjectToScreen(h1.prevPos, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect,
                        g_frame.prevCamRight_pad, g_frame.prevCamUp_pad, g_frame.width, g_frame.height, pp, pd))
        mvPrim = pp - pixPos;

    // 2) Planar virtual-image MV (reflect h2.prevPos across sampled microfacet plane H at h1.prevPos)
    float3 hPrev = normalize(XformDir(g_insts[h1.instId].prev0, g_insts[h1.instId].prev1, g_insts[h1.instId].prev2,
                                      XformDir(g_insts[h1.instId].inv0, g_insts[h1.instId].inv1, g_insts[h1.instId].inv2, H)));
    float3 x2VirtPlanar = h2.prevPos - 2.0f * dot(h2.prevPos - h1.prevPos, hPrev) * hPrev;
    float2 mvPlanar = mvPrim;
    if (ProjectToScreen(x2VirtPlanar, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect,
                        g_frame.prevCamRight_pad, g_frame.prevCamUp_pad, g_frame.width, g_frame.height, pp, pd))
        mvPlanar = pp - pixPos;

    // 3) Zeng et al. (EG 2021) Stochastic Reflection MV:
    //    Approximates curved virtual depth along view ray using mean normal curvature kappa = 0.5*(dn_du.s + dn_dv.t)
    //    via the mirror equation 1/d_virt = 1/d2 + 2*kappa/cos(theta), rotated into frame t-1's rigid reflector frame!
    float kappa = 0.5f * (dot(h1.dn_du, h1.s) + dot(h1.dn_dv, h1.tVec));
    float cosTh = max(0.1f, dot(wo, N1));
    float invDv = (1.0f / max(1e-3f, h2.t)) + (2.0f * kappa / cosTh);
    float dVirt = (abs(invDv) > 1e-3f) ? (1.0f / invDv) : h2.t;
    float3 rdPrev = normalize(XformDir(g_insts[h1.instId].prev0, g_insts[h1.instId].prev1, g_insts[h1.instId].prev2,
                                       XformDir(g_insts[h1.instId].inv0, g_insts[h1.instId].inv1, g_insts[h1.instId].inv2, rd)));
    float3 xVirtZeng = h1.prevPos + rdPrev * clamp(dVirt, -0.5f * h1.t, 20.0f);
    float2 mvZeng = mvPrim;
    if (ProjectToScreen(xVirtZeng, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect,
                        g_frame.prevCamRight_pad, g_frame.prevCamUp_pad, g_frame.width, g_frame.height, pp, pd))
        mvZeng = pp - pixPos;

    // 4) STiMS 1-Step 2x2 IFT Differential Manifold MV (ZERO extra rays!)
    //    Predicts exact reflection point p1_prev on the curved surface using exact anisotropic curvature
    //    encoded in J_u = dC/du and dC/dx_cam, dC/dx_2!
    float3 camPrev = g_frame.prevCamPos_fovY.xyz;
    float3 camCur  = g_frame.camPos_fovY.xyz;
    // Transform camPrev & h2.prevPos into current reflector rigid frame (exact SE(3) rotation + translation)
    // so J_u at frame t applies directly without rigid-rotation approximation error!
    float3 dCam = MovePointWithInstance(camPrev, h1.instId, true) - camCur;
    float3 dX2  = MovePointWithInstance(h2.prevPos, h1.instId, true) - h2.pos;

    HalfVecEval e = EvalHalfVector(camCur, h1.pos, h2.pos, N1, h1.s, h1.tVec,
                                   h1.dn_du, h1.dn_dv, 1.0f, 1.0f, false, hTgt);
    float2 mvStims = mvPrim;
    float3 p1PrevIft = h1.prevPos;
    if (e.valid) {
        float2 rhs = float2(dot(e.dC_dxp_0, dCam) + dot(e.dC_dxn_0, dX2),
                            dot(e.dC_dxp_1, dCam) + dot(e.dC_dxn_1, dX2));
        float2 du; float detJ; bool damp;
        if (Solve2x2Damped(e.J_u, -rhs, du, detJ, damp)) {
            float sl = length(du);
            if (sl > 0.25f) du *= (0.25f / sl);
            float3 p1CurFrame = h1.pos + du.x * h1.s + du.y * h1.tVec;
            p1PrevIft = MovePointWithInstance(p1CurFrame, h1.instId, false);
            if (ProjectToScreen(p1PrevIft, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect,
                                g_frame.prevCamRight_pad, g_frame.prevCamUp_pad, g_frame.width, g_frame.height, pp, pd))
                mvStims = pp - pixPos;
        }
    }

    // 5) Exact Converged Ground-Truth Specular Flow MV (8 Newton iterations on current rigid frame -> prev screen!)
    float2 mvTrue = mvStims;
    bool trueOk = false;
    {
        // Solve exact reflection point in current reflector frame for endpoints (camPrev + dObj, h2.prevPos + dObj)
        float3 camP_inC = MovePointWithInstance(camPrev, h1.instId, true);
        float3 x2P_inC  = MovePointWithInstance(h2.prevPos, h1.instId, true);
        SurfaceHit cur = h1;
        [loop] for (uint it = 0u; it < 10u; ++it) {
            HalfVecEval ec = EvalHalfVector(camP_inC, cur.pos, x2P_inC, cur.nrm, cur.s, cur.tVec,
                                            cur.dn_du, cur.dn_dv, 1.0f, 1.0f, false, hTgt);
            if (!ec.valid) break;
            if (length(ec.C) < 1e-5f) {
                float3 pPrevTrue = MovePointWithInstance(cur.pos, h1.instId, false);
                if (ProjectToScreen(pPrevTrue, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect,
                                    g_frame.prevCamRight_pad, g_frame.prevCamUp_pad, g_frame.width, g_frame.height, pp, pd)) {
                    mvTrue = pp - pixPos;
                    trueOk = true;
                }
                break;
            }
            float2 du; float detc; bool dc;
            if (!Solve2x2Damped(ec.J_u, -ec.C, du, detc, dc)) break;
            float sl = length(du);
            if (sl > 0.15f) du *= (0.15f / sl);
            SurfaceHit sn = SnapToCasterSurface(cur.pos + du.x * cur.s + du.y * cur.tVec, cur.nrm, h1.instId, 0.25f);
            if (!sn.hit) break;
            cur = sn;
        }
    }

    g_mvOut[idx * 4u + 0u] = float4(mvPrim, mvPlanar);
    g_mvOut[idx * 4u + 1u] = float4(mvZeng, mvStims);
    g_mvOut[idx * 4u + 2u] = float4(mvTrue, trueOk ? 1.0f : 0.0f, alpha);
    g_mvOut[idx * 4u + 3u] = float4(F * reflCol, h2.t);
}
