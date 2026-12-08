#include "common.hlsli"

// Primary visibility + G-buffer + exact world-space pixel footprint + primary motion vector
[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_frame.width || tid.y >= g_frame.height) return;
    uint idx = tid.y * g_frame.width + tid.x;

    float2 pixPos = float2(tid.x + 0.5f, tid.y + 0.5f);
    float3 ro, rd;
    GenCameraRay(pixPos, g_frame.camPos_fovY, g_frame.camFwd_aspect, g_frame.camRight_pad, g_frame.camUp_pad,
                 g_frame.width, g_frame.height, ro, rd);

    SurfaceHit h = TraceClosest(ro, rd, 1e-4f, 1e4f);
    GBufPixel g = (GBufPixel)0;
    if (h.hit) {
        GpuMaterial m = g_mats[h.matId];
        g.pos = h.pos;
        g.hitT = h.t;
        g.nrm = (dot(h.nrm, -rd) >= 0.0f) ? h.nrm : -h.nrm;
        float cosV = max(1e-3f, abs(dot(g.nrm, -rd)));
        float dOm = ComputePixelSolidAngle(pixPos, g_frame.camPos_fovY, g_frame.camFwd_aspect,
                                           g_frame.camRight_pad, g_frame.camUp_pad,
                                           g_frame.width, g_frame.height, rd);
        g.pixArea = (h.t * h.t * dOm) / cosV;
        g.albedo = (m.kind == MAT_DIFFUSE) ? EvalDiffuseAlbedo(m, h.pos) : m.albedo;
        g.matId = h.matId;
        g.instId = h.instId;
        g.triId = h.triId;
        g.bary = h.bary;
        g.roughness = m.roughness;
        g.valid = 1u;

        float2 prevPix; float prevD;
        if (ProjectToScreen(h.prevPos, g_frame.prevCamPos_fovY, g_frame.prevCamFwd_aspect,
                            g_frame.prevCamRight_pad, g_frame.prevCamUp_pad,
                            g_frame.width, g_frame.height, prevPix, prevD)) {
            g.primMv = prevPix - pixPos;
        } else {
            g.primMv = float2(-1e5f, -1e5f);
        }
    }
    g_gbuf[idx] = g;
}
