#ifndef STIMS_COMMON_HLSLI
#define STIMS_COMMON_HLSLI

static const float kPi = 3.14159265358979323846f;
static const float kInvPi = 0.31830988618379067154f;

// Material kinds
static const uint MAT_DIFFUSE    = 0u;
static const uint MAT_DIELECTRIC = 1u;
static const uint MAT_CONDUCTOR  = 2u;
static const uint MAT_EMISSIVE   = 3u;

// Ablation & feature flags in FrameParams.flags
static const uint FLAG_USE_IFT_PRED  = 1u << 0;  // 1 = STiMS IFT predictor, 0 = direct Newton from moved seed
static const uint FLAG_USE_INV_CHECK = 1u << 1;  // 1 = symmetric invertibility check ON (unbiased)
static const uint FLAG_USE_TEMPORAL  = 1u << 2;  // 1 = temporal surfing ON
static const uint FLAG_USE_SPATIAL   = 1u << 3;  // 1 = spatial surfing ON
static const uint FLAG_USE_TWIST     = 1u << 4;  // 1 = tangent-frame twist correction ON
static const uint FLAG_DIRECT_ONLY   = 1u << 5;  // diagnostic flag

struct GpuVertex {
    float3 pos; float pad0;
    float3 nrm; float pad1;
};

struct GpuMaterial {
    float3 albedo;
    float roughness;
    float ior;
    uint kind;
    uint flags;
    float pad;
};

struct GpuMeshDesc {
    uint vtxOffset;
    uint idxOffset;
    uint triCount;
    uint matId;
    uint isCaster;
    uint chainDepth;
    uint isDeforming;
    uint pad;
};

struct GpuInstanceDesc {
    float4 model0; float4 model1; float4 model2;
    float4 prev0;  float4 prev1;  float4 prev2;
    float4 inv0;   float4 inv1;   float4 inv2;
    uint meshId;
    uint matId;
    uint isCaster;
    uint chainDepth;
};

struct GpuAreaLight {
    float3 pos; float radius;
    float3 normal; float intensity;
    float3 color; float area;
    float3 prevPos; float pad0;
    float3 prevNormal; float pad1;
};

struct GpuCasterBounds {
    float3 center; float radius;
    float3 prevCenter; uint instId;
    uint meshId;
    uint chainDepth;
    uint isRefractive;
    float ior;
};

struct FrameParams {
    float4 camPos_fovY;
    float4 camFwd_aspect;
    float4 camRight_pad;
    float4 camUp_pad;

    float4 prevCamPos_fovY;
    float4 prevCamFwd_aspect;
    float4 prevCamRight_pad;
    float4 prevCamUp_pad;

    GpuAreaLight light;

    uint width;
    uint height;
    uint frameIdx;
    uint seed;

    uint numCasters;
    uint numPhotons;
    uint spp;
    uint flags;

    uint nCorrectors;
    uint spatialTaps;
    uint maxM;
    float sppmRadius;

    uint sppmGridMask;
    uint sspTileDim;
    float envIntensity;
    float padF;
};

struct GBufPixel {
    float3 pos;     float hitT;
    float3 nrm;     float pixArea;
    float3 albedo;  uint matId;
    uint instId;    uint triId;
    float2 bary;
    float2 primMv;  float roughness; uint valid;
};

// 96-byte STiMS / ReSTIR Caustic Reservoir (supports both m=1 and m=2 specular chains cleanly!)
struct SmsReservoir {
    float3 x1;         uint inst1;       // Vertex 1 (closest to receiver x0) world pos + caster instId
    float3 n1;         float detJ;       // Vertex 1 normal + cached |det(J_u)|
    float3 x2;         uint inst2;       // Vertex 2 (for m=2 double refraction) world pos + instId (0xFFFFFFFF if m=1)
    float3 xLightLoc;  uint chainFlags;  // Light point local offset (xL - light.pos); bits: 0..1=chainDepth, 2=isRefr, 3=valid
    float2 subpixXi;   float W; float M; // Exact subpixel offset xi in [-0.5,0.5]^2, GRIS weight W, confidence M
    float pHat;        float wSum;       // Target scalar pHat and running RIS weight sum
    float2 virtMv;                       // Curved-surface virtual-image MV (pixels)
};

struct SppmPhoton {
    float3 pos;   float pad0;
    float3 flux;  uint nextIdx;
    float3 wi;    float pad1;
};

// Diagnostic counter indices (g_diagCounters)
static const uint DIAG_PHOTONS_SHOT     = 0u;
static const uint DIAG_PHOTONS_HIT_PIX  = 1u;
static const uint DIAG_TEMP_ATTEMPTS    = 2u;
static const uint DIAG_TEMP_CONVERGED   = 3u;
static const uint DIAG_TEMP_INV_OK      = 4u;
static const uint DIAG_SPAT_ATTEMPTS    = 5u;
static const uint DIAG_SPAT_CONVERGED   = 6u;
static const uint DIAG_SPAT_INV_OK      = 7u;
static const uint DIAG_CUSP_DAMPED      = 8u;
static const uint DIAG_NAN_GUARDED      = 9u;
static const uint DIAG_RAYS_TRACED      = 10u;
static const uint DIAG_EDGE_CROSSINGS   = 11u;

// Unified Descriptor Bindings (Set 0)
[[vk::binding(0, 0)]]  RaytracingAccelerationStructure g_tlas;
[[vk::binding(1, 0)]]  StructuredBuffer<GpuVertex>       g_verts;
[[vk::binding(2, 0)]]  StructuredBuffer<GpuVertex>       g_prevVerts;
[[vk::binding(3, 0)]]  StructuredBuffer<uint>            g_indices;
[[vk::binding(4, 0)]]  StructuredBuffer<GpuMeshDesc>     g_meshes;
[[vk::binding(5, 0)]]  StructuredBuffer<GpuInstanceDesc> g_insts;
[[vk::binding(6, 0)]]  StructuredBuffer<GpuMaterial>     g_mats;
[[vk::binding(7, 0)]]  StructuredBuffer<GpuCasterBounds> g_casters;
[[vk::binding(8, 0)]]  ConstantBuffer<FrameParams>       g_frame;
[[vk::binding(9, 0)]]  RWStructuredBuffer<GBufPixel>     g_gbuf;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4>        g_hdrOut;
[[vk::binding(11, 0)]] RWStructuredBuffer<float4>        g_accumBuf;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint>          g_ltSplat;
[[vk::binding(13, 0)]] RWStructuredBuffer<SmsReservoir>  g_resSeed;
[[vk::binding(14, 0)]] RWStructuredBuffer<SmsReservoir>  g_resPrev;
[[vk::binding(15, 0)]] RWStructuredBuffer<SmsReservoir>  g_resTemp;
[[vk::binding(16, 0)]] RWStructuredBuffer<SmsReservoir>  g_resCurr;
[[vk::binding(17, 0)]] RWStructuredBuffer<uint>          g_diag;
[[vk::binding(18, 0)]] RWStructuredBuffer<SppmPhoton>    g_sppmPhotons;
[[vk::binding(19, 0)]] RWStructuredBuffer<uint>          g_sppmHead;
[[vk::binding(20, 0)]] RWStructuredBuffer<float4>        g_mvOut;

// ---------------------------------------------------------------------------
// Fast high-quality PCG32 RNG
// ---------------------------------------------------------------------------
uint PcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint RngInit(uint2 px, uint frame, uint salt) {
    return PcgHash(px.x + 1973u * px.y + 9277u * frame + 26699u * salt);
}

float RngNext(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return float(w) * (1.0f / 4294967296.0f);
}

// ---------------------------------------------------------------------------
// Transform & Basis Helpers
// ---------------------------------------------------------------------------
float3 XformPoint(float4 m0, float4 m1, float4 m2, float3 p) {
    return float3(dot(m0.xyz, p) + m0.w, dot(m1.xyz, p) + m1.w, dot(m2.xyz, p) + m2.w);
}

float3 XformDir(float4 m0, float4 m1, float4 m2, float3 d) {
    return float3(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d));
}

void MakeOnb(float3 n, out float3 s, out float3 t) {
    float3 up = (abs(n.y) < 0.9f) ? float3(0, 1, 0) : float3(1, 0, 0);
    s = normalize(cross(up, n));
    t = cross(n, s);
}

float3 SampleCosineHemisphere(float2 u, float3 n) {
    float r = sqrt(max(0.0f, u.x));
    float phi = 2.0f * kPi * u.y;
    float x = r * cos(phi), y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u.x));
    float3 s, t;
    MakeOnb(n, s, t);
    return normalize(x * s + y * t + z * n);
}

float3 SampleDiskLight(float2 u, GpuAreaLight l, out float3 localUV) {
    float r = l.radius * sqrt(max(0.0f, u.x));
    float phi = 2.0f * kPi * u.y;
    float3 s, t;
    MakeOnb(l.normal, s, t);
    float du = r * cos(phi), dv = r * sin(phi);
    localUV = float3(du, dv, 0.0f);
    return l.pos + du * s + dv * t;
}

float3 EvalDiskLightPoint(float3 pos, float3 normal, float3 localUV) {
    float3 s, t;
    MakeOnb(normal, s, t);
    return pos + localUV.x * s + localUV.y * t;
}

float3 EvalDiffuseAlbedo(GpuMaterial m, float3 worldPos) {
    if ((m.flags & 1u) != 0u) {
        // High-contrast subtle checkerboard (0.35 m tiles), offset by +0.017m so axis-aligned
        // floors/walls at y=0 never straddle a floor() integer boundary (+/-1e-7 FP32 jitter)!
        int cx = int(floor((worldPos.x + 0.017f) * 2.85f));
        int cy = int(floor((worldPos.y + 0.017f) * 2.85f));
        int cz = int(floor((worldPos.z + 0.017f) * 2.85f));
        bool odd = (((cx + cy + cz) & 1) != 0);
        return odd ? (m.albedo * 0.42f) : m.albedo;
    }
    return m.albedo;
}

float FresnelDielectric(float cosI, float etaI, float etaT) {
    float ci = abs(cosI);
    float eta = etaI / etaT;
    float sin2T = eta * eta * max(0.0f, 1.0f - ci * ci);
    if (sin2T >= 1.0f) return 1.0f;
    float ct = sqrt(max(0.0f, 1.0f - sin2T));
    float rs = (etaI * ci - etaT * ct) / max(1e-7f, etaI * ci + etaT * ct);
    float rp = (etaT * ci - etaI * ct) / max(1e-7f, etaT * ci + etaI * ct);
    return 0.5f * (rs * rs + rp * rp);
}

float3 FresnelConductorSchlick(float cosI, float3 F0) {
    float m = saturate(1.0f - abs(cosI));
    float m2 = m * m;
    return F0 + (1.0f - F0) * (m2 * m2 * m);
}

bool RefractVec(float3 wiAway, float3 nFace, float etaI, float etaT, out float3 wt) {
    float ci = dot(wiAway, nFace);
    float eta = etaI / etaT;
    float sin2T = eta * eta * max(0.0f, 1.0f - ci * ci);
    if (sin2T >= 1.0f) { wt = float3(0, 0, 0); return false; }
    float ct = sqrt(max(0.0f, 1.0f - sin2T));
    wt = normalize(-eta * wiAway + (eta * ci - ct) * nFace);
    return true;
}

float GgxD(float ndh, float alpha) {
    float a2 = max(1e-6f, alpha * alpha);
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / max(1e-12f, kPi * d * d);
}

float GgxG1(float ndv, float alpha) {
    float a2 = max(1e-6f, alpha * alpha);
    float c = max(1e-5f, ndv);
    return 2.0f * c / (c + sqrt(a2 + (1.0f - a2) * c * c));
}

float3 SampleGgxVndf(float2 u, float3 woLocal, float alpha) {
    float a = max(1e-4f, alpha);
    float3 Vh = normalize(float3(a * woLocal.x, a * woLocal.y, max(1e-5f, woLocal.z)));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = (lensq > 1e-12f) ? (float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq)) : float3(1, 0, 0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(max(0.0f, u.x));
    float phi = 2.0f * kPi * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5f * (1.0f + Vh.z);
    t2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - t1 * t1)) + s * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(a * Nh.x, a * Nh.y, max(1e-5f, Nh.z)));
}

// ---------------------------------------------------------------------------
// Camera Ray Generation & World-to-Pixel Projection
// ---------------------------------------------------------------------------
void GenCameraRay(float2 pixPos, float4 camPos_fovY, float4 camFwd_asp, float4 camRight, float4 camUp,
                  uint w, uint h, out float3 ro, out float3 rd) {
    float2 ndc = float2((pixPos.x / float(w)) * 2.0f - 1.0f,
                        1.0f - (pixPos.y / float(h)) * 2.0f);
    float tanHalf = tan(0.5f * camPos_fovY.w);
    float aspect = camFwd_asp.w;
    ro = camPos_fovY.xyz;
    rd = normalize(camFwd_asp.xyz + ndc.x * aspect * tanHalf * camRight.xyz + ndc.y * tanHalf * camUp.xyz);
}

bool ProjectToScreen(float3 worldPos, float4 camPos_fovY, float4 camFwd_asp, float4 camRight, float4 camUp,
                     uint w, uint h, out float2 pixPos, out float camDepth) {
    float3 v = worldPos - camPos_fovY.xyz;
    camDepth = dot(v, camFwd_asp.xyz);
    if (camDepth <= 1e-4f) { pixPos = float2(-1, -1); return false; }
    float tanHalf = tan(0.5f * camPos_fovY.w);
    float aspect = camFwd_asp.w;
    float ndcX = dot(v, camRight.xyz) / (camDepth * aspect * tanHalf);
    float ndcY = dot(v, camUp.xyz) / (camDepth * tanHalf);
    pixPos = float2((ndcX * 0.5f + 0.5f) * float(w), (0.5f - ndcY * 0.5f) * float(h));
    return (pixPos.x >= 0.0f && pixPos.x < float(w) && pixPos.y >= 0.0f && pixPos.y < float(h));
}

float ComputePixelSolidAngle(float2 pixPos, float4 camPos_fovY, float4 camFwd_asp, float4 camRight, float4 camUp,
                             uint w, uint h, float3 rd) {
    float tanHalf = tan(0.5f * camPos_fovY.w);
    float aspect = camFwd_asp.w;
    float dA_img = (2.0f * aspect * tanHalf / float(w)) * (2.0f * tanHalf / float(h));
    float cosCam = max(1e-4f, dot(rd, camFwd_asp.xyz));
    return dA_img * (cosCam * cosCam * cosCam);
}

// ---------------------------------------------------------------------------
// Hardware RayQuery Geometry Helpers
// ---------------------------------------------------------------------------
struct SurfaceHit {
    bool hit;
    float t;
    uint instId;
    uint triId;
    uint matId;
    float2 bary;
    float3 pos;
    float3 prevPos;
    float3 nrm;      // world-space smooth shading normal
    float3 geoNrm;   // world-space geometric triangle normal
    float3 dn_du;    // exact tangent-plane normal derivative along s
    float3 dn_dv;    // exact tangent-plane normal derivative along t
    float3 s;
    float3 tVec;
};

SurfaceHit EvalHitGeometry(uint instId, uint triId, float2 bary, float hitT) {
    SurfaceHit h = (SurfaceHit)0;
    h.hit = true;
    h.t = hitT;
    h.instId = instId;
    h.triId = triId;
    h.bary = bary;

    GpuInstanceDesc inst = g_insts[instId];
    GpuMeshDesc mesh = g_meshes[inst.meshId];
    h.matId = inst.matId;

    uint i0 = g_indices[mesh.idxOffset + triId * 3u + 0u];
    uint i1 = g_indices[mesh.idxOffset + triId * 3u + 1u];
    uint i2 = g_indices[mesh.idxOffset + triId * 3u + 2u];

    GpuVertex v0 = g_verts[mesh.vtxOffset + i0];
    GpuVertex v1 = g_verts[mesh.vtxOffset + i1];
    GpuVertex v2 = g_verts[mesh.vtxOffset + i2];

    float bu = bary.x, bv = bary.y, bw = 1.0f - bu - bv;
    float3 p0 = XformPoint(inst.model0, inst.model1, inst.model2, v0.pos);
    float3 p1 = XformPoint(inst.model0, inst.model1, inst.model2, v1.pos);
    float3 p2 = XformPoint(inst.model0, inst.model1, inst.model2, v2.pos);
    h.pos = bw * p0 + bu * p1 + bv * p2;

    // Previous-frame world position (supports both rigid transforms AND deforming water vertices!)
    if (mesh.isDeforming != 0u) {
        float3 pp0 = XformPoint(inst.prev0, inst.prev1, inst.prev2, g_prevVerts[mesh.vtxOffset + i0].pos);
        float3 pp1 = XformPoint(inst.prev0, inst.prev1, inst.prev2, g_prevVerts[mesh.vtxOffset + i1].pos);
        float3 pp2 = XformPoint(inst.prev0, inst.prev1, inst.prev2, g_prevVerts[mesh.vtxOffset + i2].pos);
        h.prevPos = bw * pp0 + bu * pp1 + bv * pp2;
    } else {
        float3 pLoc = bw * v0.pos + bu * v1.pos + bv * v2.pos;
        h.prevPos = XformPoint(inst.prev0, inst.prev1, inst.prev2, pLoc);
    }

    float3 n0 = XformDir(inst.model0, inst.model1, inst.model2, v0.nrm);
    float3 n1 = XformDir(inst.model0, inst.model1, inst.model2, v1.nrm);
    float3 n2 = XformDir(inst.model0, inst.model1, inst.model2, v2.nrm);
    float3 nRaw = bw * n0 + bu * n1 + bv * n2;
    float nLen = max(1e-8f, length(nRaw));
    h.nrm = nRaw / nLen;

    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    h.geoNrm = normalize(cross(e1, e2));
    if (dot(h.geoNrm, h.nrm) < 0.0f) h.geoNrm = -h.geoNrm;

    MakeOnb(h.nrm, h.s, h.tVec);

    // Exact barycentric triangle-plane normal derivatives (dn_du, dn_dv) along (s, t)!
    float g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2);
    float detG = g11 * g22 - g12 * g12;
    if (abs(detG) > 1e-14f) {
        float invG = 1.0f / detG;
        float3 dn1 = n1 - n0;
        float3 dn2 = n2 - n0;

        float r1s = dot(h.s, e1), r2s = dot(h.s, e2);
        float da_s = (g22 * r1s - g12 * r2s) * invG;
        float db_s = (-g12 * r1s + g11 * r2s) * invG;
        float3 dnsRaw = da_s * dn1 + db_s * dn2;
        h.dn_du = (dnsRaw - dot(dnsRaw, h.nrm) * h.nrm) / nLen;

        float r1t = dot(h.tVec, e1), r2t = dot(h.tVec, e2);
        float da_t = (g22 * r1t - g12 * r2t) * invG;
        float db_t = (-g12 * r1t + g11 * r2t) * invG;
        float3 dntRaw = da_t * dn1 + db_t * dn2;
        h.dn_dv = (dntRaw - dot(dntRaw, h.nrm) * h.nrm) / nLen;
    } else {
        h.dn_du = float3(0, 0, 0);
        h.dn_dv = float3(0, 0, 0);
    }
    return h;
}

SurfaceHit TraceClosest(float3 ro, float3 rd, float tMin, float tMax) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = tMin;
    ray.TMax = tMax;
    q.TraceRayInline(g_tlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, ray);
    while (q.Proceed()) {}
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        return EvalHitGeometry(q.CommittedInstanceID(), q.CommittedPrimitiveIndex(),
                               q.CommittedTriangleBarycentrics(), q.CommittedRayT());
    }
    SurfaceHit miss = (SurfaceHit)0;
    miss.hit = false;
    return miss;
}

bool TraceVisible(float3 a, float3 b) {
    float3 d = b - a;
    float dist = length(d);
    if (dist <= 2e-4f) return true;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    RayDesc ray;
    ray.Origin = a;
    ray.Direction = d / dist;
    ray.TMin = 2e-4f;
    ray.TMax = dist - 2e-4f;
    q.TraceRayInline(g_tlas, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFFu, ray);
    while (q.Proceed()) {}
    return (q.CommittedStatus() == COMMITTED_NOTHING);
}

// Atomic float32 addition into uint buffer (standard CAS loop for exact HDR splatting)
void AtomicAddFloat(uint idx, float val) {
    if (val == 0.0f || isnan(val) || isinf(val)) return;
    uint expected = g_ltSplat[idx];
    [loop] for (uint iter = 0u; iter < 64u; ++iter) {
        uint desired = asuint(asfloat(expected) + val);
        uint prev;
        InterlockedCompareExchange(g_ltSplat[idx], expected, desired, prev);
        if (prev == expected) break;
        expected = prev;
    }
}

float Luminance(float3 c) {
    return max(0.0f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
}

// Direct diffuse lighting (1-sample NEE onto disk area light)
float3 EvalDirectAreaLight(float3 P, float3 N, float3 albedo, inout uint rng) {
    float3 lOff;
    float3 xL = SampleDiskLight(float2(RngNext(rng), RngNext(rng)), g_frame.light, lOff);
    float3 toL = xL - P;
    float d2 = dot(toL, toL);
    float dist = sqrt(d2);
    float3 wi = toL / max(1e-6f, dist);
    float cos0 = dot(wi, N);
    float cosL = dot(-wi, g_frame.light.normal);
    if (cos0 <= 0.0f || cosL <= 0.0f) return float3(0, 0, 0);
    if (!TraceVisible(P + N * 1e-4f, xL)) return float3(0, 0, 0);
    float G = (cos0 * cosL) / max(1e-6f, d2);
    return (albedo * kInvPi) * (g_frame.light.color * g_frame.light.intensity) * (G * g_frame.light.area);
}

// Clean shared primary shading for dielectric/conductor objects (glass, brass, water)
// so full-scene renders are consistent across all caustic integrators (bypassed in --caustics-only mode).
float3 ShadeSpecularPrimary(uint2 px, inout uint rng) {
    float3 ro, rd;
    GenCameraRay(float2(px) + 0.5f, g_frame.camPos_fovY, g_frame.camFwd_aspect,
                 g_frame.camRight_pad, g_frame.camUp_pad, g_frame.width, g_frame.height, ro, rd);
    float3 L = float3(0, 0, 0);
    float3 beta = float3(1, 1, 1);
    [loop] for (uint b = 0u; b < 5u; ++b) {
        SurfaceHit h = TraceClosest(ro, rd, 1e-4f, 1e4f);
        if (!h.hit) { L += beta * g_frame.envIntensity; break; }
        GpuMaterial m = g_mats[h.matId];
        bool front = (dot(h.nrm, -rd) >= 0.0f);
        float3 N = front ? h.nrm : -h.nrm;
        float3 wo = -rd;
        if (m.kind == MAT_DIFFUSE) {
            float3 alb = EvalDiffuseAlbedo(m, h.pos);
            L += beta * (EvalDirectAreaLight(h.pos, N, alb, rng) + alb * 0.03f);
            break;
        } else if (m.kind == MAT_CONDUCTOR) {
            float3 F = FresnelConductorSchlick(max(0.0f, dot(wo, N)), m.albedo);
            float3 wi = reflect(-wo, N);
            if (m.roughness >= 1e-3f) {
                float3 s, t; MakeOnb(N, s, t);
                float3 woL = float3(dot(wo, s), dot(wo, t), max(1e-4f, dot(wo, N)));
                float3 hL = SampleGgxVndf(float2(RngNext(rng), RngNext(rng)), woL, m.roughness);
                float3 H = normalize(hL.x * s + hL.y * t + hL.z * N);
                wi = reflect(-wo, H);
                if (dot(wi, N) <= 0.0f) break;
            }
            float denom = dot(wi, g_frame.light.normal);
            if (denom < -1e-5f) {
                float tL = dot(g_frame.light.pos - h.pos, g_frame.light.normal) / denom;
                if (tL > 1e-4f && length(h.pos + tL * wi - g_frame.light.pos) <= g_frame.light.radius && TraceVisible(h.pos + N * 1e-4f, h.pos + tL * wi)) {
                    L += beta * F * (g_frame.light.color * g_frame.light.intensity);
                    break;
                }
            }
            beta *= F;
            ro = h.pos + N * 1e-4f; rd = wi;
        } else {
            float etaI = front ? 1.0f : m.ior;
            float etaT = front ? m.ior : 1.0f;
            float F = FresnelDielectric(dot(wo, N), etaI, etaT);
            float3 wt;
            if (RngNext(rng) < F || !RefractVec(wo, N, etaI, etaT, wt)) {
                rd = reflect(-wo, N);
                ro = h.pos + N * 1e-4f;
            } else {
                beta *= m.albedo;
                rd = wt;
                ro = h.pos - N * 1e-4f;
            }
            float denom = dot(rd, g_frame.light.normal);
            if (denom < -1e-5f) {
                float tL = dot(g_frame.light.pos - h.pos, g_frame.light.normal) / denom;
                if (tL > 1e-4f && length(h.pos + tL * rd - g_frame.light.pos) <= g_frame.light.radius && TraceVisible(ro, h.pos + tL * rd)) {
                    L += beta * (g_frame.light.color * g_frame.light.intensity);
                    break;
                }
            }
        }
    }
    return L;
}

#endif // STIMS_COMMON_HLSLI
