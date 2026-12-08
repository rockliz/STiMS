#include "scenes/scenes.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static constexpr float kPi = 3.14159265358979323846f;

static inline Float3 F3(float x, float y, float z) { return {x, y, z}; }
static inline Float3 Sub(Float3 a, Float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Float3 Add(Float3 a, Float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Float3 Mul(Float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float Dot(Float3 a, Float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Float3 Cross(Float3 a, Float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline Float3 Norm(Float3 a) {
    float l = std::sqrt(Dot(a, a));
    return (l > 1e-12f) ? Mul(a, 1.0f / l) : F3(0, 1, 0);
}

static CameraState LookAt(Float3 eye, Float3 target, Float3 upHint, float fovDeg) {
    CameraState c{};
    Float3 f = Norm(Sub(target, eye));
    Float3 r = Norm(Cross(f, upHint));
    Float3 u = Cross(r, f);
    c.pos[0] = eye.x; c.pos[1] = eye.y; c.pos[2] = eye.z;
    c.fwd[0] = f.x;   c.fwd[1] = f.y;   c.fwd[2] = f.z;
    c.right[0] = r.x; c.right[1] = r.y; c.right[2] = r.z;
    c.up[0] = u.x;    c.up[1] = u.y;    c.up[2] = u.z;
    c.fovY = fovDeg * (kPi / 180.0f);
    return c;
}

static MeshData MakeQuad(Float3 c, Float3 uVec, Float3 vVec, uint32_t matId) {
    MeshData m;
    m.matId = matId;
    Float3 n = Norm(Cross(uVec, vVec));
    Float3 p0 = Sub(Sub(c, uVec), vVec);
    Float3 p1 = Sub(Add(c, uVec), vVec);
    Float3 p2 = Add(Add(c, uVec), vVec);
    Float3 p3 = Add(Sub(c, uVec), vVec);
    for (auto p : {p0, p1, p2, p3}) {
        m.verts.push_back({p.x, p.y, p.z, 0, n.x, n.y, n.z, 0});
    }
    m.indices = {0, 1, 2, 0, 2, 3};
    m.prevVerts = m.verts;
    return m;
}

static MeshData MakeSphere(float R, uint32_t nLon, uint32_t nLat, uint32_t matId, bool isCaster, uint32_t chainDepth) {
    MeshData m;
    m.matId = matId;
    m.isCaster = isCaster;
    m.chainDepth = chainDepth;
    nLon = std::max(8u, nLon);
    nLat = std::max(4u, nLat);

    m.verts.push_back({0, R, 0, 0, 0, 1, 0, 0});
    for (uint32_t j = 1; j < nLat; ++j) {
        float th = kPi * float(j) / float(nLat);
        float st = std::sin(th), ct = std::cos(th);
        for (uint32_t i = 0; i < nLon; ++i) {
            float ph = 2.0f * kPi * float(i) / float(nLon);
            float nx = st * std::cos(ph), ny = ct, nz = st * std::sin(ph);
            m.verts.push_back({R * nx, R * ny, R * nz, 0, nx, ny, nz, 0});
        }
    }
    m.verts.push_back({0, -R, 0, 0, 0, -1, 0, 0});

    for (uint32_t i = 0; i < nLon; ++i) {
        uint32_t i1 = 1 + i, i2 = 1 + (i + 1) % nLon;
        m.indices.insert(m.indices.end(), {0, i2, i1});
    }
    for (uint32_t j = 0; j + 2 < nLat; ++j) {
        uint32_t r0 = 1 + j * nLon, r1 = 1 + (j + 1) * nLon;
        for (uint32_t i = 0; i < nLon; ++i) {
            uint32_t in = (i + 1) % nLon;
            uint32_t a = r0 + i, b = r0 + in, c = r1 + i, d = r1 + in;
            m.indices.insert(m.indices.end(), {a, b, c, b, d, c});
        }
    }
    uint32_t bot = (uint32_t)m.verts.size() - 1;
    uint32_t lr = 1 + (nLat - 2) * nLon;
    for (uint32_t i = 0; i < nLon; ++i) {
        uint32_t i1 = lr + i, i2 = lr + (i + 1) % nLon;
        m.indices.insert(m.indices.end(), {bot, i1, i2});
    }
    m.prevVerts = m.verts;
    return m;
}

// Open curved metallic ring (inner concave wall casts classic cardioid caustic onto floor!)
static MeshData MakeRingBand(float R, float height, uint32_t nSeg, uint32_t matId, bool inwardNormals) {
    MeshData m;
    m.matId = matId;
    m.isCaster = true;
    m.chainDepth = 1;
    nSeg = std::max(8u, nSeg);
    float nSign = inwardNormals ? -1.0f : 1.0f;
    for (uint32_t i = 0; i < nSeg; ++i) {
        float ph = 2.0f * kPi * float(i) / float(nSeg);
        float c = std::cos(ph), s = std::sin(ph);
        m.verts.push_back({R * c, 0.0f,   R * s, 0, nSign * c, 0.0f, nSign * s, 0});
        m.verts.push_back({R * c, height, R * s, 0, nSign * c, 0.0f, nSign * s, 0});
    }
    for (uint32_t i = 0; i < nSeg; ++i) {
        uint32_t in = (i + 1) % nSeg;
        uint32_t a = 2 * i, b = 2 * i + 1, c = 2 * in, d = 2 * in + 1;
        if (inwardNormals) {
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        } else {
            m.indices.insert(m.indices.end(), {a, b, c, b, d, c});
        }
    }
    m.prevVerts = m.verts;
    return m;
}

// Lathe of revolution given (y, r) profile points -> smooth analytical revolution normals
static MeshData MakeLathe(const std::vector<std::pair<float, float>>& prof, uint32_t nSeg,
                          uint32_t matId, bool isCaster, uint32_t chainDepth) {
    MeshData m;
    m.matId = matId;
    m.isCaster = isCaster;
    m.chainDepth = chainDepth;
    nSeg = std::max(8u, nSeg);
    uint32_t np = (uint32_t)prof.size();
    std::vector<float> nr(np), ny(np);
    for (uint32_t j = 0; j < np; ++j) {
        uint32_t j0 = (j > 0) ? j - 1 : 0;
        uint32_t j1 = (j + 1 < np) ? j + 1 : np - 1;
        float dr = prof[j1].second - prof[j0].second;
        float dy = prof[j1].first - prof[j0].first;
        // Outward normal in (r, y) plane is (dy, -dr) normalized
        float len = std::sqrt(dr * dr + dy * dy);
        nr[j] = (len > 1e-8f) ? (dy / len) : 1.0f;
        ny[j] = (len > 1e-8f) ? (-dr / len) : 0.0f;
    }
    for (uint32_t j = 0; j < np; ++j) {
        float y = prof[j].first, r = prof[j].second;
        for (uint32_t i = 0; i < nSeg; ++i) {
            float ph = 2.0f * kPi * float(i) / float(nSeg);
            float c = std::cos(ph), s = std::sin(ph);
            m.verts.push_back({r * c, y, r * s, 0, nr[j] * c, ny[j], nr[j] * s, 0});
        }
    }
    for (uint32_t j = 0; j + 1 < np; ++j) {
        uint32_t r0 = j * nSeg, r1 = (j + 1) * nSeg;
        for (uint32_t i = 0; i < nSeg; ++i) {
            uint32_t in = (i + 1) % nSeg;
            uint32_t a = r0 + i, b = r0 + in, c = r1 + i, d = r1 + in;
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        }
    }
    m.prevVerts = m.verts;
    return m;
}

static MeshData MakeTorus(float Rmaj, float Rmin, uint32_t nMaj, uint32_t nMin, uint32_t matId, bool isCaster) {
    MeshData m;
    m.matId = matId;
    m.isCaster = isCaster;
    m.chainDepth = 1;
    for (uint32_t j = 0; j < nMaj; ++j) {
        float u = 2.0f * kPi * float(j) / float(nMaj);
        float cu = std::cos(u), su = std::sin(u);
        for (uint32_t i = 0; i < nMin; ++i) {
            float v = 2.0f * kPi * float(i) / float(nMin);
            float cv = std::cos(v), sv = std::sin(v);
            float r = Rmaj + Rmin * cv;
            float px = r * cu, py = Rmin * sv, pz = r * su;
            float nx = cv * cu, ny = sv, nz = cv * su;
            m.verts.push_back({px, py, pz, 0, nx, ny, nz, 0});
        }
    }
    for (uint32_t j = 0; j < nMaj; ++j) {
        uint32_t jn = (j + 1) % nMaj;
        for (uint32_t i = 0; i < nMin; ++i) {
            uint32_t in = (i + 1) % nMin;
            uint32_t a = j * nMin + i, b = j * nMin + in, c = jn * nMin + i, d = jn * nMin + in;
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        }
    }
    m.prevVerts = m.verts;
    return m;
}

// Animated multi-octave sinusoidal water heightfield grid
static void EvalWaterGrid(MeshData& m, float halfSize, uint32_t N, float baseY, float tSec) {
    m.verts.resize((size_t)(N + 1) * (N + 1));
    struct Wave { float kx, kz, amp, omega; };
    const Wave waves[4] = {
        { 5.5f,  2.2f, 0.024f, 3.2f },
        {-3.8f,  6.1f, 0.018f, 4.1f },
        { 8.2f, -5.4f, 0.011f, 5.5f },
        {-7.1f, -8.5f, 0.008f, 6.4f },
    };
    for (uint32_t j = 0; j <= N; ++j) {
        float z = -halfSize + 2.0f * halfSize * float(j) / float(N);
        for (uint32_t i = 0; i <= N; ++i) {
            float x = -halfSize + 2.0f * halfSize * float(i) / float(N);
            float h = baseY;
            float dhdx = 0.0f, dhdz = 0.0f;
            for (const auto& w : waves) {
                float ph = w.kx * x + w.kz * z - w.omega * tSec;
                h += w.amp * std::sin(ph);
                float c = w.amp * std::cos(ph);
                dhdx += c * w.kx;
                dhdz += c * w.kz;
            }
            Float3 n = Norm(F3(-dhdx, 1.0f, -dhdz));
            m.verts[(size_t)j * (N + 1) + i] = {x, h, z, 0, n.x, n.y, n.z, 0};
        }
    }
}

static MeshData MakeWaterGrid(float halfSize, uint32_t N, float baseY, uint32_t matId) {
    MeshData m;
    m.matId = matId;
    m.isCaster = true;
    m.chainDepth = 1;
    m.isDeforming = true;
    EvalWaterGrid(m, halfSize, N, baseY, 0.0f);
    m.prevVerts = m.verts;
    for (uint32_t j = 0; j < N; ++j) {
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t a = j * (N + 1) + i;
            uint32_t b = a + 1;
            uint32_t c = a + (N + 1);
            uint32_t d = c + 1;
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        }
    }
    return m;
}

static void AddRoom(Scene& s, uint32_t floorMat, uint32_t wallMat, uint32_t leftMat, uint32_t rightMat, float halfW = 1.8f, float height = 2.6f) {
    auto addQuadInst = [&](MeshData md) {
        uint32_t id = (uint32_t)s.meshes.size();
        s.meshes.push_back(std::move(md));
        SceneInstance inst{};
        inst.meshId = id;
        s.instances.push_back(inst);
    };
    // Floor y = 0 (normal +Y)
    addQuadInst(MakeQuad(F3(0, 0, 0), F3(halfW, 0, 0), F3(0, 0, -halfW), floorMat));
    // Ceiling y = height (normal -Y)
    addQuadInst(MakeQuad(F3(0, height, 0), F3(halfW, 0, 0), F3(0, 0, halfW), wallMat));
    // Back wall z = -halfW (normal +Z)
    addQuadInst(MakeQuad(F3(0, height * 0.5f, -halfW), F3(halfW, 0, 0), F3(0, height * 0.5f, 0), wallMat));
    // Left wall x = -halfW (normal +X)
    addQuadInst(MakeQuad(F3(-halfW, height * 0.5f, 0), F3(0, 0, halfW), F3(0, height * 0.5f, 0), leftMat));
    // Right wall x = +halfW (normal -X)
    addQuadInst(MakeQuad(F3(halfW, height * 0.5f, 0), F3(0, 0, -halfW), F3(0, height * 0.5f, 0), rightMat));
    // Front wall z = +halfW + 0.8f (normal -Z, safely behind all cameras so curved mirrors reflect a full lit room!)
    addQuadInst(MakeQuad(F3(0, height * 0.5f, halfW + 0.8f), F3(-halfW, 0, 0), F3(0, height * 0.5f, 0), wallMat));
}

void Scene::Build(const SceneParams& p) {
    params = p;
    materials.clear();
    meshes.clear();
    instances.clear();

    // Common room materials
    materials.push_back({{0.72f, 0.70f, 0.66f}, 1.0f, 1.0f, MAT_DIFFUSE, 1u, 0}); // 0: checkered floor
    materials.push_back({{0.70f, 0.68f, 0.64f}, 1.0f, 1.0f, MAT_DIFFUSE, 0u, 0}); // 1: neutral wall
    materials.push_back({{0.72f, 0.22f, 0.18f}, 1.0f, 1.0f, MAT_DIFFUSE, 0u, 0}); // 2: red left wall
    materials.push_back({{0.20f, 0.58f, 0.26f}, 1.0f, 1.0f, MAT_DIFFUSE, 0u, 0}); // 3: green right wall

    if (p.name == "glass_sphere") {
        // Material 4: Solid glass sphere (IOR 1.5, m=2 double refraction)
        materials.push_back({{0.98f, 0.99f, 1.00f}, p.roughness, 1.50f, MAT_DIELECTRIC, 0u, 0});
        AddRoom(*this, 0, 1, 2, 3);

        uint32_t sphId = (uint32_t)meshes.size();
        meshes.push_back(MakeSphere(0.38f, p.tess, std::max(6u, p.tess / 2), 4, true, 2));
        SceneInstance inst{};
        inst.meshId = sphId;
        inst.pos[0] = 0.0f; inst.pos[1] = 0.50f; inst.pos[2] = 0.0f;
        inst.isCaster = true;
        inst.chainDepth = 2;
        inst.boundRadius = 0.39f;
        instances.push_back(inst);

        light.pos[0] = 0.32f; light.pos[1] = 2.15f; light.pos[2] = -0.18f;
        light.normal[0] = 0.0f; light.normal[1] = -1.0f; light.normal[2] = 0.0f;
        light.radius = 0.10f;
        light.area = kPi * light.radius * light.radius;
        light.intensity = 180.0f;
        light.color[0] = 1.0f; light.color[1] = 0.96f; light.color[2] = 0.88f;
    } else if (p.name == "curved_ring") {
        // Material 4: Polished golden brass ring (m=1 reflective cardioid caustic with sharp cusp!)
        materials.push_back({{0.96f, 0.78f, 0.38f}, p.roughness, 1.0f, MAT_CONDUCTOR, 1u, 0});
        AddRoom(*this, 0, 1, 2, 3);

        // Concave inner wall casts classic cardioid caustic onto floor inside ring
        uint32_t ringIn = (uint32_t)meshes.size();
        meshes.push_back(MakeRingBand(0.45f, 0.24f, p.tess, 4, true));
        SceneInstance instIn{};
        instIn.meshId = ringIn;
        instIn.pos[0] = 0.0f; instIn.pos[1] = 0.002f; instIn.pos[2] = 0.0f;
        instIn.isCaster = true;
        instIn.chainDepth = 1;
        instIn.boundCenterLocal[1] = 0.12f;
        instIn.boundRadius = 0.48f;
        instances.push_back(instIn);

        // Outer wall (thin shell visually)
        uint32_t ringOut = (uint32_t)meshes.size();
        meshes.push_back(MakeRingBand(0.47f, 0.24f, p.tess, 4, false));
        SceneInstance instOut{};
        instOut.meshId = ringOut;
        instOut.pos[0] = 0.0f; instOut.pos[1] = 0.002f; instOut.pos[2] = 0.0f;
        instOut.isCaster = false;
        instances.push_back(instOut);

        light.pos[0] = 0.65f; light.pos[1] = 0.95f; light.pos[2] = -0.55f;
        Float3 ln = Norm(Sub(F3(0, 0.08f, 0), F3(light.pos[0], light.pos[1], light.pos[2])));
        light.normal[0] = ln.x; light.normal[1] = ln.y; light.normal[2] = ln.z;
        light.radius = 0.06f;
        light.area = kPi * light.radius * light.radius;
        light.intensity = 320.0f;
        light.color[0] = 1.0f; light.color[1] = 0.94f; light.color[2] = 0.84f;
    } else if (p.name == "oil_lamp") {
        // Oil lamp scene: curved golden brass reservoir + curved refractive glass chimney
        materials.push_back({{0.92f, 0.72f, 0.28f}, std::max(p.roughness, 0.04f), 1.0f, MAT_CONDUCTOR, 1u, 0}); // 4: brass
        materials.push_back({{0.97f, 0.98f, 1.00f}, p.roughness, 1.48f, MAT_DIELECTRIC, 1u, 0});                // 5: glass chimney
        AddRoom(*this, 0, 1, 2, 3);

        // Brass base reservoir lathe (y in [0.0, 0.28])
        std::vector<std::pair<float, float>> brassProf = {
            {0.00f, 0.22f}, {0.04f, 0.24f}, {0.10f, 0.20f}, {0.16f, 0.25f},
            {0.22f, 0.22f}, {0.26f, 0.13f}, {0.29f, 0.11f}
        };
        uint32_t brassId = (uint32_t)meshes.size();
        meshes.push_back(MakeLathe(brassProf, p.tess, 4, true, 1));
        SceneInstance instB{};
        instB.meshId = brassId;
        instB.isCaster = true;
        instB.chainDepth = 1;
        instB.boundCenterLocal[1] = 0.14f;
        instB.boundRadius = 0.28f;
        instances.push_back(instB);

        // Bulged curved glass chimney (y in [0.29, 0.78]) — single curved refractive shell (m=1)
        std::vector<std::pair<float, float>> glassProf = {
            {0.29f, 0.11f}, {0.35f, 0.16f}, {0.43f, 0.19f}, {0.52f, 0.17f},
            {0.62f, 0.12f}, {0.72f, 0.10f}, {0.78f, 0.11f}
        };
        uint32_t glassId = (uint32_t)meshes.size();
        meshes.push_back(MakeLathe(glassProf, p.tess, 5, true, 1));
        SceneInstance instG{};
        instG.meshId = glassId;
        instG.isCaster = true;
        instG.chainDepth = 1;
        instG.boundCenterLocal[1] = 0.53f;
        instG.boundRadius = 0.28f;
        instances.push_back(instG);

        // Bright warm flame light casting curved glass chimney caustics onto foreground-left table!
        light.pos[0] = 0.55f; light.pos[1] = 1.05f; light.pos[2] = -0.35f;
        Float3 ln = Norm(Sub(F3(0, 0.48f, 0), F3(light.pos[0], light.pos[1], light.pos[2])));
        light.normal[0] = ln.x; light.normal[1] = ln.y; light.normal[2] = ln.z;
        light.radius = 0.06f;
        light.area = kPi * light.radius * light.radius;
        light.intensity = 520.0f;
        light.color[0] = 1.0f; light.color[1] = 0.84f; light.color[2] = 0.56f;
    } else if (p.name == "water_pool") {
        // Adversarial multi-branch rippling water surface (m=1 refraction, IOR 1.333)
        // Positioned above & slightly behind floor ROI so oblique sunlight refracts a vivid
        // multi-branch caustic web directly onto the unobstructed foreground floor!
        materials.push_back({{0.92f, 0.98f, 1.00f}, p.roughness, 1.333f, MAT_DIELECTRIC, 1u, 0}); // 4: water
        AddRoom(*this, 0, 1, 2, 3);

        uint32_t gridN = std::clamp(p.tess, 16u, 128u);
        uint32_t waterId = (uint32_t)meshes.size();
        meshes.push_back(MakeWaterGrid(0.65f, gridN, 0.68f, 4));
        SceneInstance instW{};
        instW.meshId = waterId;
        instW.pos[0] = 0.0f; instW.pos[1] = 0.0f; instW.pos[2] = -0.35f;
        instW.isCaster = true;
        instW.chainDepth = 1;
        instW.boundCenterLocal[1] = 0.68f;
        instW.boundRadius = 0.95f;
        instances.push_back(instW);

        light.pos[0] = 0.15f; light.pos[1] = 2.15f; light.pos[2] = -1.10f;
        Float3 ln = Norm(Sub(F3(0, 0.68f, -0.35f), F3(light.pos[0], light.pos[1], light.pos[2])));
        light.normal[0] = ln.x; light.normal[1] = ln.y; light.normal[2] = ln.z;
        light.radius = 0.07f;
        light.area = kPi * light.radius * light.radius;
        light.intensity = 340.0f;
        light.color[0] = 1.0f; light.color[1] = 0.97f; light.color[2] = 0.90f;
    } else {
        // "curved_mv": Curved glossy/mirror motion vector benchmark (sphere + cylinder + torus in checkerboard room)
        materials[0].flags = 1u; // checkerboard floor
        materials[1].flags = 1u; // checkerboard walls for sharp reflected parallax signal!
        materials[2].flags = 1u;
        materials[3].flags = 1u;
        materials.push_back({{0.95f, 0.92f, 0.86f}, p.roughness, 1.0f, MAT_CONDUCTOR, 1u, 0}); // 4: chrome/brass
        AddRoom(*this, 0, 1, 2, 3, 2.4f, 3.0f);

        uint32_t sId = (uint32_t)meshes.size();
        meshes.push_back(MakeSphere(0.42f, p.tess, std::max(8u, p.tess / 2), 4, true, 1));
        SceneInstance iS{}; iS.meshId = sId; iS.pos[0] = -0.58f; iS.pos[1] = 0.55f; iS.pos[2] = 0.0f; iS.isCaster = true; iS.boundRadius = 0.43f;
        instances.push_back(iS);

        uint32_t tId = (uint32_t)meshes.size();
        meshes.push_back(MakeTorus(0.32f, 0.13f, p.tess, std::max(12u, p.tess / 2), 4, true));
        SceneInstance iT{}; iT.meshId = tId; iT.pos[0] = 0.58f; iT.pos[1] = 0.55f; iT.pos[2] = -0.10f; iT.isCaster = true; iT.boundRadius = 0.46f;
        instances.push_back(iT);

        light.pos[0] = 0.0f; light.pos[1] = 2.80f; light.pos[2] = 0.30f;
        light.normal[0] = 0.0f; light.normal[1] = -1.0f; light.normal[2] = 0.0f;
        light.radius = 0.35f;
        light.area = kPi * light.radius * light.radius;
        light.intensity = 45.0f;
        light.color[0] = 1.0f; light.color[1] = 0.98f; light.color[2] = 0.95f;
    }

    UpdateFrame(0);
    // For frame 0, prev == current
    prevCam = cam;
    for (int k = 0; k < 3; ++k) {
        light.prevPos[k] = light.pos[k];
        light.prevNormal[k] = light.normal[k];
    }
    for (auto& inst : instances) {
        std::memcpy(inst.prevPos, inst.pos, sizeof(inst.pos));
        inst.prevRotY = inst.rotY;
    }
    for (auto& m : meshes) m.prevVerts = m.verts;
}

void Scene::UpdateFrame(uint32_t frameIdx) {
    // Save previous frame state first
    prevCam = cam;
    for (int k = 0; k < 3; ++k) {
        light.prevPos[k] = light.pos[k];
        light.prevNormal[k] = light.normal[k];
    }
    for (auto& inst : instances) {
        std::memcpy(inst.prevPos, inst.pos, sizeof(inst.pos));
        inst.prevRotY = inst.rotY;
    }
    for (auto& m : meshes) {
        if (m.isDeforming) m.prevVerts = m.verts;
    }

    float t = float(frameIdx) * dt * params.animSpeed;

    if (params.name == "glass_sphere") {
        // Smooth 60 FPS sphere & light motion (~1.2 m/s peak => ~2 cm/frame)
        auto& sph = instances.back();
        sph.pos[0] = 0.22f * std::sin(t * 2.5f);
        sph.pos[1] = 0.50f;
        sph.pos[2] = 0.12f * std::cos(t * 2.0f) - 0.12f;
        light.pos[0] = 0.32f + 0.15f * std::sin(t * 1.8f);
        light.pos[2] = -0.18f + 0.10f * std::cos(t * 1.4f);
        cam = LookAt(F3(0.0f, 1.55f, 1.95f), F3(0.0f, 0.28f, 0.05f), F3(0, 1, 0), 40.0f);
    } else if (params.name == "curved_ring") {
        // Light orbits smoothly above ring -> rotating cardioid cusp!
        float ang = -0.70f + t * 1.4f;
        light.pos[0] = 0.85f * std::cos(ang);
        light.pos[1] = 0.92f;
        light.pos[2] = 0.85f * std::sin(ang);
        Float3 ln = Norm(Sub(F3(0, 0.05f, 0), F3(light.pos[0], light.pos[1], light.pos[2])));
        light.normal[0] = ln.x; light.normal[1] = ln.y; light.normal[2] = ln.z;
        cam = LookAt(F3(0.0f, 1.30f, 1.15f), F3(0.0f, 0.05f, 0.0f), F3(0, 1, 0), 40.0f);
    } else if (params.name == "oil_lamp") {
        // Swinging lamp light + gentle camera drift
        float ang = -0.65f + 0.35f * std::sin(t * 2.4f);
        light.pos[0] = 0.55f * std::cos(ang);
        light.pos[1] = 0.90f + 0.06f * std::cos(t * 2.4f);
        light.pos[2] = 0.55f * std::sin(ang);
        Float3 ln = Norm(Sub(F3(0, 0.42f, 0), F3(light.pos[0], light.pos[1], light.pos[2])));
        light.normal[0] = ln.x; light.normal[1] = ln.y; light.normal[2] = ln.z;
        cam = LookAt(F3(0.18f * std::sin(t * 1.1f), 0.72f, 1.35f), F3(0.0f, 0.34f, 0.0f), F3(0, 1, 0), 38.0f);
    } else if (params.name == "water_pool") {
        uint32_t gridN = std::clamp(params.tess, 16u, 128u);
        EvalWaterGrid(meshes.back(), 0.65f, gridN, 0.68f, t);
        cam = LookAt(F3(0.0f, 1.45f, 1.85f), F3(0.0f, 0.15f, 0.05f), F3(0, 1, 0), 42.0f);
    } else {
        // curved_mv: orbiting camera at ~2.5 m/s (~4 cm/frame) + rotating torus
        float ang = t * 1.4f;
        Float3 eye = F3(1.85f * std::sin(ang), 0.95f + 0.12f * std::sin(t * 2.0f), 1.85f * std::cos(ang));
        cam = LookAt(eye, F3(0.0f, 0.55f, -0.05f), F3(0, 1, 0), 45.0f);
        if (instances.size() >= 2) {
            instances.back().rotY = t * 1.2f;
        }
    }
}

static void MakeRigid3x4(float out[12], const float pos[3], float rotY) {
    float c = std::cos(rotY), s = std::sin(rotY);
    out[0] = c;  out[1] = 0; out[2] = s;  out[3] = pos[0];
    out[4] = 0;  out[5] = 1; out[6] = 0;  out[7] = pos[1];
    out[8] = -s; out[9] = 0; out[10] = c; out[11] = pos[2];
}

static void MakeInvRigid3x4(float out[12], const float pos[3], float rotY) {
    float c = std::cos(rotY), s = std::sin(rotY);
    // R^T = [c 0 -s; 0 1 0; s 0 c], t' = -R^T * pos
    out[0] = c;  out[1] = 0; out[2] = -s; out[3] = -(c * pos[0] - s * pos[2]);
    out[4] = 0;  out[5] = 1; out[6] = 0;  out[7] = -pos[1];
    out[8] = s;  out[9] = 0; out[10] = c; out[11] = -(s * pos[0] + c * pos[2]);
}

std::vector<GpuInstanceDesc> Scene::PackInstances() const {
    std::vector<GpuInstanceDesc> out(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto& si = instances[i];
        GpuInstanceDesc d{};
        MakeRigid3x4(d.model, si.pos, si.rotY);
        MakeRigid3x4(d.prevModel, si.prevPos, si.prevRotY);
        MakeInvRigid3x4(d.invModel, si.pos, si.rotY);
        d.meshId = si.meshId;
        d.matId = meshes[si.meshId].matId;
        d.isCaster = si.isCaster ? 1u : 0u;
        d.chainDepth = si.chainDepth;
        out[i] = d;
    }
    return out;
}

std::vector<GpuCasterBounds> Scene::PackCasters() const {
    std::vector<GpuCasterBounds> out;
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto& si = instances[i];
        if (!si.isCaster) continue;
        const auto& mat = materials[meshes[si.meshId].matId];
        GpuCasterBounds b{};
        b.center[0] = si.pos[0] + si.boundCenterLocal[0];
        b.center[1] = si.pos[1] + si.boundCenterLocal[1];
        b.center[2] = si.pos[2] + si.boundCenterLocal[2];
        b.radius = si.boundRadius;
        b.prevCenter[0] = si.prevPos[0] + si.boundCenterLocal[0];
        b.prevCenter[1] = si.prevPos[1] + si.boundCenterLocal[1];
        b.prevCenter[2] = si.prevPos[2] + si.boundCenterLocal[2];
        b.instId = (uint32_t)i;
        b.meshId = si.meshId;
        b.chainDepth = si.chainDepth;
        b.isRefractive = (mat.kind == MAT_DIELECTRIC) ? 1u : 0u;
        b.ior = mat.ior;
        out.push_back(b);
    }
    return out;
}
