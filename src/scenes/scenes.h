#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Float3 { float x, y, z; };
struct Float4 { float x, y, z, w; };

// Shared GPU vertex layout (32 bytes, 16-byte friendly)
struct GpuVertex {
    float px, py, pz, pad0;
    float nx, ny, nz, pad1;
};

// Material kinds matching common.hlsli
enum MatKind : uint32_t {
    MAT_DIFFUSE    = 0,
    MAT_DIELECTRIC = 1,
    MAT_CONDUCTOR  = 2,
    MAT_EMISSIVE   = 3,
};

struct GpuMaterial {
    float albedo[3];
    float roughness;     // GGX alpha (0 = ideal delta)
    float ior;           // e.g. 1.5 for glass, 1.333 for water
    uint32_t kind;       // MatKind
    uint32_t flags;      // bit 0: checkerboard diffuse texture, bit 1: thin-walled/1-bounce caster
    float pad;
};

struct GpuMeshDesc {
    uint32_t vtxOffset;
    uint32_t idxOffset;
    uint32_t triCount;
    uint32_t matId;
    uint32_t isCaster;       // 1 if specular/refractive caustic caster
    uint32_t chainDepth;     // 1 (m=1 mirror/water/thin glass) or 2 (m=2 solid glass)
    uint32_t isDeforming;    // 1 for animated water vertices (prevVtxBuf holds t-1)
    uint32_t pad;
};

struct GpuInstanceDesc {
    float model[12];         // 3x4 row-major world transform (current frame t)
    float prevModel[12];     // 3x4 row-major world transform (previous frame t-1)
    float invModel[12];      // 3x4 row-major inverse world transform (current frame t)
    uint32_t meshId;
    uint32_t matId;
    uint32_t isCaster;
    uint32_t chainDepth;
};

struct GpuAreaLight {
    float pos[3];
    float radius;
    float normal[3];
    float intensity;         // radiance L_e
    float color[3];
    float area;
    float prevPos[3];
    float pad0;
    float prevNormal[3];
    float pad1;
};

struct GpuCasterBounds {
    float center[3];
    float radius;
    float prevCenter[3];
    uint32_t instId;
    uint32_t meshId;
    uint32_t chainDepth;
    uint32_t isRefractive;
    float ior;
};

struct CameraState {
    float pos[3];
    float fwd[3];
    float right[3];
    float up[3];
    float fovY; // radians
};

struct MeshData {
    std::vector<GpuVertex> verts;
    std::vector<GpuVertex> prevVerts;
    std::vector<uint32_t> indices;
    uint32_t matId = 0;
    bool isCaster = false;
    uint32_t chainDepth = 1;
    bool isDeforming = false;
};

struct SceneParams {
    std::string name = "glass_sphere";
    uint32_t tess = 64;          // radial tessellation for curved casters (12, 24, 48, 64, 96)
    float roughness = 0.0f;      // override roughness on hero specular caster
    float animSpeed = 1.0f;      // motion scale (0 = static, 1 = 60 FPS standard, 2 = fast)
};

struct SceneInstance {
    uint32_t meshId = 0;
    float pos[3] = {0, 0, 0};
    float prevPos[3] = {0, 0, 0};
    float rotY = 0.0f;
    float prevRotY = 0.0f;
    bool isCaster = false;
    uint32_t chainDepth = 1;
    float boundCenterLocal[3] = {0, 0, 0};
    float boundRadius = 0.5f;
};

struct Scene {
    SceneParams params;
    std::vector<GpuMaterial> materials;
    std::vector<MeshData> meshes;
    std::vector<SceneInstance> instances;
    GpuAreaLight light{};
    CameraState cam{};
    CameraState prevCam{};
    float dt = 1.0f / 60.0f;

    void Build(const SceneParams& p);
    void UpdateFrame(uint32_t frameIdx);
    std::vector<GpuInstanceDesc> PackInstances() const;
    std::vector<GpuCasterBounds> PackCasters() const;
};
