#include "core/vk_ctx.h"
#include "core/io_utils.h"
#include "scenes/scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

struct GpuFrameParams {
    float camPos[3], fovY;
    float camFwd[3], aspect;
    float camRight[3], pad0;
    float camUp[3], pad1;

    float prevCamPos[3], prevFovY;
    float prevCamFwd[3], prevAspect;
    float prevCamRight[3], pad2;
    float prevCamUp[3], pad3;

    GpuAreaLight light;

    uint32_t width;
    uint32_t height;
    uint32_t frameIdx;
    uint32_t seed;

    uint32_t numCasters;
    uint32_t numPhotons;
    uint32_t spp;
    uint32_t flags;

    uint32_t nCorrectors;
    uint32_t spatialTaps;
    uint32_t maxM;
    float sppmRadius;

    uint32_t sppmGridMask;
    uint32_t sspTileDim;
    float envIntensity;
    float padF;
};

static constexpr uint32_t kFlagUseIftPred  = 1u << 0;
static constexpr uint32_t kFlagUseInvCheck = 1u << 1;
static constexpr uint32_t kFlagUseTemporal = 1u << 2;
static constexpr uint32_t kFlagUseSpatial  = 1u << 3;
static constexpr uint32_t kFlagUseTwist    = 1u << 4;
static constexpr uint32_t kFlagDirectOnly  = 1u << 5; // when set: caustics-only (skip direct NEE)
static constexpr uint32_t kFlagAccum       = 1u << 6;
static constexpr uint32_t kFlagLtSplat     = 1u << 7;
static constexpr uint32_t kFlagSparkSeed   = 1u << 8;

struct CliArgs {
    std::string scene = "glass_sphere";
    std::string method = "stims";
    std::string outPrefix = "out/test";
    std::string spvDir = "build/spv";
    uint32_t width = 512;
    uint32_t height = 512;
    uint32_t frames = 8;
    int32_t freezeFrame = -1; // if >= 0, lock scene at this exact animation frame (for Ground Truth ref_lt!)
    uint32_t spp = 1;
    uint32_t photons = 65536;
    uint32_t seed = 1;
    uint32_t tess = 64;
    float roughness = 0.0f;
    float animSpeed = 1.0f;
    uint32_t nCorr = 1;
    uint32_t spatialTaps = 2;
    uint32_t maxM = 20;
    float sppmRadius = 0.035f;
    float exposure = 1.0f;
    bool useIft = true;
    bool useInv = true;
    bool useTemp = true;
    bool useSpat = true;
    bool causticsOnly = false;
    bool validate = false;
    bool selftest = false;
    bool saveNpy = true;
    bool saveMv = false;
};

static CliArgs ParseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto nextStr = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--scene") a.scene = nextStr();
        else if (s == "--method") a.method = nextStr();
        else if (s == "--out-prefix") a.outPrefix = nextStr();
        else if (s == "--spv-dir") a.spvDir = nextStr();
        else if (s == "--width") a.width = (uint32_t)std::stoul(nextStr());
        else if (s == "--height") a.height = (uint32_t)std::stoul(nextStr());
        else if (s == "--frames") a.frames = (uint32_t)std::stoul(nextStr());
        else if (s == "--freeze-frame") a.freezeFrame = std::stoi(nextStr());
        else if (s == "--spp") a.spp = (uint32_t)std::stoul(nextStr());
        else if (s == "--photons") a.photons = (uint32_t)std::stoul(nextStr());
        else if (s == "--seed") a.seed = (uint32_t)std::stoul(nextStr());
        else if (s == "--tess") a.tess = (uint32_t)std::stoul(nextStr());
        else if (s == "--rough") a.roughness = std::stof(nextStr());
        else if (s == "--anim") a.animSpeed = std::stof(nextStr());
        else if (s == "--ncorr") a.nCorr = (uint32_t)std::stoul(nextStr());
        else if (s == "--taps") a.spatialTaps = (uint32_t)std::stoul(nextStr());
        else if (s == "--maxm") a.maxM = (uint32_t)std::stoul(nextStr());
        else if (s == "--sppm-radius") a.sppmRadius = std::stof(nextStr());
        else if (s == "--exposure") a.exposure = std::stof(nextStr());
        else if (s == "--no-ift") a.useIft = false;
        else if (s == "--no-inv") a.useInv = false;
        else if (s == "--no-temp") a.useTemp = false;
        else if (s == "--no-spat") a.useSpat = false;
        else if (s == "--caustics-only") a.causticsOnly = true;
        else if (s == "--validate") a.validate = true;
        else if (s == "--selftest") a.selftest = true;
        else if (s == "--no-npy") a.saveNpy = false;
        else if (s == "--save-mv") a.saveMv = true;
    }
    return a;
}

static VkTransformMatrixKHR ToVkXform(const float m[12]) {
    VkTransformMatrixKHR out{};
    std::memcpy(&out.matrix[0][0], m, sizeof(float) * 12);
    return out;
}

static void EnsureParentDir(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return;
    std::string dir = path.substr(0, pos);
    std::string cur;
    for (char c : dir) {
        if (c == '/' || c == '\\') {
            if (!cur.empty()) CreateDirectoryA(cur.c_str(), nullptr);
        }
        cur.push_back(c);
    }
    if (!cur.empty()) CreateDirectoryA(cur.c_str(), nullptr);
}

int main(int argc, char** argv) {
    CliArgs args = ParseArgs(argc, argv);
    if (args.selftest) {
        args.width = 256;
        args.height = 256;
        args.frames = 3;
        args.photons = 16384;
        args.scene = "glass_sphere";
        args.method = "stims";
        args.outPrefix = "build/selftest";
    }

    VkCtx vk;
    if (!vk.Init(args.validate)) return 2;
    std::printf("[STiMS] GPU: %s (tsPeriod=%.2f ns, validation=%s)\n",
                vk.devProps.deviceName, vk.tsPeriodNs, vk.validationEnabled ? "ON" : "OFF");

    // Build scene
    Scene scene;
    SceneParams sp;
    sp.name = args.scene;
    sp.tess = args.tess;
    sp.roughness = args.roughness;
    sp.animSpeed = args.animSpeed;
    scene.Build(sp);

    // Pack unified vertex, prevVertex, index, and mesh descriptor arrays
    std::vector<GpuVertex> allVerts, allPrevVerts;
    std::vector<uint32_t> allIndices;
    std::vector<GpuMeshDesc> meshDescs;
    std::vector<uint32_t> meshVtxOffsets, meshIdxOffsets;

    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        const auto& m = scene.meshes[i];
        GpuMeshDesc d{};
        d.vtxOffset = (uint32_t)allVerts.size();
        d.idxOffset = (uint32_t)allIndices.size();
        d.triCount = (uint32_t)(m.indices.size() / 3);
        d.matId = m.matId;
        d.isCaster = m.isCaster ? 1u : 0u;
        d.chainDepth = m.chainDepth;
        d.isDeforming = m.isDeforming ? 1u : 0u;
        meshDescs.push_back(d);
        meshVtxOffsets.push_back(d.vtxOffset);
        meshIdxOffsets.push_back(d.idxOffset);

        allVerts.insert(allVerts.end(), m.verts.begin(), m.verts.end());
        allPrevVerts.insert(allPrevVerts.end(), m.prevVerts.begin(), m.prevVerts.end());
        allIndices.insert(allIndices.end(), m.indices.begin(), m.indices.end());
    }

    const uint32_t W = args.width, H = args.height;
    const uint32_t nPix = W * H;
    const uint32_t sppmGridSize = 1u << 20; // 1M buckets (4 MB) — also fits up to 1024x1024 per-pixel spark list!
    const uint32_t headCount = std::max(sppmGridSize, nPix);

    // Create GPU buffers
    VkBuf bVerts = vk.CreateBuffer(allVerts.size() * sizeof(GpuVertex),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bPrevVerts = vk.CreateBuffer(allPrevVerts.size() * sizeof(GpuVertex),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bIndices = vk.CreateBuffer(allIndices.size() * sizeof(uint32_t),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bMeshes = vk.CreateBuffer(meshDescs.size() * sizeof(GpuMeshDesc),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bInsts = vk.CreateBuffer(scene.instances.size() * sizeof(GpuInstanceDesc),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    VkBuf bMats = vk.CreateBuffer(scene.materials.size() * sizeof(GpuMaterial),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto initCasters = scene.PackCasters();
    if (initCasters.empty()) initCasters.push_back(GpuCasterBounds{});
    VkBuf bCasters = vk.CreateBuffer(initCasters.size() * sizeof(GpuCasterBounds),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    VkBuf bFrame = vk.CreateBuffer(sizeof(GpuFrameParams),
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    vk.UploadBuffer(bVerts, allVerts.data(), bVerts.size);
    vk.UploadBuffer(bPrevVerts, allPrevVerts.data(), bPrevVerts.size);
    vk.UploadBuffer(bIndices, allIndices.data(), bIndices.size);
    vk.UploadBuffer(bMeshes, meshDescs.data(), bMeshes.size);
    vk.UploadBuffer(bMats, scene.materials.data(), bMats.size);

    // Build per-mesh BLASes
    std::vector<VkBuf> perMeshVb(scene.meshes.size()), perMeshIb(scene.meshes.size());
    std::vector<VkBlas> blases(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        const auto& m = scene.meshes[i];
        perMeshVb[i] = vk.CreateBuffer(m.verts.size() * sizeof(GpuVertex),
                                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        perMeshIb[i] = vk.CreateBuffer(m.indices.size() * sizeof(uint32_t),
                                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk.UploadBuffer(perMeshVb[i], m.verts.data(), perMeshVb[i].size);
        vk.UploadBuffer(perMeshIb[i], m.indices.data(), perMeshIb[i].size);
        blases[i] = vk.BuildBlas(perMeshVb[i], (uint32_t)m.verts.size(), sizeof(GpuVertex),
                                 perMeshIb[i], (uint32_t)(m.indices.size() / 3), m.isDeforming);
    }

    VkTlas tlas = vk.CreateTlas((uint32_t)scene.instances.size());

    auto rebuildTlasAndUpload = [&]() {
        auto packedInsts = scene.PackInstances();
        std::memcpy(bInsts.mapped, packedInsts.data(), packedInsts.size() * sizeof(GpuInstanceDesc));
        auto packedCasters = scene.PackCasters();
        if (!packedCasters.empty()) {
            std::memcpy(bCasters.mapped, packedCasters.data(), packedCasters.size() * sizeof(GpuCasterBounds));
        }

        // If any mesh is deforming (animated water), upload updated verts & refit its BLAS!
        bool anyDeform = false;
        for (size_t i = 0; i < scene.meshes.size(); ++i) {
            if (!scene.meshes[i].isDeforming) continue;
            anyDeform = true;
            std::copy(scene.meshes[i].verts.begin(), scene.meshes[i].verts.end(), allVerts.begin() + meshVtxOffsets[i]);
            std::copy(scene.meshes[i].prevVerts.begin(), scene.meshes[i].prevVerts.end(), allPrevVerts.begin() + meshVtxOffsets[i]);
            vk.UploadBuffer(perMeshVb[i], scene.meshes[i].verts.data(), perMeshVb[i].size);
            vk.UpdateBlas(blases[i], perMeshVb[i], (uint32_t)scene.meshes[i].verts.size(), sizeof(GpuVertex),
                          perMeshIb[i], (uint32_t)(scene.meshes[i].indices.size() / 3));
        }
        if (anyDeform) {
            vk.UploadBuffer(bVerts, allVerts.data(), bVerts.size);
            vk.UploadBuffer(bPrevVerts, allPrevVerts.data(), bPrevVerts.size);
        }

        std::vector<VkAccelerationStructureInstanceKHR> tInsts(scene.instances.size());
        for (size_t i = 0; i < scene.instances.size(); ++i) {
            VkAccelerationStructureInstanceKHR ti{};
            ti.transform = ToVkXform(packedInsts[i].model);
            ti.instanceCustomIndex = (uint32_t)i;
            ti.mask = scene.instances[i].isCaster ? 0x02 : 0x01;
            ti.instanceShaderBindingTableRecordOffset = 0;
            ti.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            ti.accelerationStructureReference = blases[scene.instances[i].meshId].addr;
            tInsts[i] = ti;
        }
        vk.BuildTlas(tlas, tInsts);
    };

    // Per-pixel / reservoir / splat / diagnostic buffers
    const uint32_t kGBufStride = 80;       // matches GBufPixel in common.hlsli (5 * 16 B)
    const uint32_t kResStride  = 96;       // matches SmsReservoir in common.hlsli (6 * 16 B)
    const uint32_t kSppmPhStride = 48;     // matches SppmPhoton (3 * 16 B)
    const uint32_t maxSppmPhotons = std::max(args.photons, 65536u);

    VkBuf bGbuf     = vk.CreateBuffer((VkDeviceSize)nPix * kGBufStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bHdrOut   = vk.CreateBuffer((VkDeviceSize)nPix * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bAccum    = vk.CreateBuffer((VkDeviceSize)nPix * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bLtSplat  = vk.CreateBuffer((VkDeviceSize)nPix * 12, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bResSeed  = vk.CreateBuffer((VkDeviceSize)nPix * kResStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bResPrev  = vk.CreateBuffer((VkDeviceSize)nPix * kResStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bResTemp  = vk.CreateBuffer((VkDeviceSize)nPix * kResStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bResCurr  = vk.CreateBuffer((VkDeviceSize)nPix * kResStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bDiag     = vk.CreateBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bSppmPh   = vk.CreateBuffer((VkDeviceSize)maxSppmPhotons * kSppmPhStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bSppmHead = vk.CreateBuffer((VkDeviceSize)headCount * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkBuf bMvOut    = vk.CreateBuffer((VkDeviceSize)nPix * 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // Zero initial state buffers
    vk.BeginCmd();
    vk.vkCmdFillBuffer(vk.cmd, bAccum.buf, 0, bAccum.size, 0);
    vk.vkCmdFillBuffer(vk.cmd, bResPrev.buf, 0, bResPrev.size, 0);
    vk.vkCmdFillBuffer(vk.cmd, bResCurr.buf, 0, bResCurr.size, 0);
    vk.vkCmdFillBuffer(vk.cmd, bHdrOut.buf, 0, bHdrOut.size, 0);
    vk.vkCmdFillBuffer(vk.cmd, bMvOut.buf, 0, bMvOut.size, 0);
    vk.EndAndWait();

    // Build initial TLAS before writing descriptor set
    if (args.freezeFrame >= 0) {
        scene.UpdateFrame((uint32_t)args.freezeFrame);
        scene.UpdateFrame((uint32_t)args.freezeFrame); // prev == cur when frozen
    }
    rebuildTlasAndUpload();

    // Create unified descriptor set layout (bindings 0..20)
    std::vector<VkDescriptorSetLayoutBinding> bindings(21);
    for (uint32_t i = 0; i < 21; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (i == 0) bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        else if (i == 8) bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, (uint32_t)bindings.size(), bindings.data()};
    vk.vkCreateDescriptorSetLayout(vk.dev, &dslci, nullptr, &dsl);

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 19},
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 3, poolSizes};
    vk.vkCreateDescriptorPool(vk.dev, &dpci, nullptr, &dp);

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
    vk.vkAllocateDescriptorSets(vk.dev, &dsai, &ds);

    VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &tlas.as};
    VkBuf* bufs[21] = {
        nullptr, &bVerts, &bPrevVerts, &bIndices, &bMeshes, &bInsts, &bMats, &bCasters,
        &bFrame, &bGbuf, &bHdrOut, &bAccum, &bLtSplat, &bResSeed, &bResPrev, &bResTemp,
        &bResCurr, &bDiag, &bSppmPh, &bSppmHead, &bMvOut
    };
    std::vector<VkDescriptorBufferInfo> bInfos(21);
    std::vector<VkWriteDescriptorSet> writes(21);
    for (uint32_t i = 0; i < 21; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = bindings[i].descriptorType;
        if (i == 0) {
            writes[i].pNext = &asWrite;
        } else {
            bInfos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            writes[i].pBufferInfo = &bInfos[i];
        }
    }
    vk.vkUpdateDescriptorSets(vk.dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);

    // Load only the compute pipelines required for this method
    auto loadPipe = [&](const std::string& name, const char* entry) {
        return vk.CreateComputePipe(args.spvDir + "/" + name, entry, dsl, 0);
    };
    VkComputePipe pGbuf      = loadPipe("gbuf.spv", "cs_main");
    VkComputePipe pPt        = (args.method == "pt") ? loadPipe("ref_pt.spv", "cs_pt") : VkComputePipe{};
    VkComputePipe pRptGen    = (args.method == "restir_pt") ? loadPipe("restir_pt_gen.spv", "cs_restir_pt_gen") : VkComputePipe{};
    VkComputePipe pRptReuse  = (args.method == "restir_pt") ? loadPipe("restir_pt_reuse.spv", "cs_restir_pt_reuse") : VkComputePipe{};
    VkComputePipe pFwdLt     = (args.method == "ref_lt" || args.method == "lt" || args.method == "stims" || args.method == "restir_bdpt") ? loadPipe("fwd_lt.spv", "cs_seed_lt") : VkComputePipe{};
    VkComputePipe pResLt     = (args.method == "ref_lt" || args.method == "lt") ? loadPipe("resolve_lt.spv", "cs_resolve_lt") : VkComputePipe{};
    VkComputePipe pSppmClr   = (args.method == "sppm") ? loadPipe("sppm_clear.spv", "cs_sppm_clear") : VkComputePipe{};
    VkComputePipe pSppmSpl   = (args.method == "sppm") ? loadPipe("sppm_splat.spv", "cs_sppm_splat") : VkComputePipe{};
    VkComputePipe pSppmGat   = (args.method == "sppm") ? loadPipe("sppm_gather.spv", "cs_sppm_gather") : VkComputePipe{};
    VkComputePipe pSms       = (args.method == "sms") ? loadPipe("sms.spv", "cs_sms") : VkComputePipe{};
    VkComputePipe pSspSms    = (args.method == "ssp_sms") ? loadPipe("ssp_sms.spv", "cs_ssp_sms") : VkComputePipe{};
    VkComputePipe pSspReuse  = (args.method == "ssp_sms") ? loadPipe("ssp_reuse.spv", "cs_ssp_reuse") : VkComputePipe{};
    VkComputePipe pBdptTemp  = (args.method == "restir_bdpt") ? loadPipe("bdpt_temp.spv", "cs_bdpt_temp") : VkComputePipe{};
    VkComputePipe pBdptSpat  = (args.method == "restir_bdpt") ? loadPipe("bdpt_spat.spv", "cs_bdpt_spat") : VkComputePipe{};
    VkComputePipe pStimsTemp = (args.method == "stims") ? loadPipe("stims_temp.spv", "cs_stims_temp") : VkComputePipe{};
    VkComputePipe pStimsSpat = (args.method == "stims") ? loadPipe("stims_spat.spv", "cs_stims_spat") : VkComputePipe{};
    VkComputePipe pStimsShd  = (args.method == "stims" || args.method == "restir_bdpt") ? loadPipe("stims_shade.spv", "cs_stims_shade") : VkComputePipe{};
    VkComputePipe pMvBench   = (args.method == "mv_bench") ? loadPipe("mv_bench.spv", "cs_mv_bench") : VkComputePipe{};

    auto bindAndDispatch = [&](const VkComputePipe& p, uint32_t gx, uint32_t gy, uint32_t gz) {
        vk.vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vk.vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        vk.vkCmdDispatch(vk.cmd, gx, gy, gz);
    };

    const uint32_t gx8 = (W + 7u) / 8u;
    const uint32_t gy8 = (H + 7u) / 8u;
    const uint32_t gPh = (args.photons + 255u) / 256u;

    std::vector<double> frameMs, gbufMs, seedMs, tempMs, spatMs, shadeMs;
    uint32_t lastDiag[16] = {};

    for (uint32_t f = 0; f < args.frames; ++f) {
        if (args.freezeFrame < 0 && f > 0) {
            scene.UpdateFrame(f);
            rebuildTlasAndUpload();
        } else if (args.freezeFrame >= 0 && f == 0) {
            // already built at freezeFrame
        }

        GpuFrameParams fp{};
        std::memcpy(fp.camPos, scene.cam.pos, 12); fp.fovY = scene.cam.fovY;
        std::memcpy(fp.camFwd, scene.cam.fwd, 12); fp.aspect = float(W) / float(H);
        std::memcpy(fp.camRight, scene.cam.right, 12);
        std::memcpy(fp.camUp, scene.cam.up, 12);

        std::memcpy(fp.prevCamPos, scene.prevCam.pos, 12); fp.prevFovY = scene.prevCam.fovY;
        std::memcpy(fp.prevCamFwd, scene.prevCam.fwd, 12); fp.prevAspect = float(W) / float(H);
        std::memcpy(fp.prevCamRight, scene.prevCam.right, 12);
        std::memcpy(fp.prevCamUp, scene.prevCam.up, 12);

        fp.light = scene.light;
        fp.width = W;
        fp.height = H;
        fp.frameIdx = f;
        fp.seed = args.seed;
        fp.numCasters = (uint32_t)scene.PackCasters().size();
        fp.numPhotons = args.photons;
        fp.spp = args.spp;
        fp.flags = (args.useIft ? kFlagUseIftPred : 0u)
                 | (args.useInv ? kFlagUseInvCheck : 0u)
                 | (args.useTemp ? kFlagUseTemporal : 0u)
                 | (args.useSpat ? kFlagUseSpatial : 0u)
                 | kFlagUseTwist
                 | (args.causticsOnly ? kFlagDirectOnly : 0u);
        if (args.method == "ref_lt") fp.flags |= kFlagAccum | kFlagLtSplat;
        else if (args.method == "lt") fp.flags |= kFlagLtSplat;
        else if (args.method == "stims" || args.method == "restir_bdpt") fp.flags |= kFlagSparkSeed;

        fp.nCorrectors = args.nCorr;
        fp.spatialTaps = args.spatialTaps;
        fp.maxM = args.maxM;
        fp.sppmRadius = args.sppmRadius;
        fp.sppmGridMask = sppmGridSize - 1u;
        fp.sspTileDim = 8u;
        fp.envIntensity = 0.02f;
        std::memcpy(bFrame.mapped, &fp, sizeof(fp));

        vk.BeginCmd();
        vk.ResetTimestamps(16);
        // Reset per-frame diagnostic counters & per-pixel buffers
        vk.vkCmdFillBuffer(vk.cmd, bDiag.buf, 0, bDiag.size, 0);
        if (args.method == "ref_lt" || args.method == "lt") {
            vk.vkCmdFillBuffer(vk.cmd, bLtSplat.buf, 0, bLtSplat.size, 0);
        } else if (args.method == "stims" || args.method == "restir_bdpt") {
            vk.vkCmdFillBuffer(vk.cmd, bSppmHead.buf, 0, (VkDeviceSize)nPix * 4, 0xFFFFFFFFu);
        }
        vk.BarrierTransferToCompute();

        vk.WriteTimestamp(0);
        if (args.method != "mv_bench") {
            bindAndDispatch(pGbuf, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
        }
        vk.WriteTimestamp(1);

        if (args.method == "pt") {
            bindAndDispatch(pPt, gx8, gy8, 1);
            vk.WriteTimestamp(2); vk.WriteTimestamp(3); vk.WriteTimestamp(4); vk.WriteTimestamp(5);
        } else if (args.method == "restir_pt") {
            bindAndDispatch(pRptGen, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(2);
            bindAndDispatch(pRptReuse, gx8, gy8, 1);
            vk.WriteTimestamp(3); vk.WriteTimestamp(4); vk.WriteTimestamp(5);
        } else if (args.method == "ref_lt" || args.method == "lt") {
            bindAndDispatch(pFwdLt, gPh, 1, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(2); vk.WriteTimestamp(3); vk.WriteTimestamp(4);
            bindAndDispatch(pResLt, gx8, gy8, 1);
            vk.WriteTimestamp(5);
        } else if (args.method == "sppm") {
            bindAndDispatch(pSppmClr, (sppmGridSize + 255u) / 256u, 1, 1);
            vk.BarrierComputeToCompute();
            bindAndDispatch(pSppmSpl, gPh, 1, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(2); vk.WriteTimestamp(3); vk.WriteTimestamp(4);
            bindAndDispatch(pSppmGat, gx8, gy8, 1);
            vk.WriteTimestamp(5);
        } else if (args.method == "sms") {
            bindAndDispatch(pSms, gx8, gy8, 1);
            vk.WriteTimestamp(2); vk.WriteTimestamp(3); vk.WriteTimestamp(4); vk.WriteTimestamp(5);
        } else if (args.method == "ssp_sms") {
            bindAndDispatch(pSspSms, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(2);
            bindAndDispatch(pSspReuse, gx8, gy8, 1);
            vk.WriteTimestamp(3); vk.WriteTimestamp(4); vk.WriteTimestamp(5);
        } else if (args.method == "restir_bdpt") {
            bindAndDispatch(pFwdLt, gPh, 1, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(2);
            bindAndDispatch(pBdptTemp, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(3);
            bindAndDispatch(pBdptSpat, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(4);
            bindAndDispatch(pStimsShd, gx8, gy8, 1);
            vk.WriteTimestamp(5);
        } else if (args.method == "stims") {
            bindAndDispatch(pFwdLt, gPh, 1, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(2);
            bindAndDispatch(pStimsTemp, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(3);
            bindAndDispatch(pStimsSpat, gx8, gy8, 1);
            vk.BarrierComputeToCompute();
            vk.WriteTimestamp(4);
            bindAndDispatch(pStimsShd, gx8, gy8, 1);
            vk.WriteTimestamp(5);
        } else if (args.method == "mv_bench") {
            bindAndDispatch(pMvBench, gx8, gy8, 1);
            vk.WriteTimestamp(2); vk.WriteTimestamp(3); vk.WriteTimestamp(4); vk.WriteTimestamp(5);
        }

        // Copy resCurr -> resPrev outside timed compute span for next frame's temporal pass
        if (args.method == "stims" || args.method == "restir_bdpt" || args.method == "ssp_sms" || args.method == "restir_pt") {
            vk.BarrierComputeToTransfer();
            VkBufferCopy cp{0, 0, bResCurr.size};
            vk.vkCmdCopyBuffer(vk.cmd, bResCurr.buf, bResPrev.buf, 1, &cp);
        }
        vk.EndAndWait();

        auto ts = vk.ReadTimestamps(6);
        gbufMs.push_back(vk.DeltaMs(ts[0], ts[1]));
        seedMs.push_back(vk.DeltaMs(ts[1], ts[2]));
        tempMs.push_back(vk.DeltaMs(ts[2], ts[3]));
        spatMs.push_back(vk.DeltaMs(ts[3], ts[4]));
        shadeMs.push_back(vk.DeltaMs(ts[4], ts[5]));
        frameMs.push_back(vk.DeltaMs(ts[0], ts[5]));

        if (f + 1 == args.frames) {
            vk.ReadbackBuffer(bDiag, lastDiag, sizeof(lastDiag));
        }
    }

    // Readback HDR image and write outputs
    std::vector<float> hdr((size_t)nPix * 4);
    vk.ReadbackBuffer(bHdrOut, hdr.data(), bHdrOut.size);
    HdrStats st = AnalyzeHdr(hdr.data(), W, H);

    EnsureParentDir(args.outPrefix);
    if (args.saveNpy) WriteNpyFloat32(args.outPrefix + ".npy", hdr.data(), W, H, 4);
    SaveHdrAsPng(args.outPrefix + ".png", hdr.data(), W, H, args.exposure);

    if (args.saveMv || args.method == "mv_bench") {
        std::vector<float> mvData((size_t)nPix * 16);
        vk.ReadbackBuffer(bMvOut, mvData.data(), bMvOut.size);
        WriteNpyFloat32(args.outPrefix + "_mv.npy", mvData.data(), W, H, 16);
    }

    auto med = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    double lastMs = frameMs.empty() ? 0.0 : frameMs.back();

    // Write structured JSON report
    {
        std::ofstream jf(args.outPrefix + ".json");
        jf << std::fixed << std::setprecision(4);
        jf << "{\n";
        jf << "  \"gpu\": \"" << vk.devProps.deviceName << "\",\n";
        jf << "  \"scene\": \"" << args.scene << "\",\n";
        jf << "  \"method\": \"" << args.method << "\",\n";
        jf << "  \"width\": " << W << ", \"height\": " << H << ", \"frames\": " << args.frames << ",\n";
        jf << "  \"photons\": " << args.photons << ", \"spp\": " << args.spp << ", \"seed\": " << args.seed << ",\n";
        jf << "  \"tess\": " << args.tess << ", \"roughness\": " << args.roughness << ", \"anim_speed\": " << args.animSpeed << ",\n";
        jf << "  \"ncorr\": " << args.nCorr << ", \"taps\": " << args.spatialTaps << ", \"max_m\": " << args.maxM << ",\n";
        jf << "  \"use_ift\": " << (args.useIft ? "true" : "false") << ", \"use_inv\": " << (args.useInv ? "true" : "false")
           << ", \"use_temp\": " << (args.useTemp ? "true" : "false") << ", \"use_spat\": " << (args.useSpat ? "true" : "false") << ",\n";
        jf << "  \"caustics_only\": " << (args.causticsOnly ? "true" : "false") << ",\n";
        jf << "  \"gpu_ms_median\": " << med(frameMs) << ", \"gpu_ms_last\": " << lastMs << ",\n";
        jf << "  \"stage_ms_last\": {\"gbuf\": " << gbufMs.back() << ", \"seed\": " << seedMs.back()
           << ", \"temp\": " << tempMs.back() << ", \"spat\": " << spatMs.back() << ", \"shade\": " << shadeMs.back() << "},\n";
        jf << "  \"hdr_stats\": {\"mean_lum\": " << st.meanLum << ", \"max_lum\": " << st.maxLum
           << ", \"nan_count\": " << st.nanCount << ", \"inf_count\": " << st.infCount << "},\n";
        jf << "  \"diag\": {\"photons_shot\": " << lastDiag[0] << ", \"photons_hit\": " << lastDiag[1]
           << ", \"temp_att\": " << lastDiag[2] << ", \"temp_conv\": " << lastDiag[3] << ", \"temp_inv_ok\": " << lastDiag[4]
           << ", \"spat_att\": " << lastDiag[5] << ", \"spat_conv\": " << lastDiag[6] << ", \"spat_inv_ok\": " << lastDiag[7]
           << ", \"cusp_damped\": " << lastDiag[8] << ", \"nan_guarded\": " << lastDiag[9] << "},\n";
        jf << "  \"vk_val_errors\": " << vk.valErrors << "\n";
        jf << "}\n";
    }

    std::printf("[STiMS] %s/%s %ux%u f=%u | med=%.3f ms (g=%.2f s=%.2f t=%.2f sp=%.2f sh=%.2f) | lum=%.4f max=%.2f | nan=%llu inf=%llu valErr=%u\n",
                args.scene.c_str(), args.method.c_str(), W, H, args.frames,
                med(frameMs), gbufMs.back(), seedMs.back(), tempMs.back(), spatMs.back(), shadeMs.back(),
                st.meanLum, st.maxLum, (unsigned long long)st.nanCount, (unsigned long long)st.infCount, vk.valErrors);

    bool ok = (st.nanCount == 0 && st.infCount == 0 && vk.valErrors == 0);

    // Clean teardown
    vk.DestroyComputePipe(pGbuf); vk.DestroyComputePipe(pPt); vk.DestroyComputePipe(pRptGen); vk.DestroyComputePipe(pRptReuse);
    vk.DestroyComputePipe(pFwdLt); vk.DestroyComputePipe(pResLt); vk.DestroyComputePipe(pSppmClr); vk.DestroyComputePipe(pSppmSpl);
    vk.DestroyComputePipe(pSppmGat); vk.DestroyComputePipe(pSms); vk.DestroyComputePipe(pSspSms); vk.DestroyComputePipe(pSspReuse);
    vk.DestroyComputePipe(pBdptTemp); vk.DestroyComputePipe(pBdptSpat); vk.DestroyComputePipe(pStimsTemp); vk.DestroyComputePipe(pStimsSpat);
    vk.DestroyComputePipe(pStimsShd); vk.DestroyComputePipe(pMvBench);
    vk.vkDestroyDescriptorPool(vk.dev, dp, nullptr);
    vk.vkDestroyDescriptorSetLayout(vk.dev, dsl, nullptr);
    vk.DestroyTlas(tlas);
    for (size_t i = 0; i < blases.size(); ++i) {
        vk.DestroyBlas(blases[i]);
        vk.DestroyBuffer(perMeshVb[i]);
        vk.DestroyBuffer(perMeshIb[i]);
    }
    vk.DestroyBuffer(bVerts); vk.DestroyBuffer(bPrevVerts); vk.DestroyBuffer(bIndices); vk.DestroyBuffer(bMeshes);
    vk.DestroyBuffer(bInsts); vk.DestroyBuffer(bMats); vk.DestroyBuffer(bCasters); vk.DestroyBuffer(bFrame);
    vk.DestroyBuffer(bGbuf); vk.DestroyBuffer(bHdrOut); vk.DestroyBuffer(bAccum); vk.DestroyBuffer(bLtSplat);
    vk.DestroyBuffer(bResSeed); vk.DestroyBuffer(bResPrev); vk.DestroyBuffer(bResTemp); vk.DestroyBuffer(bResCurr);
    vk.DestroyBuffer(bDiag); vk.DestroyBuffer(bSppmPh); vk.DestroyBuffer(bSppmHead); vk.DestroyBuffer(bMvOut);
    vk.Shutdown();

    if (!ok) {
        std::fprintf(stderr, "[STiMS] FAILED integrity check (nan=%llu inf=%llu valErr=%u)\n",
                     (unsigned long long)st.nanCount, (unsigned long long)st.infCount, vk.valErrors);
        return 1;
    }
    return 0;
}
