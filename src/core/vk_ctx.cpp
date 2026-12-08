#include "core/vk_ctx.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#define VK_CHECK(expr)                                                                                  \
    do {                                                                                                \
        VkResult r_ = (expr);                                                                           \
        if (r_ != VK_SUCCESS) {                                                                         \
            std::fprintf(stderr, "[VK FATAL] %s returned %d at %s:%d\n", #expr, (int)r_, __FILE__, __LINE__); \
            std::exit(2);                                                                               \
        }                                                                                               \
    } while (0)

#define LOAD_INST(fn) fn = (PFN_##fn)vkGetInstanceProcAddr(instance, #fn)
#define LOAD_DEV(fn)  fn = (PFN_##fn)vkGetDeviceProcAddr(dev, #fn)

static VKAPI_ATTR VkBool32 VKAPI_CALL DebugCb(
    VkDebugUtilsMessageSeverityFlagBitsEXT sev,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* userData)
{
    auto* ctx = reinterpret_cast<VkCtx*>(userData);
    if (sev >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (ctx) ctx->valErrors++;
        std::fprintf(stderr, "[VK VALIDATION ERROR] %s\n", data->pMessage);
    } else if (sev >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::fprintf(stderr, "[VK VALIDATION WARN] %s\n", data->pMessage);
    }
    return VK_FALSE;
}

bool VkCtx::Init(bool requestValidation) {
    dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) {
        std::fprintf(stderr, "[VK] Failed to load vulkan-1.dll\n");
        return false;
    }
    vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
    vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(nullptr, "vkCreateInstance");
    vkEnumerateInstanceLayerProperties =
        (PFN_vkEnumerateInstanceLayerProperties)vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceLayerProperties");

    std::vector<const char*> layers;
    std::vector<const char*> instExts;
    if (requestValidation && vkEnumerateInstanceLayerProperties) {
        uint32_t nLayers = 0;
        vkEnumerateInstanceLayerProperties(&nLayers, nullptr);
        std::vector<VkLayerProperties> lp(nLayers);
        vkEnumerateInstanceLayerProperties(&nLayers, lp.data());
        for (const auto& l : lp) {
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                instExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                validationEnabled = true;
                break;
            }
        }
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "STiMS Research Testbed";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = (uint32_t)layers.size();
    ici.ppEnabledLayerNames = layers.data();
    ici.enabledExtensionCount = (uint32_t)instExts.size();
    ici.ppEnabledExtensionNames = instExts.data();
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkDestroyDevice);
    LOAD_INST(vkGetDeviceProcAddr);
    LOAD_INST(vkGetDeviceQueue);

    if (validationEnabled) {
        LOAD_INST(vkCreateDebugUtilsMessengerEXT);
        LOAD_INST(vkDestroyDebugUtilsMessengerEXT);
        if (vkCreateDebugUtilsMessengerEXT) {
            VkDebugUtilsMessengerCreateInfoEXT dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            dci.pfnUserCallback = DebugCb;
            dci.pUserData = this;
            VK_CHECK(vkCreateDebugUtilsMessengerEXT(instance, &dci, nullptr, &dbg));
        }
    }

    uint32_t nDev = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &nDev, nullptr));
    if (nDev == 0) {
        std::fprintf(stderr, "[VK] No Vulkan physical devices found\n");
        return false;
    }
    std::vector<VkPhysicalDevice> devs(nDev);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &nDev, devs.data()));
    phys = devs[0];
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = d;
            break;
        }
    }
    vkGetPhysicalDeviceProperties(phys, &devProps);
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    tsPeriodNs = devProps.limits.timestampPeriod;

    uint32_t nQ = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nQ, nullptr);
    std::vector<VkQueueFamilyProperties> qps(nQ);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nQ, qps.data());
    qFamily = 0;
    for (uint32_t i = 0; i < nQ; ++i) {
        if ((qps[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) ==
            (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT) && qps[i].timestampValidBits > 0) {
            qFamily = i;
            break;
        }
    }

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPrio;

    const char* devExts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_SPIRV_1_4_EXTENSION_NAME,
        VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME,
    };

    VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{};
    rqFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rqFeat.rayQuery = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{};
    asFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    asFeat.accelerationStructure = VK_TRUE;
    asFeat.pNext = &rqFeat;

    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.bufferDeviceAddress = VK_TRUE;
    v12.scalarBlockLayout = VK_TRUE;
    v12.shaderFloat16 = VK_TRUE;
    v12.shaderInt8 = VK_TRUE;
    v12.pNext = &asFeat;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.shaderFloat64 = VK_TRUE;
    f2.pNext = &v12;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)(sizeof(devExts) / sizeof(devExts[0]));
    dci.ppEnabledExtensionNames = devExts;
    dci.pNext = &f2;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, qFamily, 0, &queue);

    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkResetCommandBuffer);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkQueueWaitIdle);
    LOAD_DEV(vkDeviceWaitIdle);
    LOAD_DEV(vkCreateFence);
    LOAD_DEV(vkDestroyFence);
    LOAD_DEV(vkResetFences);
    LOAD_DEV(vkWaitForFences);

    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkGetBufferDeviceAddress);

    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);

    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);

    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdPushConstants);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkCmdCopyBuffer);
    LOAD_DEV(vkCmdFillBuffer);

    LOAD_DEV(vkCreateQueryPool);
    LOAD_DEV(vkDestroyQueryPool);
    LOAD_DEV(vkCmdResetQueryPool);
    LOAD_DEV(vkCmdWriteTimestamp);
    LOAD_DEV(vkGetQueryPoolResults);

    LOAD_DEV(vkGetAccelerationStructureBuildSizesKHR);
    LOAD_DEV(vkCreateAccelerationStructureKHR);
    LOAD_DEV(vkDestroyAccelerationStructureKHR);
    LOAD_DEV(vkGetAccelerationStructureDeviceAddressKHR);
    LOAD_DEV(vkCmdBuildAccelerationStructuresKHR);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qFamily;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = tsCap;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &tsPool));
    return true;
}

void VkCtx::Shutdown() {
    if (dev) {
        vkDeviceWaitIdle(dev);
        if (tsPool) vkDestroyQueryPool(dev, tsPool, nullptr);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cmdPool) vkDestroyCommandPool(dev, cmdPool, nullptr);
        vkDestroyDevice(dev, nullptr);
        dev = VK_NULL_HANDLE;
    }
    if (dbg && vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(instance, dbg, nullptr);
        dbg = VK_NULL_HANDLE;
    }
    if (instance && vkDestroyInstance) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
    if (dll) {
        FreeLibrary(dll);
        dll = nullptr;
    }
}

uint32_t VkCtx::FindMemType(uint32_t typeBits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) const {
    if (pref != 0) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref)))
                return i;
        }
    }
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & req) == req))
            return i;
    }
    std::fprintf(stderr, "[VK FATAL] No matching memory type (req=0x%x)\n", (unsigned)req);
    std::exit(2);
}

VkBuf VkCtx::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags req,
                          VkMemoryPropertyFlags pref, bool mapIt) {
    VkBuf out{};
    out.size = size;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &out.buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);

    VkMemoryAllocateFlagsInfo afi{};
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = FindMemType(mr.memoryTypeBits, req, pref);
    mai.pNext = &afi;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out.mem));
    VK_CHECK(vkBindBufferMemory(dev, out.buf, out.mem, 0));

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = out.buf;
    out.addr = vkGetBufferDeviceAddress(dev, &bdai);

    if (mapIt) {
        VK_CHECK(vkMapMemory(dev, out.mem, 0, size, 0, &out.mapped));
    }
    return out;
}

void VkCtx::DestroyBuffer(VkBuf& b) {
    if (b.mapped) {
        vkUnmapMemory(dev, b.mem);
        b.mapped = nullptr;
    }
    if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    b.size = 0;
    b.addr = 0;
}

void VkCtx::UploadBuffer(const VkBuf& dst, const void* data, VkDeviceSize size) {
    if (dst.mapped) {
        std::memcpy(dst.mapped, data, (size_t)size);
        return;
    }
    VkBuf stg = CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true);
    std::memcpy(stg.mapped, data, (size_t)size);
    BeginCmd();
    VkBufferCopy reg{0, 0, size};
    vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &reg);
    EndAndWait();
    DestroyBuffer(stg);
}

void VkCtx::ReadbackBuffer(const VkBuf& src, void* outData, VkDeviceSize size) {
    if (src.mapped) {
        std::memcpy(outData, src.mapped, (size_t)size);
        return;
    }
    VkBuf stg = CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    BeginCmd();
    VkBufferCopy reg{0, 0, size};
    vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &reg);
    EndAndWait();
    std::memcpy(outData, stg.mapped, (size_t)size);
    DestroyBuffer(stg);
}

VkBlas VkCtx::BuildBlas(const VkBuf& vtxBuf, uint32_t vtxCount, uint32_t vtxStride,
                        const VkBuf& idxBuf, uint32_t triCount, bool allowUpdate) {
    VkAccelerationStructureGeometryTrianglesDataKHR tri{};
    tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri.vertexData.deviceAddress = vtxBuf.addr;
    tri.vertexStride = vtxStride;
    tri.maxVertex = vtxCount - 1;
    tri.indexType = VK_INDEX_TYPE_UINT32;
    tri.indexData.deviceAddress = idxBuf.addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = tri;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                (allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0);
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{};
    sz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &triCount, &sz);

    VkBlas blas{};
    blas.storage = CreateBuffer(sz.accelerationStructureSize,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = blas.storage.buf;
    asci.size = sz.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    VK_CHECK(vkCreateAccelerationStructureKHR(dev, &asci, nullptr, &blas.as));

    VkBuf scratch = CreateBuffer(sz.buildScratchSize + 256,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceAddress scratchAddr = (scratch.addr + 255ull) & ~255ull;
    bgi.dstAccelerationStructure = blas.as;
    bgi.scratchData.deviceAddress = scratchAddr;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = triCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    BeginCmd();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRange);
    EndAndWait();
    DestroyBuffer(scratch);

    VkAccelerationStructureDeviceAddressInfoKHR dai{};
    dai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    dai.accelerationStructure = blas.as;
    blas.addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
    return blas;
}

void VkCtx::UpdateBlas(VkBlas& blas, const VkBuf& vtxBuf, uint32_t vtxCount, uint32_t vtxStride,
                       const VkBuf& idxBuf, uint32_t triCount) {
    VkAccelerationStructureGeometryTrianglesDataKHR tri{};
    tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri.vertexData.deviceAddress = vtxBuf.addr;
    tri.vertexStride = vtxStride;
    tri.maxVertex = vtxCount - 1;
    tri.indexType = VK_INDEX_TYPE_UINT32;
    tri.indexData.deviceAddress = idxBuf.addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = tri;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    bgi.srcAccelerationStructure = blas.as;
    bgi.dstAccelerationStructure = blas.as;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{};
    sz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &triCount, &sz);

    VkBuf scratch = CreateBuffer(sz.updateScratchSize + 256,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bgi.scratchData.deviceAddress = (scratch.addr + 255ull) & ~255ull;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = triCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    BeginCmd();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRange);
    EndAndWait();
    DestroyBuffer(scratch);
}

void VkCtx::DestroyBlas(VkBlas& blas) {
    if (blas.as) { vkDestroyAccelerationStructureKHR(dev, blas.as, nullptr); blas.as = VK_NULL_HANDLE; }
    DestroyBuffer(blas.storage);
    blas.addr = 0;
}

VkTlas VkCtx::CreateTlas(uint32_t maxInstances) {
    VkTlas tlas{};
    tlas.maxInstances = maxInstances;
    tlas.instBuf = CreateBuffer(sizeof(VkAccelerationStructureInstanceKHR) * maxInstances,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);

    VkAccelerationStructureGeometryInstancesDataKHR inst{};
    inst.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst.data.deviceAddress = tlas.instBuf.addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = inst;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{};
    sz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &maxInstances, &sz);

    tlas.storage = CreateBuffer(sz.accelerationStructureSize,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = tlas.storage.buf;
    asci.size = sz.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    VK_CHECK(vkCreateAccelerationStructureKHR(dev, &asci, nullptr, &tlas.as));

    VkAccelerationStructureDeviceAddressInfoKHR dai{};
    dai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    dai.accelerationStructure = tlas.as;
    tlas.addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &dai);
    return tlas;
}

void VkCtx::BuildTlas(VkTlas& tlas, const std::vector<VkAccelerationStructureInstanceKHR>& instances) {
    uint32_t n = (uint32_t)instances.size();
    std::memcpy(tlas.instBuf.mapped, instances.data(), sizeof(VkAccelerationStructureInstanceKHR) * n);

    VkAccelerationStructureGeometryInstancesDataKHR inst{};
    inst.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst.data.deviceAddress = tlas.instBuf.addr;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = inst;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.dstAccelerationStructure = tlas.as;
    bgi.geometryCount = 1;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sz{};
    sz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &n, &sz);

    VkBuf scratch = CreateBuffer(sz.buildScratchSize + 256,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bgi.scratchData.deviceAddress = (scratch.addr + 255ull) & ~255ull;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = n;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    BeginCmd();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bgi, &pRange);
    EndAndWait();
    DestroyBuffer(scratch);
}

void VkCtx::DestroyTlas(VkTlas& tlas) {
    if (tlas.as) { vkDestroyAccelerationStructureKHR(dev, tlas.as, nullptr); tlas.as = VK_NULL_HANDLE; }
    DestroyBuffer(tlas.storage);
    DestroyBuffer(tlas.instBuf);
    tlas.addr = 0;
}

VkComputePipe VkCtx::CreateComputePipe(const std::string& spvPath, const char* entryName, VkDescriptorSetLayout dsl, uint32_t pushBytes) {
    std::ifstream f(spvPath, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::fprintf(stderr, "[VK FATAL] Cannot open SPIR-V: %s\n", spvPath.c_str());
        std::exit(2);
    }
    size_t sz = (size_t)f.tellg();
    std::vector<uint32_t> code(sz / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), sz);

    VkComputePipe out{};
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sz;
    smci.pCode = code.data();
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &out.mod));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = pushBytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    if (pushBytes > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &out.layout));

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = out.mod;
    cpci.stage.pName = entryName;
    cpci.layout = out.layout;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipe));
    return out;
}

void VkCtx::DestroyComputePipe(VkComputePipe& p) {
    if (p.pipe) { vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
    if (p.layout) { vkDestroyPipelineLayout(dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
    if (p.mod) { vkDestroyShaderModule(dev, p.mod, nullptr); p.mod = VK_NULL_HANDLE; }
}

void VkCtx::BeginCmd() {
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
}

void VkCtx::EndAndWait() {
    VK_CHECK(vkEndCommandBuffer(cmd));
    VK_CHECK(vkResetFences(dev, 1, &fence));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
}

void VkCtx::ResetTimestamps(uint32_t count) {
    vkCmdResetQueryPool(cmd, tsPool, 0, count);
}

void VkCtx::WriteTimestamp(uint32_t idx) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tsPool, idx);
}

std::vector<uint64_t> VkCtx::ReadTimestamps(uint32_t count) {
    std::vector<uint64_t> out(count, 0);
    VK_CHECK(vkGetQueryPoolResults(dev, tsPool, 0, count, count * sizeof(uint64_t),
                                   out.data(), sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return out;
}

void VkCtx::BarrierComputeToCompute() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkCtx::BarrierTransferToCompute() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkCtx::BarrierComputeToTransfer() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkCtx::BarrierAsToCompute() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}
