#include "application.hpp"
#include "graphics_internal.hpp"

#include <imgui.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace application {

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

struct alignas(16) SceneUniforms {
    glm::mat4 view_projection;
    glm::mat4 light_view_projection;
    glm::vec3 camera_position;
    float _pad0 = 0.0f;
    glm::vec3 directional_light_direction;
    float _pad1 = 0.0f;
    glm::vec3 directional_light_color;
    float _pad2 = 0.0f;
    glm::vec3 ambient_light;
    uint32_t point_light_count = 0;
    uint32_t spot_light_count = 0;
};

struct DynamicModelUniform {
    glm::mat4 model;
    glm::vec3 specular_color;
    float alpha;
    glm::vec3 marker_color;
    float _pad = 0.0f;
};

struct PushConstants {
    float time;
    uint32_t nontrivial_sampling;
    uint32_t is_light_marker;
    float uv_scale;
};

struct alignas(16) PointLightGPU {
    glm::vec3 position;
    float intensity;
    glm::vec3 color;
    float _pad = 0.0f;
};

struct alignas(16) SpotLightGPU {
    glm::vec3 position;
    float intensity;
    glm::vec3 direction;
    float inner_cutoff;
    glm::vec3 color;
    float outer_cutoff;
};

struct SpotLightUI {
    glm::vec3 position;
    float intensity;
    glm::vec3 direction;
    float inner_angle_deg;
    glm::vec3 color;
    float outer_angle_deg;
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
};

struct GpuTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct Material {
    std::string name;
    GpuTexture albedo;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct SceneObject {
    std::string name;
    glm::vec3 position;
    glm::vec3 rotation_deg;
    glm::vec3 scale;
    glm::vec3 specular_color = {0.8f, 0.8f, 0.8f};
    float shininess = 64.0f;
    int material_index = 0;
    bool nontrivial_sampling = false;
    float uv_scale = 1.0f;
};

constexpr uint32_t MAX_LIGHTS = 32;
constexpr uint32_t MAX_DYN_OBJECTS = 64;
constexpr uint32_t MAX_MATERIALS = 64;
constexpr VkExtent2D shadow_extent{2048, 2048};
constexpr VkImageSubresourceRange shadow_subresource{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};

// Глобальные ресурсы Vulkan
static VkCommandPool app_command_pool = VK_NULL_HANDLE;

static GpuBuffer vertex_buffer;
static GpuBuffer index_buffer;
static uint32_t cube_index_count = 0;

static GpuBuffer scene_ubo_buffer;
static GpuBuffer point_lights_ssbo;
static GpuBuffer spot_lights_ssbo;
static GpuBuffer dynamic_model_ubo;
static size_t dynamic_alignment = 64;

static VkSampler texture_sampler = VK_NULL_HANDLE;
static GpuTexture shadow_map;
static VkFormat shadow_format = VK_FORMAT_UNDEFINED;
static VkSampler shadow_sampler = VK_NULL_HANDLE;
static VkPipeline shadow_pipeline = VK_NULL_HANDLE;
static bool shadow_map_initialized = false;
static std::vector<Material> materials;

static VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
static VkDescriptorSetLayout material_set_layout = VK_NULL_HANDLE;
static VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
static VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

static VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
static VkPipeline graphics_pipeline = VK_NULL_HANDLE;

static float total_time = 0.0f;
static bool animate_cubes = true;
static float orbit_radius = 0.9f;
static float orbit_speed = 1.2f;

static bool use_orthographic = false;
static glm::vec3 cam_pos = {0.0f, 4.2f, 7.5f};
static float cam_yaw = -90.0f;
static float cam_pitch = -29.0f;
static float cam_fov = 60.0f;

static glm::vec3 ambient_color = {0.18f, 0.18f, 0.22f};
static glm::vec3 dir_light_dir = {0.8f, -1.0f, -0.35f};
static glm::vec3 dir_light_color = {0.85f, 0.85f, 0.85f};
static bool show_light_markers = false;
static float shadow_projection_width = 16.0f;
static float shadow_depth_bias = 2.0f;
static float shadow_slope_bias = 2.0f;

static std::vector<PointLightGPU> point_lights = {
    {{-2.5f, 2.0f, 1.5f}, 0.7f, {1.0f, 0.9f, 0.8f}, 0.0f},
    {{ 2.5f, 2.0f, 1.5f}, 0.7f, {0.7f, 0.85f, 1.0f}, 0.0f}
};

static std::vector<SpotLightUI> spot_lights = {
    {{0.0f, 4.0f, 1.0f}, 1.5f, {0.0f, -0.9f, -0.4f}, 15.0f, {1.0f, 1.0f, 0.95f}, 28.0f}
};

static std::vector<SceneObject> scene_objects = {
    {"Cube 1 (Left)",  {-2.5f, 0.6f, 0.0f}, {0.0f,  15.0f, 0.0f}, {1.2f, 1.2f, 1.2f}, {0.6f, 0.6f, 0.6f}, 32.0f,  0, true,  1.0f},
    {"Cube 2 (Right)", { 2.5f, 0.1f, 0.0f}, {0.0f, -25.0f, 0.0f}, {1.2f, 1.2f, 1.2f}, {0.9f, 0.9f, 1.0f}, 128.0f, 0, false, 1.0f},
    {"Floor Platform", { 0.0f, -0.6f, 0.0f}, {0.0f,  0.0f, 0.0f}, {11.0f, 0.2f, 11.0f}, {0.1f, 0.1f, 0.1f}, 64.0f, 0, false, 6.0f}
};

static void generateCubeGeometry(std::vector<Vertex>& out_vertices, std::vector<uint32_t>& out_indices) {
    out_vertices.clear();
    out_indices.clear();

    struct FaceDesc { glm::vec3 corners[4]; };
    const FaceDesc faces[6] = {
        // Front (+Z)
        {{{ -0.5f, -0.5f,  0.5f }, { -0.5f,  0.5f,  0.5f }, {  0.5f,  0.5f,  0.5f }, {  0.5f, -0.5f,  0.5f }}},
        // Back (-Z)
        {{{  0.5f, -0.5f, -0.5f }, {  0.5f,  0.5f, -0.5f }, { -0.5f,  0.5f, -0.5f }, { -0.5f, -0.5f, -0.5f }}},
        // Left (-X)
        {{{ -0.5f, -0.5f, -0.5f }, { -0.5f,  0.5f, -0.5f }, { -0.5f,  0.5f,  0.5f }, { -0.5f, -0.5f,  0.5f }}},
        // Right (+X)
        {{{  0.5f, -0.5f,  0.5f }, {  0.5f,  0.5f,  0.5f }, {  0.5f,  0.5f, -0.5f }, {  0.5f, -0.5f, -0.5f }}},
        // Top (+Y)
        {{{ -0.5f,  0.5f,  0.5f }, { -0.5f,  0.5f, -0.5f }, {  0.5f,  0.5f, -0.5f }, {  0.5f,  0.5f,  0.5f }}},
        // Bottom (-Y)
        {{{ -0.5f, -0.5f, -0.5f }, { -0.5f, -0.5f,  0.5f }, {  0.5f, -0.5f,  0.5f }, {  0.5f, -0.5f, -0.5f }}}
    };

    const glm::vec2 face_uvs[4] = {
        {0.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}
    };

    for (int f = 0; f < 6; ++f) {
        glm::vec3 edge1 = faces[f].corners[1] - faces[f].corners[0];
        glm::vec3 edge2 = faces[f].corners[2] - faces[f].corners[0];
        glm::vec3 normal = glm::normalize(glm::cross(edge2, edge1));

        uint32_t base_idx = static_cast<uint32_t>(out_vertices.size());
        for (int i = 0; i < 4; ++i) {
            out_vertices.push_back({faces[f].corners[i], normal, face_uvs[i]});
        }
        out_indices.push_back(base_idx + 0);
        out_indices.push_back(base_idx + 1);
        out_indices.push_back(base_idx + 2);
        out_indices.push_back(base_idx + 2);
        out_indices.push_back(base_idx + 3);
        out_indices.push_back(base_idx + 0);
    }
}

template <typename Func>
static void executeImmediateCommands(Func&& record_fn) {
    auto& ctx = graphics::internal::context;

    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandPool = app_command_pool;
    alloc_info.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &alloc_info, &cmd);

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin_info);

    record_fn(cmd);

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;

    vkQueueSubmit(ctx.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);

    vkFreeCommandBuffers(ctx.device, app_command_pool, 1, &cmd);
}

static GpuBuffer createDeviceLocalBufferWithStaging(const void* src_data, VkDeviceSize size, VkBufferUsageFlags usage) {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo staging_buf_info{};
    staging_buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    staging_buf_info.size = size;
    staging_buf_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    staging_buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo staging_alloc_info{};
    staging_alloc_info.usage = VMA_MEMORY_USAGE_CPU_ONLY;

    GpuBuffer staging;
    vmaCreateBuffer(ctx.allocator, &staging_buf_info, &staging_alloc_info, &staging.buffer, &staging.allocation, nullptr);

    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, staging.allocation, &mapped);
    std::memcpy(mapped, src_data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.allocator, staging.allocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(ctx.allocator, staging.allocation);

    VkBufferCreateInfo gpu_buf_info{};
    gpu_buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    gpu_buf_info.size = size;
    gpu_buf_info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    gpu_buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo gpu_alloc_info{};
    gpu_alloc_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    GpuBuffer gpu_buffer;
    vmaCreateBuffer(ctx.allocator, &gpu_buf_info, &gpu_alloc_info, &gpu_buffer.buffer, &gpu_buffer.allocation, nullptr);

    executeImmediateCommands([&](VkCommandBuffer cmd) {
        VkBufferCopy copy_region{};
        copy_region.srcOffset = 0;
        copy_region.dstOffset = 0;
        copy_region.size = size;
        vkCmdCopyBuffer(cmd, staging.buffer, gpu_buffer.buffer, 1, &copy_region);
    });

    vmaDestroyBuffer(ctx.allocator, staging.buffer, staging.allocation);
    return gpu_buffer;
}

static GpuBuffer createCpuToGpuBuffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo buf_info{};
    buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_info.size = size;
    buf_info.usage = usage;
    buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;

    GpuBuffer result;
    vmaCreateBuffer(ctx.allocator, &buf_info, &alloc_info, &result.buffer, &result.allocation, nullptr);
    return result;
}

static GpuTexture createTextureFromPixels(const uint8_t* pixels, int width, int height) {
    auto& ctx = graphics::internal::context;
    VkDeviceSize image_size = static_cast<VkDeviceSize>(width) * height * 4;

    VkBufferCreateInfo staging_info{};
    staging_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    staging_info.size = image_size;
    staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo staging_alloc_info{};
    staging_alloc_info.usage = VMA_MEMORY_USAGE_CPU_ONLY;

    GpuBuffer staging;
    vmaCreateBuffer(ctx.allocator, &staging_info, &staging_alloc_info, &staging.buffer, &staging.allocation, nullptr);

    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, staging.allocation, &mapped);
    std::memcpy(mapped, pixels, static_cast<size_t>(image_size));
    vmaFlushAllocation(ctx.allocator, staging.allocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(ctx.allocator, staging.allocation);

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.extent.width = static_cast<uint32_t>(width);
    image_info.extent.height = static_cast<uint32_t>(height);
    image_info.extent.depth = 1;
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo img_alloc_info{};
    img_alloc_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    GpuTexture tex;
    vmaCreateImage(ctx.allocator, &image_info, &img_alloc_info, &tex.image, &tex.allocation, nullptr);

    executeImmediateCommands([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = tex.image;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b1.srcAccessMask = 0;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b1);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier b2 = b1;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b2);
    });

    vmaDestroyBuffer(ctx.allocator, staging.buffer, staging.allocation);

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = tex.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    vkCreateImageView(ctx.device, &view_info, nullptr, &tex.view);
    return tex;
}

static void destroyTexture(GpuTexture& tex) {
    auto& ctx = graphics::internal::context;
    if (tex.view != VK_NULL_HANDLE) {
        vkDestroyImageView(ctx.device, tex.view, nullptr);
        tex.view = VK_NULL_HANDLE;
    }
    if (tex.image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.allocator, tex.image, tex.allocation);
        tex.image = VK_NULL_HANDLE;
    }
}

static bool initializeShadowMap() {
    auto& ctx = graphics::internal::context;
    constexpr VkFormatFeatureFlags2 required_features =
        VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
    for (VkFormat format : {VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT}) {
        VkFormatProperties3 properties3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &properties3};
        vkGetPhysicalDeviceFormatProperties2(ctx.physical_device, format, &properties2);
        if ((properties3.optimalTilingFeatures & required_features) == required_features) {
            shadow_format = format;
            break;
        }
    }
    if (shadow_format == VK_FORMAT_UNDEFINED) return false;

    const VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = shadow_format,
        .extent = {shadow_extent.width, shadow_extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    const VmaAllocationCreateInfo allocation_info{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(ctx.allocator, &image_info, &allocation_info, &shadow_map.image,
                       &shadow_map.allocation, nullptr) != VK_SUCCESS) {
        return false;
    }

    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_map.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = shadow_format,
        .subresourceRange = shadow_subresource,
    };
    if (vkCreateImageView(ctx.device, &view_info, nullptr, &shadow_map.view) != VK_SUCCESS) {
        return false;
    }

    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    return vkCreateSampler(ctx.device, &sampler_info, nullptr, &shadow_sampler) == VK_SUCCESS;
}

static VkShaderModule loadShaderModule(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open shader: " << path << std::endl;
        return VK_NULL_HANDLE;
    }
    size_t fileSize = static_cast<size_t>(file.tellg());
    std::vector<uint32_t> buffer(fileSize / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), fileSize);
    file.close();

    VkShaderModuleCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    create_info.codeSize = fileSize;
    create_info.pCode = buffer.data();

    VkShaderModule module = VK_NULL_HANDLE;
    vkCreateShaderModule(graphics::internal::context.device, &create_info, nullptr, &module);
    return module;
}

static bool addMaterial(const std::string& name, const uint8_t* pixels, int width, int height) {
    if (materials.size() >= MAX_MATERIALS) return false;
    auto& ctx = graphics::internal::context;

    Material mat{};
    mat.name = name;
    mat.albedo = createTextureFromPixels(pixels, width, height);

    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = descriptor_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &material_set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &alloc_info, &mat.descriptor_set) != VK_SUCCESS) {
        destroyTexture(mat.albedo);
        std::cerr << "Failed to allocate descriptor set!\n";
        return false;
    }

    VkDescriptorImageInfo img_info{};
    img_info.sampler = texture_sampler;
    img_info.imageView = mat.albedo.view;
    img_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = mat.descriptor_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &img_info;

    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);

    materials.push_back(mat);
    std::cout << "Loaded material: " << mat.name << " (" << width << "x" << height << ")\n";
    return true;
}

static bool initializeFloorMaterial() {
    const uint8_t pixels[] = {
        183, 190, 197, 255, 211, 218, 223, 255,
        211, 218, 223, 255, 183, 190, 197, 255,
    };
    return addMaterial("Floor tiles", pixels, 2, 2);
}

static void scanAndLoadTexturesFromFolder(const std::string& folder) {
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tga" || ext == ".gif") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());

    for (const auto& f : files) {
        int width = 0, height = 0, channels = 0;
        stbi_uc* pixels = stbi_load(f.c_str(), &width, &height, &channels, STBI_rgb_alpha);
        if (!pixels) {
            std::cerr << "Failed to load file: " << f << '\n';
            continue;
        }

        std::string name = std::filesystem::path(f).filename().string();
        if (addMaterial(name, pixels, width, height)) {
            int index = static_cast<int>(materials.size() - 1);
            if (name == "creeper_albedo.bmp") scene_objects[0].material_index = index;
            if (name == "parrot.png") scene_objects[1].material_index = index;
        }
        stbi_image_free(pixels);

        if (materials.size() == MAX_MATERIALS) break;
    }
}

bool initialize() {
    auto& ctx = graphics::internal::context;

    if (!initializeShadowMap()) {
        std::cerr << "Failed to create shadow map or comparison sampler\n";
        return false;
    }

    VkCommandPoolCreateInfo cmd_pool_info{};
    cmd_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmd_pool_info.queueFamilyIndex = ctx.graphics_queue_index;
    cmd_pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    if (vkCreateCommandPool(ctx.device, &cmd_pool_info, nullptr, &app_command_pool) != VK_SUCCESS) {
        return false;
    }

    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &dev_props);
    size_t min_align = dev_props.limits.minUniformBufferOffsetAlignment;
    dynamic_alignment = sizeof(DynamicModelUniform);
    if (min_align > 0) {
        dynamic_alignment = (dynamic_alignment + min_align - 1) & ~(min_align - 1);
    }

    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    generateCubeGeometry(vertices, indices);
    cube_index_count = static_cast<uint32_t>(indices.size());

    vertex_buffer = createDeviceLocalBufferWithStaging(
        vertices.data(), vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
    );
    index_buffer = createDeviceLocalBufferWithStaging(
        indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT
    );

    scene_ubo_buffer = createCpuToGpuBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    point_lights_ssbo = createCpuToGpuBuffer(sizeof(PointLightGPU) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    spot_lights_ssbo = createCpuToGpuBuffer(sizeof(SpotLightGPU) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    dynamic_model_ubo = createCpuToGpuBuffer(dynamic_alignment * MAX_DYN_OBJECTS, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_NEAREST;
    sampler_info.minFilter = VK_FILTER_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    vkCreateSampler(ctx.device, &sampler_info, nullptr, &texture_sampler);

    VkDescriptorSetLayoutBinding scene_bindings[5]{};
    scene_bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    scene_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    scene_bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    scene_bindings[3] = {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    scene_bindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo scene_layout_info{};
    scene_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    scene_layout_info.bindingCount = 5;
    scene_layout_info.pBindings = scene_bindings;
    vkCreateDescriptorSetLayout(ctx.device, &scene_layout_info, nullptr, &scene_set_layout);

    VkDescriptorSetLayoutBinding mat_binding{};
    mat_binding = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo mat_layout_info{};
    mat_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    mat_layout_info.bindingCount = 1;
    mat_layout_info.pBindings = &mat_binding;
    vkCreateDescriptorSetLayout(ctx.device, &mat_layout_info, nullptr, &material_set_layout);

    VkDescriptorPoolSize pool_sizes[4]{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1};
    pool_sizes[3] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 + MAX_MATERIALS};

    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1 + MAX_MATERIALS;
    pool_info.poolSizeCount = 4;
    pool_info.pPoolSizes = pool_sizes;
    vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &descriptor_pool);

    VkDescriptorSetAllocateInfo scene_set_alloc{};
    scene_set_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    scene_set_alloc.descriptorPool = descriptor_pool;
    scene_set_alloc.descriptorSetCount = 1;
    scene_set_alloc.pSetLayouts = &scene_set_layout;
    vkAllocateDescriptorSets(ctx.device, &scene_set_alloc, &scene_descriptor_set);

    VkDescriptorBufferInfo b_scene{scene_ubo_buffer.buffer, 0, sizeof(SceneUniforms)};
    VkDescriptorBufferInfo b_point{point_lights_ssbo.buffer, 0, sizeof(PointLightGPU) * MAX_LIGHTS};
    VkDescriptorBufferInfo b_spot{spot_lights_ssbo.buffer, 0, sizeof(SpotLightGPU) * MAX_LIGHTS};
    VkDescriptorBufferInfo b_dyn{dynamic_model_ubo.buffer, 0, sizeof(DynamicModelUniform)};

    const VkDescriptorImageInfo shadow_info{shadow_sampler, shadow_map.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet scene_writes[5]{};
    scene_writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_descriptor_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b_scene, nullptr};
    scene_writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_descriptor_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_point, nullptr};
    scene_writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_descriptor_set, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_spot, nullptr};
    scene_writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_descriptor_set, 3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &b_dyn, nullptr};
    scene_writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_descriptor_set, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadow_info, nullptr, nullptr};
    vkUpdateDescriptorSets(ctx.device, 5, scene_writes, 0, nullptr);

    if (!initializeFloorMaterial()) return false;
    scanAndLoadTexturesFromFolder("assets/textures");

    VkShaderModule vert_module = loadShaderModule("shaders/shader.vert.spv");
    VkShaderModule frag_module = loadShaderModule("shaders/shader.frag.spv");
    if (!vert_module || !frag_module) {
        vkDestroyShaderModule(ctx.device, vert_module, nullptr);
        vkDestroyShaderModule(ctx.device, frag_module, nullptr);
        std::cerr << "Failed to load shaders!\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo shader_stages[2]{};
    shader_stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shader_stages[0].module = vert_module;
    shader_stages[0].pName = "main";

    shader_stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shader_stages[1].module = frag_module;
    shader_stages[1].pName = "main";

    VkVertexInputBindingDescription binding_desc{};
    binding_desc.binding = 0;
    binding_desc.stride = sizeof(Vertex);
    binding_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attr_descs[3]{};
    attr_descs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)};
    attr_descs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};
    attr_descs[2] = {2, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(Vertex, uv)};

    VkPipelineVertexInputStateCreateInfo vertex_input_info{};
    vertex_input_info.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input_info.vertexBindingDescriptionCount = 1;
    vertex_input_info.pVertexBindingDescriptions = &binding_desc;
    vertex_input_info.vertexAttributeDescriptionCount = 3;
    vertex_input_info.pVertexAttributeDescriptions = attr_descs;

    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth_stencil.depthTestEnable = VK_TRUE;
    depth_stencil.depthWriteEnable = VK_TRUE;
    depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState color_blend_attachment{};
    color_blend_attachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo color_blending{};
    color_blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blending.attachmentCount = 1;
    color_blending.pAttachments = &color_blend_attachment;

    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic_state{};
    dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic_state.dynamicStateCount = 2;
    dynamic_state.pDynamicStates = dynamic_states;

    VkDescriptorSetLayout set_layouts[2] = {scene_set_layout, material_set_layout};
    VkPushConstantRange push_range{};
    push_range.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    push_range.offset = 0;
    push_range.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 2;
    pipeline_layout_info.pSetLayouts = set_layouts;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push_range;
    vkCreatePipelineLayout(ctx.device, &pipeline_layout_info, nullptr, &pipeline_layout);

    VkGraphicsPipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = 2;
    pipeline_info.pStages = shader_stages;
    pipeline_info.pVertexInputState = &vertex_input_info;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &rasterizer;
    pipeline_info.pMultisampleState = &multisampling;
    pipeline_info.pDepthStencilState = &depth_stencil;
    pipeline_info.pColorBlendState = &color_blending;
    pipeline_info.pDynamicState = &dynamic_state;
    pipeline_info.layout = pipeline_layout;
    pipeline_info.renderPass = ctx.render_pass;
    pipeline_info.subpass = 0;

    bool ok = (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &graphics_pipeline) == VK_SUCCESS);

    vkDestroyShaderModule(ctx.device, vert_module, nullptr);
    vkDestroyShaderModule(ctx.device, frag_module, nullptr);

    if (!ok) return false;

    VkShaderModule shadow_module = loadShaderModule("shaders/shadow.vert.spv");
    if (!shadow_module) return false;

    const VkPipelineRenderingCreateInfo shadow_rendering{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .depthAttachmentFormat = shadow_format,
    };
    const VkDynamicState shadow_dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    shader_stages[0].module = shadow_module;
    vertex_input_info.vertexAttributeDescriptionCount = 1;
    rasterizer.depthBiasEnable = VK_TRUE;
    color_blending.attachmentCount = 0;
    color_blending.pAttachments = nullptr;
    dynamic_state.dynamicStateCount = 3;
    dynamic_state.pDynamicStates = shadow_dynamic_states;
    pipeline_info.pNext = &shadow_rendering;
    pipeline_info.stageCount = 1;
    pipeline_info.renderPass = VK_NULL_HANDLE;

    VkResult shadow_result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                       &pipeline_info, nullptr, &shadow_pipeline);
    vkDestroyShaderModule(ctx.device, shadow_module, nullptr);
    return shadow_result == VK_SUCCESS;
}

void update(double time) {
    auto& ctx = graphics::internal::context;

    static double last_time = 0.0;
    double dt = (last_time == 0.0) ? 0.016 : (time - last_time);
    last_time = time;
    if (dt > 0.1 || dt <= 0.0) dt = 0.016;

    if (animate_cubes) {
        total_time += static_cast<float>(dt) * orbit_speed;
    }

    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(318, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab #4: Shadow Mapping");

    if (ImGui::CollapsingHeader("Sun Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PushItemWidth(178.0f);
        ImGui::DragFloat3("Sun Direction", &dir_light_dir.x, 0.02f, -1.0f, 1.0f);
        ImGui::SliderFloat("Projection Width", &shadow_projection_width, 1.0f, 32.0f, "%.1f");
        ImGui::Text("Coverage: %.1f x %.1f (%.1f units squared)", shadow_projection_width,
                    shadow_projection_width, shadow_projection_width * shadow_projection_width);
        ImGui::SliderFloat("Depth Bias", &shadow_depth_bias, 0.0f, 16.0f, "%.2f");
        ImGui::SliderFloat("Slope Bias", &shadow_slope_bias, 0.0f, 8.0f, "%.2f");
        ImGui::PopItemWidth();
    }

    if (ImGui::CollapsingHeader("Camera & Projection")) {
        ImGui::Checkbox("Orthographic Projection", &use_orthographic);
        ImGui::DragFloat3("Camera Position", &cam_pos.x, 0.05f);
        ImGui::SliderFloat("Yaw", &cam_yaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch", &cam_pitch, -89.0f, 89.0f);
        ImGui::SliderFloat("FOV", &cam_fov, 20.0f, 110.0f);
    }

    if (ImGui::CollapsingHeader("Objects")) {
        ImGui::Checkbox("Animate Orbit & Nontrivial Time", &animate_cubes);
        ImGui::SliderFloat("Orbit Radius (No Collision)", &orbit_radius, 0.0f, 1.85f);
        ImGui::SliderFloat("Orbit Speed", &orbit_speed, 0.1f, 3.5f);

        std::vector<const char*> mat_names;
        for (const auto& m : materials) mat_names.push_back(m.name.c_str());

        for (size_t i = 0; i < scene_objects.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            ImGui::Separator();
            ImGui::Text("%s", scene_objects[i].name.c_str());

            ImGui::Combo("Texture (Albedo)", &scene_objects[i].material_index, mat_names.data(), static_cast<int>(mat_names.size()));

            ImGui::Checkbox("Nontrivial Sampling (Push Constant)", &scene_objects[i].nontrivial_sampling);

            ImGui::DragFloat3("Position", &scene_objects[i].position.x, 0.05f);
            ImGui::DragFloat3("Rotation", &scene_objects[i].rotation_deg.x, 1.0f);
            ImGui::DragFloat3("Scale", &scene_objects[i].scale.x, 0.05f, 0.1f, 20.0f);
            ImGui::ColorEdit3("Specular Color", &scene_objects[i].specular_color.x);
            ImGui::SliderFloat("Shininess (Alpha)", &scene_objects[i].shininess, 2.0f, 256.0f);
            ImGui::SliderFloat("UV Tiling Scale", &scene_objects[i].uv_scale, 0.5f, 10.0f);
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Lighting (Blinn-Phong)")) {
        ImGui::ColorEdit3("Ambient Light", &ambient_color.x);
        ImGui::ColorEdit3("Directional Color", &dir_light_color.x);
        ImGui::Checkbox("Show Light Markers", &show_light_markers);

        ImGui::Separator();
        ImGui::Text("Point Lights (%zu / %u)", point_lights.size(), MAX_LIGHTS);
        if (ImGui::Button("+ Add Point Light") && point_lights.size() < MAX_LIGHTS) {
            point_lights.push_back({{0.0f, 2.0f, 0.0f}, 4.0f, {1.0f, 1.0f, 1.0f}, 0.0f});
        }
        for (size_t i = 0; i < point_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(100 + i));
            ImGui::Separator();
            ImGui::Text("Point Light #%zu", i + 1);
            ImGui::DragFloat3("Position", &point_lights[i].position.x, 0.05f);
            ImGui::ColorEdit3("Color", &point_lights[i].color.x);
            ImGui::SliderFloat("Intensity", &point_lights[i].intensity, 0.0f, 25.0f);
            if (ImGui::Button("Delete Light")) {
                point_lights.erase(point_lights.begin() + static_cast<ptrdiff_t>(i));
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }

        ImGui::Separator();
        ImGui::Text("Spot Lights (%zu / %u)", spot_lights.size(), MAX_LIGHTS);
        if (ImGui::Button("+ Add Spot Light") && spot_lights.size() < MAX_LIGHTS) {
            spot_lights.push_back({{0.0f, 3.5f, 0.0f}, 10.0f, {0.0f, -1.0f, 0.0f}, 15.0f, {1.0f, 0.9f, 0.8f}, 25.0f});
        }
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(200 + i));
            ImGui::Separator();
            ImGui::Text("Spot Light #%zu", i + 1);
            ImGui::DragFloat3("Position", &spot_lights[i].position.x, 0.05f);
            ImGui::DragFloat3("Direction", &spot_lights[i].direction.x, 0.02f, -1.0f, 1.0f);
            ImGui::ColorEdit3("Color", &spot_lights[i].color.x);
            ImGui::SliderFloat("Intensity", &spot_lights[i].intensity, 0.0f, 30.0f);
            ImGui::SliderFloat("Inner Angle", &spot_lights[i].inner_angle_deg, 1.0f, 80.0f);
            ImGui::SliderFloat("Outer Angle", &spot_lights[i].outer_angle_deg, spot_lights[i].inner_angle_deg + 0.1f, 89.0f);
            if (ImGui::Button("Delete Spot")) {
                spot_lights.erase(spot_lights.begin() + static_cast<ptrdiff_t>(i));
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }
    }

    ImGui::End();

    glm::vec3 front;
    front.x = std::cos(glm::radians(cam_yaw)) * std::cos(glm::radians(cam_pitch));
    front.y = std::sin(glm::radians(cam_pitch));
    front.z = std::sin(glm::radians(cam_yaw)) * std::cos(glm::radians(cam_pitch));
    front = glm::normalize(front);

    glm::mat4 view = glm::lookAt(cam_pos, cam_pos + front, glm::vec3(0.0f, 1.0f, 0.0f));
    float aspect = static_cast<float>(ctx.swapchain_extent.width) /
                   std::max(1.0f, static_cast<float>(ctx.swapchain_extent.height));

    glm::mat4 proj;
    if (use_orthographic) {
        float ortho_size = 4.0f;
        proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect, -ortho_size, ortho_size, 0.1f, 100.0f);
    } else {
        proj = glm::perspective(glm::radians(cam_fov), aspect, 0.1f, 100.0f);
    }
    proj[1][1] *= -1.0f;

    SceneUniforms scene_data{};
    scene_data.view_projection = proj * view;
    scene_data.camera_position = cam_pos;
    const glm::vec3 sun_direction = glm::dot(dir_light_dir, dir_light_dir) > 1e-6f
        ? glm::normalize(dir_light_dir) : glm::vec3(0.0f, -1.0f, 0.0f);
    const glm::vec3 sun_up = std::abs(sun_direction.y) > 0.99f
        ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::mat4 light_view = glm::lookAt(-sun_direction * 18.0f, glm::vec3(0.0f), sun_up);
    const float half_width = shadow_projection_width * 0.5f;
    glm::mat4 light_proj = glm::ortho(-half_width, half_width, -half_width, half_width, 0.1f, 40.0f);
    light_proj[1][1] *= -1.0f;
    scene_data.light_view_projection = light_proj * light_view;
    scene_data.directional_light_direction = sun_direction;
    scene_data.directional_light_color = dir_light_color;
    scene_data.ambient_light = ambient_color;
    scene_data.point_light_count = static_cast<uint32_t>(point_lights.size());
    scene_data.spot_light_count = static_cast<uint32_t>(spot_lights.size());

    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator, scene_ubo_buffer.allocation, &mapped);
    std::memcpy(mapped, &scene_data, sizeof(SceneUniforms));
    vmaFlushAllocation(ctx.allocator, scene_ubo_buffer.allocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(ctx.allocator, scene_ubo_buffer.allocation);

    if (!point_lights.empty()) {
        vmaMapMemory(ctx.allocator, point_lights_ssbo.allocation, &mapped);
        std::memcpy(mapped, point_lights.data(), sizeof(PointLightGPU) * point_lights.size());
        vmaFlushAllocation(ctx.allocator, point_lights_ssbo.allocation, 0, VK_WHOLE_SIZE);
        vmaUnmapMemory(ctx.allocator, point_lights_ssbo.allocation);
    }

    if (!spot_lights.empty()) {
        std::vector<SpotLightGPU> spot_gpu(spot_lights.size());
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            float inner_rad = glm::radians(spot_lights[i].inner_angle_deg);
            float outer_rad = glm::radians(std::max(spot_lights[i].outer_angle_deg, spot_lights[i].inner_angle_deg + 0.1f));
            spot_gpu[i].position = spot_lights[i].position;
            spot_gpu[i].intensity = spot_lights[i].intensity;
            spot_gpu[i].direction = glm::normalize(spot_lights[i].direction);
            spot_gpu[i].inner_cutoff = std::cos(inner_rad);
            spot_gpu[i].color = spot_lights[i].color;
            spot_gpu[i].outer_cutoff = std::cos(outer_rad);
        }
        vmaMapMemory(ctx.allocator, spot_lights_ssbo.allocation, &mapped);
        std::memcpy(mapped, spot_gpu.data(), sizeof(SpotLightGPU) * spot_gpu.size());
        vmaFlushAllocation(ctx.allocator, spot_lights_ssbo.allocation, 0, VK_WHOLE_SIZE);
        vmaUnmapMemory(ctx.allocator, spot_lights_ssbo.allocation);
    }

    uint8_t* dyn_base = nullptr;
    vmaMapMemory(ctx.allocator, dynamic_model_ubo.allocation, reinterpret_cast<void**>(&dyn_base));

    for (size_t i = 0; i < scene_objects.size(); ++i) {
        glm::vec3 pos = scene_objects[i].position;
        if (animate_cubes && i < 2) {
            float phase = (i == 0) ? 0.0f : glm::pi<float>();
            pos.x += std::cos(total_time + phase) * orbit_radius;
            pos.z += std::sin(total_time + phase) * orbit_radius;
        }

        glm::mat4 m(1.0f);
        m = glm::translate(m, pos);
        m = glm::rotate(m, glm::radians(scene_objects[i].rotation_deg.x), glm::vec3(1.0f, 0.0f, 0.0f));
        m = glm::rotate(m, glm::radians(scene_objects[i].rotation_deg.y) + (animate_cubes && i < 2 ? total_time * 0.6f : 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        m = glm::rotate(m, glm::radians(scene_objects[i].rotation_deg.z), glm::vec3(0.0f, 0.0f, 1.0f));
        m = glm::scale(m, scene_objects[i].scale);

        auto* slot = reinterpret_cast<DynamicModelUniform*>(dyn_base + i * dynamic_alignment);
        slot->model = m;
        slot->specular_color = scene_objects[i].specular_color;
        slot->alpha = scene_objects[i].shininess;
        slot->marker_color = glm::vec3(1.0f);
    }

    size_t slot_idx = scene_objects.size();
    for (const auto& pl : point_lights) {
        if (slot_idx >= MAX_DYN_OBJECTS) break;
        glm::mat4 m = glm::translate(glm::mat4(1.0f), pl.position);
        m = glm::scale(m, glm::vec3(0.18f));
        auto* slot = reinterpret_cast<DynamicModelUniform*>(dyn_base + slot_idx * dynamic_alignment);
        slot->model = m;
        slot->specular_color = glm::vec3(0.0f);
        slot->alpha = 1.0f;
        slot->marker_color = pl.color;
        ++slot_idx;
    }
    for (const auto& sl : spot_lights) {
        if (slot_idx >= MAX_DYN_OBJECTS) break;
        glm::mat4 m = glm::translate(glm::mat4(1.0f), sl.position);
        m = glm::scale(m, glm::vec3(0.22f));
        auto* slot = reinterpret_cast<DynamicModelUniform*>(dyn_base + slot_idx * dynamic_alignment);
        slot->model = m;
        slot->specular_color = glm::vec3(0.0f);
        slot->alpha = 1.0f;
        slot->marker_color = sl.color;
        ++slot_idx;
    }

    vmaFlushAllocation(ctx.allocator, dynamic_model_ubo.allocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(ctx.allocator, dynamic_model_ubo.allocation);
}

static void renderShadowMap(VkCommandBuffer cmd) {
    constexpr VkPipelineStageFlags depth_stages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = shadow_map_initialized ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT} : 0u,
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = shadow_map_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_map.image,
        .subresourceRange = shadow_subresource,
    };
    vkCmdPipelineBarrier(cmd, shadow_map_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                                    : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    const VkRenderingAttachmentInfo depth_attachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = shadow_map.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };
    const VkRenderingInfo rendering{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, shadow_extent},
        .layerCount = 1,
        .pDepthAttachment = &depth_attachment,
    };
    vkCmdBeginRendering(cmd, &rendering);

    const VkViewport viewport{0.0f, 0.0f, float(shadow_extent.width), float(shadow_extent.height), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &rendering.renderArea);
    vkCmdSetDepthBias(cmd, shadow_depth_bias, 0.0f, shadow_slope_bias);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

    for (size_t i = 0; i < scene_objects.size(); ++i) {
        uint32_t dynamic_offset = static_cast<uint32_t>(i * dynamic_alignment);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                0, 1, &scene_descriptor_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(cmd, cube_index_count, 1, 0, 0, 0);
    }
    vkCmdEndRendering(cmd);

    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    shadow_map_initialized = true;
}

void render(const graphics::internal::FrameData& fd) {
    if (graphics_pipeline == VK_NULL_HANDLE) return;

    auto& ctx = graphics::internal::context;

    vkResetCommandBuffer(fd.command_buffer, 0);
    VkCommandBufferBeginInfo cmd_begin{};
    cmd_begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cmd_begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(fd.command_buffer, &cmd_begin);

    const VkDeviceSize vb_offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.buffer, &vb_offset);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    renderShadowMap(fd.command_buffer);

    VkClearValue clear_values[2]{};
    clear_values[0].color = {{0.06f, 0.06f, 0.09f, 1.0f}};
    clear_values[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo rp_begin{};
    rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_begin.renderPass = ctx.render_pass;
    rp_begin.framebuffer = fd.framebuffer;
    rp_begin.renderArea.offset = {0, 0};
    rp_begin.renderArea.extent = ctx.swapchain_extent;
    rp_begin.clearValueCount = 2;
    rp_begin.pClearValues = clear_values;

    vkCmdBeginRenderPass(fd.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(ctx.swapchain_extent.width);
    viewport.height = static_cast<float>(ctx.swapchain_extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = ctx.swapchain_extent;
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline);

    for (size_t i = 0; i < scene_objects.size(); ++i) {
        uint32_t dynamic_offset = static_cast<uint32_t>(i * dynamic_alignment);
        vkCmdBindDescriptorSets(
            fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 0, 1, &scene_descriptor_set,
            1, &dynamic_offset
        );

        int mat_idx = glm::clamp(scene_objects[i].material_index, 0, static_cast<int>(materials.size()) - 1);
        vkCmdBindDescriptorSets(
            fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 1, 1, &materials[mat_idx].descriptor_set,
            0, nullptr
        );

        PushConstants pc{};
        pc.time = total_time;
        pc.nontrivial_sampling = scene_objects[i].nontrivial_sampling ? 1u : 0u;
        pc.is_light_marker = 0u;
        pc.uv_scale = scene_objects[i].uv_scale;
        vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

        vkCmdDrawIndexed(fd.command_buffer, cube_index_count, 1, 0, 0, 0);
    }

    if (show_light_markers) {
        size_t total_markers = point_lights.size() + spot_lights.size();
        for (size_t m = 0; m < total_markers; ++m) {
            size_t slot_idx = scene_objects.size() + m;
            if (slot_idx >= MAX_DYN_OBJECTS) break;

            uint32_t dynamic_offset = static_cast<uint32_t>(slot_idx * dynamic_alignment);
            vkCmdBindDescriptorSets(
                fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipeline_layout, 0, 1, &scene_descriptor_set,
                1, &dynamic_offset
            );

            vkCmdBindDescriptorSets(
                fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipeline_layout, 1, 1, &materials[0].descriptor_set,
                0, nullptr
            );

            PushConstants pc{};
            pc.time = total_time;
            pc.nontrivial_sampling = 0u;
            pc.is_light_marker = 1u;
            pc.uv_scale = 1.0f;
            vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

            vkCmdDrawIndexed(fd.command_buffer, cube_index_count, 1, 0, 0, 0);
        }
    }

    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyPipeline(ctx.device, graphics_pipeline, nullptr);
    vkDestroyPipeline(ctx.device, shadow_pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);

    vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, scene_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, material_set_layout, nullptr);

    for (auto& mat : materials) {
        destroyTexture(mat.albedo);
    }
    materials.clear();

    vkDestroySampler(ctx.device, texture_sampler, nullptr);
    vkDestroySampler(ctx.device, shadow_sampler, nullptr);
    destroyTexture(shadow_map);

    vmaDestroyBuffer(ctx.allocator, vertex_buffer.buffer, vertex_buffer.allocation);
    vmaDestroyBuffer(ctx.allocator, index_buffer.buffer, index_buffer.allocation);
    vmaDestroyBuffer(ctx.allocator, scene_ubo_buffer.buffer, scene_ubo_buffer.allocation);
    vmaDestroyBuffer(ctx.allocator, point_lights_ssbo.buffer, point_lights_ssbo.allocation);
    vmaDestroyBuffer(ctx.allocator, spot_lights_ssbo.buffer, spot_lights_ssbo.allocation);
    vmaDestroyBuffer(ctx.allocator, dynamic_model_ubo.buffer, dynamic_model_ubo.allocation);

    vkDestroyCommandPool(ctx.device, app_command_pool, nullptr);
}

} // namespace application
