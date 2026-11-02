#include "application.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <vector>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <algorithm>

namespace application {


struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
};

struct SceneUniforms {
    alignas(16) glm::mat4 view_projection;
    alignas(16) glm::vec3 camera_position;
    alignas(16) glm::vec3 directional_light_direction;
    alignas(16) glm::vec3 directional_light_color;
    alignas(16) glm::vec3 ambient_light;
    alignas(4)  uint32_t point_light_count;
    alignas(4)  uint32_t spot_light_count;
};

struct PointLightGPU {
    alignas(16) glm::vec3 position;
    alignas(4)  float intensity;
    alignas(16) glm::vec3 color;
    alignas(4)  float _pad = 0.0f;
};

struct SpotLightGPU {
    alignas(16) glm::vec3 position;
    alignas(4)  float intensity;
    alignas(16) glm::vec3 direction;
    alignas(4)  float inner_cutoff;
    alignas(16) glm::vec3 color;
    alignas(4)  float outer_cutoff;
};

struct ModelUniform {
    alignas(16) glm::mat4 model;
    alignas(16) glm::vec3 albedo;
    alignas(4)  float is_light_marker;
    alignas(16) glm::vec3 specular;
    alignas(4)  float alpha;
};

static std::vector<Vertex> g_cubeVertices;
static std::vector<uint32_t> g_cubeIndices;

void generateCubeGeometry() {
    g_cubeVertices.clear();
    g_cubeIndices.clear();

    
    const glm::vec3 corners[8] = {
        {-0.5f, -0.5f,  0.5f}, // 0
        { 0.5f, -0.5f,  0.5f}, // 1
        { 0.5f,  0.5f,  0.5f}, // 2
        {-0.5f,  0.5f,  0.5f}, // 3
        {-0.5f, -0.5f, -0.5f}, // 4
        { 0.5f, -0.5f, -0.5f}, // 5
        { 0.5f,  0.5f, -0.5f}, // 6
        {-0.5f,  0.5f, -0.5f}  // 7
    };

    const int faces[6][4] = {
        {0, 1, 2, 3}, // Передняя грань (+Z)
        {5, 4, 7, 6}, // Задняя грань (-Z)
        {4, 0, 3, 7}, // Левая грань (-X)
        {1, 5, 6, 2}, // Правая грань (+X)
        {3, 2, 6, 7}, // Верхняя грань (+Y)
        {4, 5, 1, 0}  // Нижняя грань (-Y)
    };

    for (int f = 0; f < 6; ++f) {
        glm::vec3 p0 = corners[faces[f][0]];
        glm::vec3 p1 = corners[faces[f][1]];
        glm::vec3 p2 = corners[faces[f][2]];
        glm::vec3 p3 = corners[faces[f][3]];

        glm::vec3 edge1 = p1 - p0;
        glm::vec3 edge2 = p2 - p0;
        glm::vec3 face_normal = glm::normalize(glm::cross(edge1, edge2));

        uint32_t base_index = static_cast<uint32_t>(g_cubeVertices.size());
        g_cubeVertices.push_back({p0, face_normal});
        g_cubeVertices.push_back({p1, face_normal});
        g_cubeVertices.push_back({p2, face_normal});
        g_cubeVertices.push_back({p3, face_normal});

    
        g_cubeIndices.push_back(base_index + 0);
        g_cubeIndices.push_back(base_index + 1);
        g_cubeIndices.push_back(base_index + 2);
        g_cubeIndices.push_back(base_index + 2);
        g_cubeIndices.push_back(base_index + 3);
        g_cubeIndices.push_back(base_index + 0);
    }
}


struct ObjectTransform {
    glm::vec3 position{0.0f, 0.0f, 0.0f};
    glm::vec3 rotation{0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f, 1.0f, 1.0f};
    glm::vec3 albedo{1.0f, 1.0f, 1.0f};
    glm::vec3 specular{1.0f, 1.0f, 1.0f};
    float shininess = 64.0f;
};


struct PointLightUI {
    glm::vec3 position{0.0f, 1.5f, 0.0f};
    glm::vec3 color{1.0f, 1.0f, 1.0f};
    float intensity = 3.0f;
};

struct SpotLightUI {
    glm::vec3 position{0.0f, 3.0f, 0.0f};
    glm::vec3 direction{0.0f, -1.0f, 0.0f};
    glm::vec3 color{1.0f, 0.9f, 0.7f};
    float intensity = 6.0f;
    float inner_angle_deg = 12.5f;
    float outer_angle_deg = 22.0f;
};

struct AppState {
    glm::vec3 cam_pos{0.0f, 2.2f, 6.5f};
    float cam_yaw = -90.0f;
    float cam_pitch = -15.0f;
    float cam_fov = 60.0f;   
    bool is_perspective = true;


    bool is_animating = false;
    float anim_speed = 0.8f;
    float anim_radius = 1.8f;
    float anim_time = 0.0f;

    ObjectTransform cube1{
        glm::vec3(-1.3f, 0.3f, 0.0f),
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(1.0f),
        glm::vec3(1.0f, 0.75f, 0.25f),
        glm::vec3(1.0f, 1.0f, 1.0f),
        64.0f
    };
    ObjectTransform cube2{
        glm::vec3(1.3f, 0.3f, 0.0f),
        glm::vec3(0.0f, 35.0f, 0.0f),
        glm::vec3(0.85f),
        glm::vec3(0.2f, 0.75f, 1.0f),
        glm::vec3(1.0f, 1.0f, 1.0f),
        32.0f
    };
    ObjectTransform floor_plane{
        glm::vec3(0.0f, -0.6f, 0.0f),
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(10.0f, 0.2f, 10.0f),
        glm::vec3(0.55f, 0.55f, 0.6f),
        glm::vec3(0.4f, 0.4f, 0.4f),
        32.0f
    };

    // Рассеянный (Ambient) и Направленный (Directional) свет
    glm::vec3 ambient_light{0.12f, 0.12f, 0.15f};
    glm::vec3 dir_light_direction{-0.4f, -1.0f, -0.3f};
    glm::vec3 dir_light_color{0.35f, 0.35f, 0.35f};
    float dir_light_intensity = 1.0f;

    std::vector<PointLightUI> point_lights = {
        {glm::vec3(-1.8f, 1.4f, 1.2f), glm::vec3(1.0f, 0.25f, 0.25f), 3.0f},
        {glm::vec3( 1.8f, 1.4f, 1.2f), glm::vec3(0.25f, 1.0f, 0.35f), 3.0f}
    };
    std::vector<SpotLightUI> spot_lights = {
        {glm::vec3(0.0f, 3.2f, 0.5f), glm::vec3(0.0f, -1.0f, -0.15f), glm::vec3(1.0f, 0.95f, 0.8f), 8.0f, 12.0f, 24.0f}
    };

    bool show_light_markers = true;
    float marker_scale = 0.18f;
};

static AppState g_appState;

constexpr uint32_t MAX_LIGHTS = 32;
constexpr uint32_t BASE_MODEL_COUNT = 3;
constexpr uint32_t MAX_MODEL_SLOTS = BASE_MODEL_COUNT + MAX_LIGHTS * 2;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_buffer_allocation = VK_NULL_HANDLE;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_buffer_allocation = VK_NULL_HANDLE;

VkBuffer scene_ub = VK_NULL_HANDLE;
VmaAllocation scene_ub_alloc = VK_NULL_HANDLE;
SceneUniforms* scene_ub_mapped = nullptr;

VkBuffer point_lights_ssbo = VK_NULL_HANDLE;
VmaAllocation point_lights_ssbo_alloc = VK_NULL_HANDLE;
PointLightGPU* point_lights_ssbo_mapped = nullptr;

VkBuffer spot_lights_ssbo = VK_NULL_HANDLE;
VmaAllocation spot_lights_ssbo_alloc = VK_NULL_HANDLE;
SpotLightGPU* spot_lights_ssbo_mapped = nullptr;

VkBuffer model_ub[MAX_MODEL_SLOTS] = {};
VmaAllocation model_ub_alloc[MAX_MODEL_SLOTS] = {};
ModelUniform* model_ub_mapped[MAX_MODEL_SLOTS] = {};

VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;

VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
VkDescriptorSet model_descriptor_sets[MAX_MODEL_SLOTS] = {};

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkShaderModule loadShaderModule(const char path[]) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open shader file: " << path << "\n";
        return VK_NULL_HANDLE;
    }

    const size_t size = static_cast<size_t>(file.tellg());
    std::vector<uint32_t> buffer(size / sizeof(uint32_t));

    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), size);
    file.close();

    VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size,
        .pCode = buffer.data(),
    };

    VkShaderModule result = VK_NULL_HANDLE;
    if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &result) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return result;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VmaMemoryUsage memory_usage,
                  VmaAllocationCreateFlags flags, VkBuffer& out_buffer, VmaAllocation& out_alloc, void** out_mapped = nullptr) {
    auto& context = graphics::internal::context;

    VkBufferCreateInfo buf_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    VmaAllocationCreateInfo alloc_info{
        .flags = flags,
        .usage = memory_usage,
    };

    VmaAllocationInfo result_info{};
    if (vmaCreateBuffer(context.allocator, &buf_info, &alloc_info, &out_buffer, &out_alloc, &result_info) != VK_SUCCESS) {
        return false;
    }

    if (out_mapped) {
        *out_mapped = result_info.pMappedData;
    }
    return true;
}

bool initialize() {
    auto& context = graphics::internal::context;

    generateCubeGeometry();

    VkDeviceSize vb_size = g_cubeVertices.size() * sizeof(Vertex);
    void* vb_mapped = nullptr;
    if (!createBuffer(vb_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                      vertex_buffer, vertex_buffer_allocation, &vb_mapped)) {
        return false;
    }
    std::memcpy(vb_mapped, g_cubeVertices.data(), vb_size);

    VkDeviceSize ib_size = g_cubeIndices.size() * sizeof(uint32_t);
    void* ib_mapped = nullptr;
    if (!createBuffer(ib_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                      index_buffer, index_buffer_allocation, &ib_mapped)) {
        return false;
    }
    std::memcpy(ib_mapped, g_cubeIndices.data(), ib_size);

    if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                      scene_ub, scene_ub_alloc, reinterpret_cast<void**>(&scene_ub_mapped))) {
        return false;
    }

    if (!createBuffer(sizeof(PointLightGPU) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                      point_lights_ssbo, point_lights_ssbo_alloc, reinterpret_cast<void**>(&point_lights_ssbo_mapped))) {
        return false;
    }

    if (!createBuffer(sizeof(SpotLightGPU) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                      spot_lights_ssbo, spot_lights_ssbo_alloc, reinterpret_cast<void**>(&spot_lights_ssbo_mapped))) {
        return false;
    }

    for (uint32_t i = 0; i < MAX_MODEL_SLOTS; ++i) {
        if (!createBuffer(sizeof(ModelUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                          VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                          model_ub[i], model_ub_alloc[i], reinterpret_cast<void**>(&model_ub_mapped[i]))) {
            return false;
        }
    }

    const VkDescriptorSetLayoutBinding scene_bindings[] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        }
    };

    VkDescriptorSetLayoutCreateInfo scene_layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = scene_bindings,
    };
    if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr, &scene_set_layout) != VK_SUCCESS) {
        return false;
    }

    const VkDescriptorSetLayoutBinding model_binding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    VkDescriptorSetLayoutCreateInfo model_layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &model_binding,
    };
    if (vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr, &model_set_layout) != VK_SUCCESS) {
        return false;
    }

    const VkDescriptorPoolSize pool_sizes[] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 + MAX_MODEL_SLOTS },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 }
    };

    VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1 + MAX_MODEL_SLOTS,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetAllocateInfo scene_alloc_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &scene_set_layout,
    };
    if (vkAllocateDescriptorSets(context.device, &scene_alloc_info, &scene_descriptor_set) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorBufferInfo scene_ub_info{ scene_ub, 0, sizeof(SceneUniforms) };
    VkDescriptorBufferInfo point_ssbo_info{ point_lights_ssbo, 0, sizeof(PointLightGPU) * MAX_LIGHTS };
    VkDescriptorBufferInfo spot_ssbo_info{ spot_lights_ssbo, 0, sizeof(SpotLightGPU) * MAX_LIGHTS };

    const VkWriteDescriptorSet scene_writes[] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &scene_ub_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &point_ssbo_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 2,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &spot_ssbo_info,
        }
    };
    vkUpdateDescriptorSets(context.device, 3, scene_writes, 0, nullptr);

    std::vector<VkDescriptorSetLayout> model_layouts(MAX_MODEL_SLOTS, model_set_layout);
    VkDescriptorSetAllocateInfo model_alloc_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = MAX_MODEL_SLOTS,
        .pSetLayouts = model_layouts.data(),
    };
    if (vkAllocateDescriptorSets(context.device, &model_alloc_info, model_descriptor_sets) != VK_SUCCESS) {
        return false;
    }

    for (uint32_t i = 0; i < MAX_MODEL_SLOTS; ++i) {
        VkDescriptorBufferInfo m_info{ model_ub[i], 0, sizeof(ModelUniform) };
        VkWriteDescriptorSet m_write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = model_descriptor_sets[i],
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &m_info,
        };
        vkUpdateDescriptorSets(context.device, 1, &m_write, 0, nullptr);
    }

    VkDescriptorSetLayout set_layouts[2] = { scene_set_layout, model_set_layout };
    VkPipelineLayoutCreateInfo pl_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = set_layouts,
    };
    if (vkCreatePipelineLayout(context.device, &pl_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
        return false;
    }

    VkShaderModule vert_module = loadShaderModule("shaders/shader.vert.spv");
    VkShaderModule frag_module = loadShaderModule("shaders/shader.frag.spv");
    if (!vert_module || !frag_module) {
        std::cerr << "Shaders not found! Ensure compile_shader() is active in CMakeLists.txt and run from project root.\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo shader_stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vert_module,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = frag_module,
            .pName = "main",
        }
    };

    const VkVertexInputBindingDescription vertex_binding{
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    const VkVertexInputAttributeDescription vertex_attributes[2] = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, position),
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, normal),
        }
    };

    VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vertex_binding,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vertex_attributes,
    };

    VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };

    VkPipelineViewportStateCreateInfo viewport_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    VkPipelineRasterizationStateCreateInfo rasterizer{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE, // Отключаем отсечение, чтобы гарантированно видеть все грани при любых трансформациях
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };

    VkPipelineMultisampleStateCreateInfo multisampling{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    VkPipelineDepthStencilStateCreateInfo depth_stencil{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    VkPipelineColorBlendAttachmentState blend_attachment{
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };

    VkPipelineColorBlendStateCreateInfo color_blending{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blend_attachment,
    };

    const VkDynamicState dynamic_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dynamic_states,
    };

    VkGraphicsPipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = shader_stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterizer,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_state,
        .layout = pipeline_layout,
        .renderPass = context.render_pass,
        .subpass = 0,
    };

    bool ok = (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) == VK_SUCCESS);

    vkDestroyShaderModule(context.device, vert_module, nullptr);
    vkDestroyShaderModule(context.device, frag_module, nullptr);

    return ok;
}


void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);

    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

    for (uint32_t i = 0; i < MAX_MODEL_SLOTS; ++i) {
        vmaDestroyBuffer(context.allocator, model_ub[i], model_ub_alloc[i]);
    }

    vmaDestroyBuffer(context.allocator, spot_lights_ssbo, spot_lights_ssbo_alloc);
    vmaDestroyBuffer(context.allocator, point_lights_ssbo, point_lights_ssbo_alloc);
    vmaDestroyBuffer(context.allocator, scene_ub, scene_ub_alloc);

    vmaDestroyBuffer(context.allocator, index_buffer, index_buffer_allocation);
    vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_buffer_allocation);
}


void update(double time) {
    static double last_time = 0.0;
    double dt = (last_time == 0.0) ? 0.016 : (time - last_time);
    last_time = time;
    if (dt > 0.1 || dt < 0.0) dt = 0.016;

    ImGui::Begin("Lab 2");

    if (ImGui::CollapsingHeader("1. Camera Controls", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Camera Position", &g_appState.cam_pos.x, 0.05f);
        ImGui::SliderFloat("Yaw (Left/Right)", &g_appState.cam_yaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch (Up/Down)", &g_appState.cam_pitch, -89.0f, 89.0f);
        ImGui::SliderFloat("Field of View (FOV)", &g_appState.cam_fov, 20.0f, 110.0f);
        ImGui::RadioButton("Perspective", reinterpret_cast<int*>(&g_appState.is_perspective), 1);
        ImGui::SameLine();
        ImGui::RadioButton("Orthographic", reinterpret_cast<int*>(&g_appState.is_perspective), 0);
    }

    if (ImGui::CollapsingHeader("2. Ambient & Directional Light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient Light", &g_appState.ambient_light.x);
        ImGui::Separator();
        ImGui::DragFloat3("Dir Light Direction", &g_appState.dir_light_direction.x, 0.02f, -1.0f, 1.0f);
        ImGui::ColorEdit3("Dir Light Color", &g_appState.dir_light_color.x);
        ImGui::SliderFloat("Dir Light Intensity", &g_appState.dir_light_intensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("3. Point Lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("+ Add Point Light") && g_appState.point_lights.size() < MAX_LIGHTS) {
            g_appState.point_lights.push_back({glm::vec3(0.0f, 1.8f, 0.0f), glm::vec3(1.0f, 0.8f, 0.2f), 3.0f});
        }
        ImGui::SameLine();
        ImGui::Text("Count: %zu", g_appState.point_lights.size());

        int remove_idx = -1;
        for (size_t i = 0; i < g_appState.point_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            ImGui::Separator();
            ImGui::Text("Point Light #%zu", i + 1);
            ImGui::SameLine();
            if (ImGui::SmallButton("Delete")) {
                remove_idx = static_cast<int>(i);
            }
            ImGui::DragFloat3("Position", &g_appState.point_lights[i].position.x, 0.05f);
            ImGui::ColorEdit3("Color", &g_appState.point_lights[i].color.x);
            ImGui::SliderFloat("Intensity", &g_appState.point_lights[i].intensity, 0.0f, 25.0f);
            ImGui::PopID();
        }
        if (remove_idx >= 0) {
            g_appState.point_lights.erase(g_appState.point_lights.begin() + remove_idx);
        }
    }

    if (ImGui::CollapsingHeader("4. Spot Lights SSBO", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("+ Add Spot Light") && g_appState.spot_lights.size() < MAX_LIGHTS) {
            g_appState.spot_lights.push_back({glm::vec3(0.0f, 3.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(0.3f, 0.8f, 1.0f), 8.0f, 12.0f, 22.0f});
        }
        ImGui::SameLine();
        ImGui::Text("Count: %zu", g_appState.spot_lights.size());

        int remove_spot_idx = -1;
        for (size_t i = 0; i < g_appState.spot_lights.size(); ++i) {
            ImGui::PushID(1000 + static_cast<int>(i));
            ImGui::Separator();
            ImGui::Text("Spot Light #%zu", i + 1);
            ImGui::SameLine();
            if (ImGui::SmallButton("Delete")) {
                remove_spot_idx = static_cast<int>(i);
            }
            ImGui::DragFloat3("Position", &g_appState.spot_lights[i].position.x, 0.05f);
            ImGui::DragFloat3("Direction", &g_appState.spot_lights[i].direction.x, 0.02f, -1.0f, 1.0f);
            ImGui::ColorEdit3("Color", &g_appState.spot_lights[i].color.x);
            ImGui::SliderFloat("Intensity", &g_appState.spot_lights[i].intensity, 0.0f, 30.0f);
            ImGui::SliderFloat("Inner Angle (deg)", &g_appState.spot_lights[i].inner_angle_deg, 1.0f, 60.0f);
            
            if (g_appState.spot_lights[i].outer_angle_deg < g_appState.spot_lights[i].inner_angle_deg) {
                g_appState.spot_lights[i].outer_angle_deg = g_appState.spot_lights[i].inner_angle_deg + 1.0f;
            }
            ImGui::SliderFloat("Outer Angle (deg)", &g_appState.spot_lights[i].outer_angle_deg,
                               g_appState.spot_lights[i].inner_angle_deg, 80.0f);
            ImGui::PopID();
        }
        if (remove_spot_idx >= 0) {
            g_appState.spot_lights.erase(g_appState.spot_lights.begin() + remove_spot_idx);
        }
    }

    if (ImGui::CollapsingHeader("5. Light Source Markers", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Show Light Source Cubes", &g_appState.show_light_markers);
        ImGui::SliderFloat("Marker Cube Size", &g_appState.marker_scale, 0.05f, 0.5f);
    }

    if (ImGui::CollapsingHeader("6. Models, Materials (Blinn-Phong) & Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(g_appState.is_animating ? "Pause Animation" : "Start Orbit Animation")) {
            g_appState.is_animating = !g_appState.is_animating;
        }
        ImGui::SliderFloat("Orbit Speed", &g_appState.anim_speed, 0.1f, 4.0f);
        ImGui::SliderFloat("Orbit Radius", &g_appState.anim_radius, 0.5f, 4.0f);

        ImGui::Separator();
        ImGui::Text("Cube 1");
        ImGui::DragFloat3("Pos 1", &g_appState.cube1.position.x, 0.05f);
        ImGui::DragFloat3("Rot 1", &g_appState.cube1.rotation.x, 1.0f);
        ImGui::DragFloat3("Scale 1", &g_appState.cube1.scale.x, 0.05f, 0.1f, 5.0f);
        ImGui::ColorEdit3("Albedo 1", &g_appState.cube1.albedo.x);
        ImGui::ColorEdit3("Specular 1", &g_appState.cube1.specular.x);
        ImGui::SliderFloat("Shininess (Alpha) 1", &g_appState.cube1.shininess, 1.0f, 256.0f);

        ImGui::Separator();
        ImGui::Text("Cube 2");
        ImGui::DragFloat3("Pos 2", &g_appState.cube2.position.x, 0.05f);
        ImGui::DragFloat3("Rot 2", &g_appState.cube2.rotation.x, 1.0f);
        ImGui::DragFloat3("Scale 2", &g_appState.cube2.scale.x, 0.05f, 0.1f, 5.0f);
        ImGui::ColorEdit3("Albedo 2", &g_appState.cube2.albedo.x);
        ImGui::ColorEdit3("Specular 2", &g_appState.cube2.specular.x);
        ImGui::SliderFloat("Shininess (Alpha) 2", &g_appState.cube2.shininess, 1.0f, 256.0f);

        ImGui::Separator();
        ImGui::Text("Floor Material");
        ImGui::ColorEdit3("Floor Albedo", &g_appState.floor_plane.albedo.x);
        ImGui::ColorEdit3("Floor Specular", &g_appState.floor_plane.specular.x);
        ImGui::SliderFloat("Floor Shininess", &g_appState.floor_plane.shininess, 1.0f, 256.0f);
    }

    ImGui::End();

    if (g_appState.is_animating) {
        g_appState.anim_time += static_cast<float>(dt) * g_appState.anim_speed;
    }

    glm::vec3 cam_front;
    cam_front.x = std::cos(glm::radians(g_appState.cam_yaw)) * std::cos(glm::radians(g_appState.cam_pitch));
    cam_front.y = std::sin(glm::radians(g_appState.cam_pitch));
    cam_front.z = std::sin(glm::radians(g_appState.cam_yaw)) * std::cos(glm::radians(g_appState.cam_pitch));
    cam_front = glm::normalize(cam_front);

    glm::mat4 view = glm::lookAt(g_appState.cam_pos, g_appState.cam_pos + cam_front, glm::vec3(0.0f, 1.0f, 0.0f));

    auto& context = graphics::internal::context;
    float width = static_cast<float>(context.swapchain_extent.width);
    float height = static_cast<float>(context.swapchain_extent.height);
    float aspect = (height > 0.0f) ? (width / height) : 1.0f;

    glm::mat4 proj;
    if (g_appState.is_perspective) {
        proj = glm::perspective(glm::radians(g_appState.cam_fov), aspect, 0.1f, 100.0f);
    } else {
        float ortho_size = 4.0f;
        proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect, -ortho_size, ortho_size, 0.1f, 100.0f);
    }
    proj[1][1] *= -1.0f;

    if (scene_ub_mapped) {
        scene_ub_mapped->view_projection = proj * view;
        scene_ub_mapped->camera_position = g_appState.cam_pos;
        scene_ub_mapped->directional_light_direction = g_appState.dir_light_direction;
        scene_ub_mapped->directional_light_color = g_appState.dir_light_color * g_appState.dir_light_intensity;
        scene_ub_mapped->ambient_light = g_appState.ambient_light;
        scene_ub_mapped->point_light_count = static_cast<uint32_t>(g_appState.point_lights.size());
        scene_ub_mapped->spot_light_count = static_cast<uint32_t>(g_appState.spot_lights.size());
    }

    if (point_lights_ssbo_mapped) {
        for (size_t i = 0; i < g_appState.point_lights.size() && i < MAX_LIGHTS; ++i) {
            point_lights_ssbo_mapped[i].position = g_appState.point_lights[i].position;
            point_lights_ssbo_mapped[i].color = g_appState.point_lights[i].color;
            point_lights_ssbo_mapped[i].intensity = g_appState.point_lights[i].intensity;
        }
    }

    if (spot_lights_ssbo_mapped) {
        for (size_t i = 0; i < g_appState.spot_lights.size() && i < MAX_LIGHTS; ++i) {
            spot_lights_ssbo_mapped[i].position = g_appState.spot_lights[i].position;
            spot_lights_ssbo_mapped[i].direction = g_appState.spot_lights[i].direction;
            spot_lights_ssbo_mapped[i].color = g_appState.spot_lights[i].color;
            spot_lights_ssbo_mapped[i].intensity = g_appState.spot_lights[i].intensity;
            spot_lights_ssbo_mapped[i].inner_cutoff = std::cos(glm::radians(g_appState.spot_lights[i].inner_angle_deg));
            spot_lights_ssbo_mapped[i].outer_cutoff = std::cos(glm::radians(g_appState.spot_lights[i].outer_angle_deg));
        }
    }

    {
        glm::mat4 m1(1.0f);
        glm::vec3 pos1 = g_appState.cube1.position;
        if (g_appState.is_animating) {
            pos1.x += g_appState.anim_radius * std::cos(g_appState.anim_time);
            pos1.z += g_appState.anim_radius * std::sin(g_appState.anim_time);
        }
        m1 = glm::translate(m1, pos1);
        m1 = glm::rotate(m1, glm::radians(g_appState.cube1.rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
        float extra_rot1 = g_appState.is_animating ? g_appState.anim_time * 45.0f : 0.0f;
        m1 = glm::rotate(m1, glm::radians(g_appState.cube1.rotation.y + extra_rot1), glm::vec3(0.0f, 1.0f, 0.0f));
        m1 = glm::rotate(m1, glm::radians(g_appState.cube1.rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
        m1 = glm::scale(m1, g_appState.cube1.scale);

        model_ub_mapped[0]->model = m1;
        model_ub_mapped[0]->albedo = g_appState.cube1.albedo;
        model_ub_mapped[0]->is_light_marker = 0.0f;
        model_ub_mapped[0]->specular = g_appState.cube1.specular;
        model_ub_mapped[0]->alpha = g_appState.cube1.shininess;
    }

    {
        glm::mat4 m2(1.0f);
        glm::vec3 pos2 = g_appState.cube2.position;
        if (g_appState.is_animating) {
            pos2.x -= g_appState.anim_radius * std::cos(g_appState.anim_time);
            pos2.z -= g_appState.anim_radius * std::sin(g_appState.anim_time);
        }
        m2 = glm::translate(m2, pos2);
        m2 = glm::rotate(m2, glm::radians(g_appState.cube2.rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
        float extra_rot2 = g_appState.is_animating ? -g_appState.anim_time * 60.0f : 0.0f;
        m2 = glm::rotate(m2, glm::radians(g_appState.cube2.rotation.y + extra_rot2), glm::vec3(0.0f, 1.0f, 0.0f));
        m2 = glm::rotate(m2, glm::radians(g_appState.cube2.rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
        m2 = glm::scale(m2, g_appState.cube2.scale);

        model_ub_mapped[1]->model = m2;
        model_ub_mapped[1]->albedo = g_appState.cube2.albedo;
        model_ub_mapped[1]->is_light_marker = 0.0f;
        model_ub_mapped[1]->specular = g_appState.cube2.specular;
        model_ub_mapped[1]->alpha = g_appState.cube2.shininess;
    }

    {
        glm::mat4 m_floor(1.0f);
        m_floor = glm::translate(m_floor, g_appState.floor_plane.position);
        m_floor = glm::scale(m_floor, g_appState.floor_plane.scale);

        model_ub_mapped[2]->model = m_floor;
        model_ub_mapped[2]->albedo = g_appState.floor_plane.albedo;
        model_ub_mapped[2]->is_light_marker = 0.0f;
        model_ub_mapped[2]->specular = g_appState.floor_plane.specular;
        model_ub_mapped[2]->alpha = g_appState.floor_plane.shininess;
    }

    uint32_t slot = BASE_MODEL_COUNT;
    for (size_t i = 0; i < g_appState.point_lights.size() && slot < MAX_MODEL_SLOTS; ++i, ++slot) {
        glm::mat4 m_marker = glm::translate(glm::mat4(1.0f), g_appState.point_lights[i].position);
        m_marker = glm::scale(m_marker, glm::vec3(g_appState.marker_scale));

        model_ub_mapped[slot]->model = m_marker;
        model_ub_mapped[slot]->albedo = g_appState.point_lights[i].color;
        model_ub_mapped[slot]->is_light_marker = 1.0f;
        model_ub_mapped[slot]->specular = glm::vec3(0.0f);
        model_ub_mapped[slot]->alpha = 1.0f;
    }

    for (size_t i = 0; i < g_appState.spot_lights.size() && slot < MAX_MODEL_SLOTS; ++i, ++slot) {
        glm::mat4 m_marker = glm::translate(glm::mat4(1.0f), g_appState.spot_lights[i].position);
        m_marker = glm::scale(m_marker, glm::vec3(g_appState.marker_scale * 1.2f));

        model_ub_mapped[slot]->model = m_marker;
        model_ub_mapped[slot]->albedo = g_appState.spot_lights[i].color;
        model_ub_mapped[slot]->is_light_marker = 1.0f;
        model_ub_mapped[slot]->specular = glm::vec3(0.0f);
        model_ub_mapped[slot]->alpha = 1.0f;
    }
}

void render(const graphics::internal::FrameData& fd) {
    if (pipeline == VK_NULL_HANDLE) return;

    auto& context = graphics::internal::context;

    vkResetCommandBuffer(fd.command_buffer, 0);
    const VkCommandBufferBeginInfo cmd_begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(fd.command_buffer, &cmd_begin);

    const VkClearValue clear_values[2] = {
        { .color = { .float32 = { 0.07f, 0.07f, 0.09f, 1.0f } } },
        { .depthStencil = { 1.0f, 0 } },
    };
    const VkRenderPassBeginInfo rp_begin{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = { .extent = context.swapchain_extent },
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };
    vkCmdBeginRenderPass(fd.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

    const VkViewport viewport{
        .x = 0.0f, .y = 0.0f,
        .width = static_cast<float>(context.swapchain_extent.width),
        .height = static_cast<float>(context.swapchain_extent.height),
        .minDepth = 0.0f, .maxDepth = 1.0f,
    };
    const VkRect2D scissor{ .extent = context.swapchain_extent };

    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);

    uint32_t index_count = static_cast<uint32_t>(g_cubeIndices.size());

    uint32_t total_draws = BASE_MODEL_COUNT;
    if (g_appState.show_light_markers) {
        total_draws += static_cast<uint32_t>(g_appState.point_lights.size() + g_appState.spot_lights.size());
        total_draws = std::min(total_draws, MAX_MODEL_SLOTS);
    }

    for (uint32_t i = 0; i < total_draws; ++i) {
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipeline_layout, 1, 1, &model_descriptor_sets[i], 0, nullptr);
        vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
    }

    if (ImGui::GetDrawData()) {
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), fd.command_buffer);
    }

    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application