#version 450 core

// [БАЗОВОЕ ЗАДАНИЕ]: Атрибуты позиции, нормали и текстурных координат
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 frag_pos_world;
layout(location = 1) out vec3 frag_normal_world;
layout(location = 2) out vec2 frag_uv;

// Набор дескрипторов сцены (set = 0)
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 light_view_projection;
    vec3 camera_position;
    float _pad0;
    vec3 directional_light_direction;
    float _pad1;
    vec3 directional_light_color;
    float _pad2;
    vec3 ambient_light;
    uint point_light_count;
    uint spot_light_count;
} scene_uniforms;

// [БАЗОВОЕ ЗАДАНИЕ]: Единый динамический uniform-буфер для свойств моделей (set = 0, binding = 3)
layout(std140, set = 0, binding = 3) uniform DynamicModelUniform {
    mat4 model;
    vec3 specular_color;
    float alpha; // Коэффициент блеска (shininess) по Блинну-Фонгу
    vec3 marker_color;
    float _pad;
} model_uniforms;

void main() {
    vec4 world_pos = model_uniforms.model * vec4(in_position, 1.0);
    frag_pos_world = world_pos.xyz;

    mat3 normal_matrix = transpose(inverse(mat3(model_uniforms.model)));
    frag_normal_world = normalize(normal_matrix * in_normal);

    frag_uv = in_uv;

    gl_Position = scene_uniforms.view_projection * world_pos;
}
