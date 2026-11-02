#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec3 frag_pos_world;
layout(location = 1) out vec3 frag_normal_world;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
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

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    float is_light_marker; 
    vec3 specular;
    float alpha;           
} model_uniforms;

void main() {
    vec4 world_pos = model_uniforms.model * vec4(in_position, 1.0);
    frag_pos_world = world_pos.xyz;

    mat3 normal_matrix = transpose(inverse(mat3(model_uniforms.model)));
    frag_normal_world = normalize(normal_matrix * in_normal);

    gl_Position = scene_uniforms.view_projection * world_pos;
}