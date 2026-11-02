#version 450 core

layout(location = 0) in vec3 frag_pos_world;
layout(location = 1) in vec3 frag_normal_world;

layout(location = 0) out vec4 out_color;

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

struct PointLight {
    vec3 position;
    float intensity;
    vec3 color;
    float _pad;
};

struct SpotLight {
    vec3 position;
    float intensity;
    vec3 direction;
    float inner_cutoff; // косинус внутреннего угла
    vec3 color;
    float outer_cutoff; // косинус внешнего угла
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    float is_light_marker;
    vec3 specular;
    float alpha;
} model_uniforms;

vec3 evaluateBlinnPhong(vec3 N, vec3 L, vec3 V, vec3 light_color) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }

    vec3 diffuse = model_uniforms.albedo * NdotL;

    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    vec3 spec = model_uniforms.specular * pow(NdotH, max(model_uniforms.alpha, 1.0));

    return (diffuse + spec) * light_color;
}

void main() {
    if (model_uniforms.is_light_marker > 0.5) {
        out_color = vec4(model_uniforms.albedo, 1.0);
        return;
    }

    vec3 N = normalize(frag_normal_world);
    vec3 V = normalize(scene_uniforms.camera_position - frag_pos_world);

    vec3 total_light = scene_uniforms.ambient_light * model_uniforms.albedo;

    vec3 dir_L = normalize(-scene_uniforms.directional_light_direction);
    total_light += evaluateBlinnPhong(N, dir_L, V, scene_uniforms.directional_light_color);

    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        PointLight pl = point_lights[i];
        vec3 to_light = pl.position - frag_pos_world;
        float dist = max(length(to_light), 0.001);
        vec3 L = to_light / dist;

        float attenuation = pl.intensity / (dist * dist);
        total_light += evaluateBlinnPhong(N, L, V, pl.color * attenuation);
    }

    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        SpotLight sl = spot_lights[i];
        vec3 to_light = sl.position - frag_pos_world;
        float dist = max(length(to_light), 0.001);
        vec3 L = to_light / dist;

        float attenuation = sl.intensity / (dist * dist);

        float theta = dot(L, normalize(-sl.direction));
        float epsilon = max(sl.inner_cutoff - sl.outer_cutoff, 0.0001);
        float spot_factor = clamp((theta - sl.outer_cutoff) / epsilon, 0.0, 1.0);

        if (spot_factor > 0.0) {
            total_light += evaluateBlinnPhong(N, L, V, sl.color * (attenuation * spot_factor));
        }
    }

    out_color = vec4(total_light, 1.0);
}