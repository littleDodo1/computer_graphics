#version 450 core

layout(location = 0) in vec3 frag_pos_world;
layout(location = 1) in vec3 frag_normal_world;
layout(location = 2) in vec2 frag_uv;

layout(location = 0) out vec4 out_color;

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
    float inner_cutoff;
    vec3 color;
    float outer_cutoff;
};

// Набор 0: общие данные сцены, буферы источников света и динамический буфер модели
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

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(std140, set = 0, binding = 3) uniform DynamicModelUniform {
    mat4 model;
    vec3 specular_color;
    float alpha;
    vec3 marker_color;
    float _pad;
} model_uniforms;

layout(set = 0, binding = 4) uniform sampler2DShadow shadow_map;

// [БАЗОВОЕ ЗАДАНИЕ + ДОП. ЗАДАНИЕ №1]: Набор дескрипторов для материала (только Albedo текстура)
layout(set = 1, binding = 0) uniform sampler2D albedo_sampler;

// [ДОП. ЗАДАНИЕ №2]: Push-константы для управления нетривиальным сэмплированием
layout(push_constant) uniform PushConstants {
    float time;
    uint nontrivial_sampling; // 1 = нетривиальное сэмплирование включено, 0 = обычное
    uint is_light_marker;     // 1 = кубик-маркер источника света
    float uv_scale;           // Масштаб тайлинга текстуры
} push_constants;

vec3 evaluateBlinnPhong(vec3 N, vec3 L, vec3 V, vec3 light_color, vec3 albedo, vec3 spec_color, float shininess) {
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * albedo * light_color;

    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), max(shininess, 1.0));
    vec3 specular = spec * spec_color * light_color;

    return diffuse + specular;
}

float sunVisibility(vec3 world_pos) {
    vec4 clip = scene_uniforms.light_view_projection * vec4(world_pos, 1.0);
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        ndc.z < 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            visibility += textureLod(shadow_map, vec3(uv + vec2(x, y) * texel, ndc.z), 0.0);
        }
    }
    return visibility / 9.0;
}

void main() {
    if (push_constants.is_light_marker == 1u) {
        out_color = vec4(model_uniforms.marker_color, 1.0);
        return;
    }

    vec2 base_uv = frag_uv * push_constants.uv_scale;
    vec3 albedo_color;

    // [ДОП. ЗАДАНИЕ №2]: Нетривиальное сэмплирование, параметризованное от времени
    if (push_constants.nontrivial_sampling == 1u) {
        float t = push_constants.time;

        // 1-я выборка: волновое смещение текстурных координат во времени
        vec2 uv1 = base_uv + vec2(
            0.07 * sin(base_uv.y * 8.0 + t * 2.5),
            0.07 * cos(base_uv.x * 8.0 + t * 2.0)
        );

        // 2-я выборка того же изображения: вращение и пульсация масштаба относительно центра грани
        float angle = t * 0.7;
        mat2 rot = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
        vec2 uv2 = rot * (base_uv - vec2(0.5)) * (1.1 + 0.25 * sin(t * 1.8)) + vec2(0.5);

        // Множественное сэмплирование одной текстуры разными координатами
        vec3 sample1 = texture(albedo_sampler, uv1).rgb;
        vec3 sample2 = texture(albedo_sampler, uv2).rgb;

        // Плавная модуляция цвета от времени
        vec3 color_modulation = vec3(
            0.75 + 0.25 * sin(t * 2.0),
            0.75 + 0.25 * sin(t * 2.0 + 2.094),
            0.75 + 0.25 * sin(t * 2.0 + 4.188)
        );

        albedo_color = mix(sample1, sample2, 0.45) * color_modulation;
    } else {
        // Обычное сэмплирование текстуры альбедо
        albedo_color = texture(albedo_sampler, base_uv).rgb;
    }

    vec3 N = normalize(frag_normal_world);
    vec3 V = normalize(scene_uniforms.camera_position - frag_pos_world);

    // 1. Фоновое освещение (Ambient)
    vec3 total_light = scene_uniforms.ambient_light * albedo_color;

    // 2. Направленный свет (Directional Light)
    vec3 dir_L = normalize(-scene_uniforms.directional_light_direction);
    total_light += sunVisibility(frag_pos_world) *
                   evaluateBlinnPhong(N, dir_L, V, scene_uniforms.directional_light_color,
                                      albedo_color, model_uniforms.specular_color, model_uniforms.alpha);

    // 3. Точечные источники света (Point Lights)
    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        PointLight light = point_lights[i];
        vec3 to_light = light.position - frag_pos_world;
        float dist = max(length(to_light), 0.001);
        vec3 L = to_light / dist;
        float attenuation = light.intensity / (dist * dist);
        total_light += evaluateBlinnPhong(N, L, V, light.color * attenuation,
                                          albedo_color, model_uniforms.specular_color, model_uniforms.alpha);
    }

    // 4. Прожекторные источники света (Spot Lights)
    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        SpotLight light = spot_lights[i];
        vec3 to_light = light.position - frag_pos_world;
        float dist = max(length(to_light), 0.001);
        vec3 L = to_light / dist;

        float theta = dot(L, normalize(-light.direction));
        float epsilon = max(light.inner_cutoff - light.outer_cutoff, 0.0001);
        float spot_factor = clamp((theta - light.outer_cutoff) / epsilon, 0.0, 1.0);

        if (spot_factor > 0.0) {
            float attenuation = (light.intensity / (dist * dist)) * spot_factor;
            total_light += evaluateBlinnPhong(N, L, V, light.color * attenuation,
                                              albedo_color, model_uniforms.specular_color, model_uniforms.alpha);
        }
    }

    out_color = vec4(total_light, 1.0);
}
