// Bake iris pigment separately from the corneal surface response.
// The StandardMaterial evaluates reflections from the scene every frame.

struct EyeBakeParams {
    iris_color: vec4<f32>,
    iris_scale: f32,
    pupil_scale: f32,
    highlight_strength: f32,
    fiber_strength: f32,
}

@group(0) @binding(60)
var sclera_texture: texture_2d<f32>;
@group(0) @binding(61)
var sclera_sampler: sampler;
@group(0) @binding(62)
var iris_texture: texture_2d<f32>;
@group(0) @binding(63)
var iris_sampler: sampler;
@group(0) @binding(64)
var highlight_texture: texture_2d<f32>;
@group(0) @binding(65)
var highlight_sampler: sampler;
@group(0) @binding(66)
var pupil_texture: texture_2d<f32>;
@group(0) @binding(67)
var pupil_sampler: sampler;

@group(0) @binding(68)
var out_base_color: texture_storage_2d<rgba16float, write>;

@group(0) @binding(69)
var<uniform> params: EyeBakeParams;

@group(0) @binding(70)
var out_normal: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(71)
var out_metallic_roughness: texture_storage_2d<rgba8unorm, write>;

// Interpolate noise around a complete turn, wrapping both ends of the
// lattice to avoid a seam at atan2's branch cut.
fn fiber_noise(turn: f32, count: f32) -> f32 {
    let x = fract(turn) * count;
    let cells = (floor(x) + vec2<f32>(0.0, 1.0)) % vec2<f32>(count);
    let hash = fract((cells * 0.1031 + 0.17) * (cells + 33.33));
    return mix(hash.x, hash.y, smoothstep(0.0, 1.0, fract(x))) * 2.0 - 1.0;
}

fn iris_fibers(offset: vec2<f32>) -> f32 {
    let r = length(offset);
    // Limit the finest fibers to radii with enough texels around a turn.
    if r < 0.06 || r > 0.25 {
        return 1.0;
    }
    let turn = atan2(offset.y, offset.x) / 6.2831853;
    let drift = 0.006 * sin(36.0 * r + 2.0 * fiber_noise(turn, 17.0));
    let coarse = fiber_noise(turn + drift, 49.0);
    let fine = fiber_noise(turn - 0.5 * drift, 137.0);
    let fibers = 0.6 * coarse + 0.4 * fine * smoothstep(0.09, 0.14, r);
    let fade = smoothstep(0.06, 0.11, r) * (1.0 - smoothstep(0.21, 0.25, r));
    return 1.0 + saturate(params.fiber_strength) * fade * fibers;
}

@compute @workgroup_size(8, 8, 1)
fn bake(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let out_size = vec2<f32>(textureDimensions(out_base_color));
    let location = vec2<i32>(i32(invocation_id.x), i32(invocation_id.y));

    let uv = (vec2<f32>(invocation_id.xy) + vec2(0.5)) / out_size;

    let offset = (uv - 0.5) * params.iris_scale;
    let iris_uv = saturate(offset + 0.5);
    let pupil_uv = offset * params.pupil_scale + 0.5;
    let sclera = textureSampleLevel(sclera_texture, sclera_sampler, uv, 0.0).rgb;
    let iris = textureSampleLevel(iris_texture, iris_sampler, iris_uv, 0.0);
    var pupil = 0.0;
    if all(pupil_uv >= vec2<f32>(0.0)) && all(pupil_uv <= vec2<f32>(1.0)) {
        pupil = textureSampleLevel(pupil_texture, pupil_sampler, pupil_uv, 0.0).a;
    }

    // R carries the authored iris gradient and dark limbal ring, B its
    // coverage. Compress the contrast while preserving the artist's design.
    let pigment = params.iris_color.rgb * sqrt(iris.r) * iris_fibers(offset);
    let iris_color = mix(pigment, vec3<f32>(0.002), pupil);
    var albedo = mix(sclera * 0.84, iris_color, iris.b);
    if params.highlight_strength > 0.0 {
        let paint = textureSampleLevel(highlight_texture, highlight_sampler, iris_uv, 0.0);
        albedo += paint.rgb * params.highlight_strength;
    }
    textureStore(out_base_color, location, vec4<f32>(saturate(albedo), 1.0));

    // Increase the curvature of the spherical mesh over the cornea. The
    // radial slope and its derivative vanish together on the sclera.
    // The exported Eyes_ bitangent points towards decreasing V.
    let radius = length(offset);
    let cap = saturate(1.0 - dot(offset, offset) / (0.34 * 0.34));
    let slope = vec2<f32>(offset.x, -offset.y) * (1.1 * cap * cap);
    let normal = normalize(vec3<f32>(slope, 1.0));
    let roughness = mix(0.16, 0.29, smoothstep(0.22, 0.31, radius));
    textureStore(out_normal, location, vec4<f32>(normal * 0.5 + 0.5, 1.0));
    textureStore(out_metallic_roughness, location, vec4<f32>(1.0, roughness, 0.0, 1.0));
}
