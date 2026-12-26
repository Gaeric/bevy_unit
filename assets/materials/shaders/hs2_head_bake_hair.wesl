// Bake the HS2 hair sheets for Bevy's anisotropic dielectric material.
// Keep the original alpha as coverage. Repurpose the template's metallic
// mask for pigment and sheen variation so specular reflections stay neutral.

struct HairBakeParams {
    // rgb = hair color (linear).
    hair_color: vec4<f32>,
    // x = maximum strand roughness, y = gamma of the normal map red channel,
    // z = gamma of the normal map green channel.
    surface: vec4<f32>,
}

@group(0) @binding(0)
var hair_texture: texture_2d<f32>;
@group(0) @binding(1)
var hair_sampler: sampler;
@group(0) @binding(2)
var bump_texture: texture_2d<f32>;
@group(0) @binding(3)
var bump_sampler: sampler;
@group(0) @binding(4)
var<uniform> params: HairBakeParams;

@group(0) @binding(5)
var out_base_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6)
var out_normal: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7)
var out_metallic_roughness: texture_storage_2d<rgba8unorm, write>;

fn decode_normal(uv: vec2<f32>) -> vec3<f32> {
    let sample_rg = textureSampleLevel(bump_texture, bump_sampler, uv, 0.0).rg;
    let recentered = pow(max(sample_rg, vec2<f32>(0.0)), params.surface.yz);
    return normalize(vec3<f32>(recentered * 2.0 - 1.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn bake(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let size = vec2<u32>(textureDimensions(out_base_color));
    if any(invocation_id.xy >= size) {
        return;
    }

    let uv = (vec2<f32>(invocation_id.xy) + vec2<f32>(0.5)) / vec2<f32>(size);

    let texel = textureSampleLevel(hair_texture, hair_sampler, uv, 0.0);
    let pigment = mix(vec3<f32>(0.63, 0.60, 0.58), vec3<f32>(0.89), texel.g);
    let color = params.hair_color.rgb * pigment;

    // Decode before filtering the 2K sheet into the 1K bake. For unit vectors
    // E[|N - mean|²] = 1 - |mean|². Retain some of this subpixel spread in
    // the GGX slope width to avoid sharp highlights on unresolved fibers.
    var mean: vec3<f32>;
    if textureDimensions(bump_texture).x > size.x {
        let d = vec2<f32>(0.25) / vec2<f32>(size);
        let diagonal = vec2<f32>(d.x, -d.y);
        mean = 0.25 * (decode_normal(uv - d) + decode_normal(uv + d)
                     + decode_normal(uv - diagonal) + decode_normal(uv + diagonal));
    } else {
        mean = decode_normal(uv);
    }
    let variance = max(0.0, 1.0 - dot(mean, mean));
    let normal = normalize(mean);
    let gloss_roughness = clamp(params.surface.x - 0.075 * texel.g, 0.30, 1.0);
    let width = gloss_roughness * gloss_roughness;
    let roughness = sqrt(sqrt(min(1.0, width * width + 0.25 * variance)));

    let pixel = vec2<i32>(invocation_id.xy);
    textureStore(out_base_color, pixel, vec4<f32>(color, texel.a));
    textureStore(out_normal, pixel, vec4<f32>(normal * 0.5 + 0.5, 1.0));
    textureStore(out_metallic_roughness, pixel, vec4<f32>(1.0, roughness, 0.0, 1.0));
}
