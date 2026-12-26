// Only R is authored coverage. G/B contain DXT1 artifacts, not pigmentation.
// White RGB lets StandardMaterial tint both opaque and fading tips equally.

@group(0) @binding(60)
var eyelash_texture: texture_2d<f32>;
@group(0) @binding(61)
var eyelash_sampler: sampler;

@group(0) @binding(62)
var output: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn bake(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let size = textureDimensions(output);
    if any(invocation_id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(invocation_id.xy) + vec2<f32>(0.5)) / vec2<f32>(size);
    let coverage = textureSampleLevel(eyelash_texture, eyelash_sampler, uv, 0.0).r;
    textureStore(output, vec2<i32>(invocation_id.xy), vec4<f32>(1.0, 1.0, 1.0, coverage));
}
