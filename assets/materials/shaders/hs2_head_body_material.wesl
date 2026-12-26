// The shader reference `example-manual-material`.
// This code demonstrates how to write shaders that are compatible with both
// bindless and non-bindless mode. See the `@if(BINDLESS)` blocks.

import bevy_pbr::render::{
    forward_io::{FragmentOutput, VertexOutput},
    mesh_bindings::mesh,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};
@if(ENVIRONMENT_MAP)
import bevy_pbr::{
    light_probe::environment_map::compute_radiances,
    render::{
        clustered_forward::ClusterableObjectIndexRanges,
        mesh_view_bindings::view,
        pbr_lighting::LayerLightingInput,
    },
};
import bevy_render::color_operations::{hsv_to_rgb, rgb_to_hsv};
import bevy_render::bindless::{bindless_samplers_filtering, bindless_textures_2d};

@if(BINDLESS)
import bevy_pbr::render::pbr_bindings::{material_array, material_indices};
@else
import bevy_pbr::render::pbr_bindings::material;

// Stores the indices of the bindless resources in the bindless resource arrays,
// for the `BodyMaterialExt` fields.
struct BodyMaterialExtIndices {
  main_texture: u32,
  main_sampler: u32,
  nylon: u32,
}

@if(BINDLESS) {
// The indices of the bindless resources in the bindless resource arrays, for
// the `BodyMaterialExt` fields.
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var<storage> body_material_ext_indices: array<BodyMaterialExtIndices>;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var<storage> nylon_data: array<vec4f>;
}
// In non-bindless mode, we simply use a uniform for the plain old data.
@else {
@group(constants::MATERIAL_BIND_GROUP) @binding(200) var main_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(201) var main_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(202) var<uniform> nylon_data: vec4f;
}

@if(ENVIRONMENT_MAP)
fn nylonSheen(p: vec3f, n: vec3f, v: vec3f, cos_view: f32) -> vec3f {
  // Broaden the reflection along the leg. Projecting without normalizing the
  // tangent makes the bend fade smoothly where the surface faces up.
  let up = vec3f(0.0, 1.0, 0.0);
  let along = up - n * dot(up, n);
  let bent = normalize(n + 0.75 * along * dot(v, along));
  let perceptual = 0.47;
  let layer = LayerLightingInput(bent, reflect(-v, bent), saturate(dot(bent, v)),
      perceptual, perceptual * perceptual);

  // The demo uses the camera's environment map, with no local probes.
  var ranges: ClusterableObjectIndexRanges;
  let radiance = compute_radiances(layer, &ranges, p, true).radiance;
  // A single soft band across the leg, fading out before the silhouette.
  let across = dot(cross(up, n), v);
  let band = exp(-3.5 * across * across) * smoothstep(0.1, 0.6, cos_view);
  return radiance * view.exposure * (0.085 * band);
}

// Torso_ leg islands in hs2_body_greybox_mini_2.glb, with a 10x root scale.
fn nylonCoverage(uv: vec2f, p: vec3f, strength: f32) -> f32 {
  return select(0.0, saturate(strength), p.y * 0.1 < 1.115 && uv.x < 0.505);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
  // Fetch the material slot. We'll use this in turn to fetch the bindless
  // indices from `body_material_ext_indices`.
  @if(BINDLESS)
  let slot = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;

  // Calculate the UV for the texture we're about to sample.
  @if(BINDLESS)
  let uv_transform = material_array[material_indices[slot].material].uv_transform;
  @else
  let uv_transform = material.uv_transform;

  var pbr_input = pbr_input_from_standard_material(in, is_front);
  let uv = (uv_transform * vec3(in.uv, 1.0)).xy;

  @if(BINDLESS)
  let main_color = textureSample(
      bindless_textures_2d[body_material_ext_indices[slot].main_texture],
      bindless_samplers_filtering[body_material_ext_indices[slot].main_sampler],
      uv,
    );
  @else
  let main_color = textureSample(main_texture, main_sampler, uv);

  // very simple tone mapping
  var hsv_color = rgb_to_hsv(main_color.xyz);
  hsv_color.z = sqrt(sqrt(hsv_color.z));
  let base_color = vec4(hsv_to_rgb(hsv_color), main_color.a);

  pbr_input.material.base_color = base_color;

  @if(BINDLESS)
  let params = nylon_data[body_material_ext_indices[slot].nylon];
  @else
  let params = nylon_data;

  let coverage = nylonCoverage(in.uv, in.world_position.xyz, params.x);
  // sync_nylon sends 1 for sheer and 8 for smoke.
  let optical_depth = select(0.20, 0.45, params.y == 8.0);
  let n = normalize(pbr_input.N);
  let v = normalize(pbr_input.V);
  let cos_view = saturate(dot(n, v));
  let transmission = exp(-optical_depth / max(cos_view, 0.05));

  // Soften the skin highlight under the fabric before Bevy evaluates direct
  // and indirect lighting. Dielectric F0 scales with reflectance squared.
  let scatter = coverage * (1.0 - transmission);
  pbr_input.material.reflectance *= sqrt(1.0 - scatter);
  let roughness = pbr_input.material.perceptual_roughness;
  pbr_input.material.perceptual_roughness = mix(roughness, max(roughness, 0.72), scatter);

  var out: FragmentOutput;
  out.color = apply_pbr_lighting(pbr_input);
  if coverage > 0.0 {
    var nylon = out.color.rgb * transmission;
    @if(ENVIRONMENT_MAP)
    nylon += params.z * pbr_input.specular_occlusion * nylonSheen(in.world_position.xyz, n, v, cos_view);
    out.color = vec4f(mix(out.color.rgb, nylon, coverage), out.color.a);
  }
  out.color = main_pass_post_lighting_processing(pbr_input, out.color);

  return out;
}
