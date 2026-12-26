// The shader reference `example-manual-material`.
// This code demonstrates how to write shaders that are compatible with both
// bindless and non-bindless mode. See the `@if(BINDLESS)` blocks.

import bevy_pbr::render::{
    forward_io::{FragmentOutput, VertexOutput},
    mesh_bindings::mesh,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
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

// hs2_body_greybox_mini_2.glb / Torso_ / rest pose.
// p in metres, N, V, L in the same frame. Inputs & output are scene linear.
// params: blend, optical-depth scale (1 sheer, 8 smoke), shine, thread detail.
fn applyNylon(uv:vec2f, p:vec3f, n:vec3f, v:vec3f, lit:vec3f, params:vec4f)->vec3f{
    if(params.x<=0. || p.y>=1.115 || uv.x>=.505) {return lit;}
    let nv=saturate(dot(n,v));
    let L=dot(max(lit,vec3f(0.)),vec3f(.2126,.7152,.0722));
    let dense=saturate((params.y-1.)/7.);
    let tau=(.116+.09*dense)*params.y;
    let through=exp(-tau/max(.205,nv));
    let skinLit=lit*mix(vec3f(1.006,.997,1.01),vec3f(.855,.921,1.02),dense);
    let film=mix(vec3f(.009,.0075,.011)*vec3f(2.36*L),skinLit,through);
    return mix(lit,film,saturate(params.x));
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

  var out: FragmentOutput;
  out.color = apply_pbr_lighting(pbr_input);

  @if(BINDLESS)
  let params = nylon_data[body_material_ext_indices[slot].nylon];
  @else
  let params = nylon_data;

  // Undo the demo's root scale.
  let shaded = applyNylon(in.uv, in.world_position.xyz * 0.1,
      normalize(pbr_input.N), normalize(pbr_input.V), out.color.rgb, params);
  out.color = vec4f(shaded, out.color.a);
  out.color = main_pass_post_lighting_processing(pbr_input, out.color);

  return out;
}
