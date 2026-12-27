// A single hardware PCF lookup for diffusion taps and fitted bundles.
import bevy_pbr::render::{
    mesh_view_bindings::lights,
    shadows::world_to_directional_light_local,
    shadow_sampling::sample_shadow_map_hardware,
};

fn visibility(id: u32, cascade: u32, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let light = &lights.directional_lights[id];
    if (cascade >= (*light).num_cascades) {
        return 1.0;
    }
    let bias = (*light).cascades[cascade].texel_size * (*light).shadow_normal_bias;
    let pc = p + bias * n + (*light).shadow_depth_bias * (*light).direction_to_light;
    let uvz = world_to_directional_light_local(id, cascade, vec4<f32>(pc, 1.0));
    if (uvz.w == 0.0) {
        return 1.0;
    }
    return sample_shadow_map_hardware(uvz.xy, uvz.z, i32((*light).depth_texture_base_index + cascade));
}
