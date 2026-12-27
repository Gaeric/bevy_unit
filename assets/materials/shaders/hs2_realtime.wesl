// One fitted mesh. The base atlas also supplies alpha to standard shadow maps.
import super::hs2_visibility::visibility as bundle_visibility;
import bevy_pbr::render::{
    clustered_forward as clustering,
    forward_io::{FragmentOutput, VertexOutput},
    mesh_view_bindings as scene,
    mesh_view_types as types,
    pbr_bindings::{base_color_sampler, base_color_texture},
    pbr_lighting as lighting,
    shadows::get_cascade_index,
    view_transformations::position_world_to_view,
};
@if(ENVIRONMENT_MAP)
import bevy_pbr::light_probe::environment_map::compute_radiances;

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var detail_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var repeat_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var transfer_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var transfer_sampler: sampler;

struct Bundle {
    n: vec3<f32>,
    t: vec3<f32>,
    color: vec3<f32>,
    dye: vec3<f32>,
    depth: f32,
    tilt: f32,
    gloss: f32,
}

fn response(f: Bundle, v: vec3<f32>, l: vec3<f32>, visibility: f32) -> vec3<f32> {
    let nl = dot(f.n, l);
    let sl = dot(f.t, l);
    let cross_section = sqrt(saturate(1.0 - sl * sl));
    // Local attenuation and forward scatter. No volume march or light-space
    // depth layers. The ordinary shadow map supplies inter-object occlusion.
    let lut = textureSampleLevel(transfer_tex, transfer_sampler, vec2<f32>(0.5 + 0.5 * nl, f.depth), 0.0).rg;
    let wrap = saturate(0.66 * nl + 0.34);
    let light = (0.1 + 0.90 * visibility) * (0.23 + 0.77 * wrap);
    let direct = f.color * (0.165 + 0.125 * cross_section);
    // sin(theta) approximation close to the reflection cone. Oppositely
    // shifted narrow and broad lobes model R and tinted internal reflection.
    let angle = 0.5 * (sl + dot(f.t, v));
    let r = angle + 2.0 * f.tilt;
    let trt = angle - 3.0 * f.tilt;
    let specular = f.gloss * cross_section * (
        vec3<f32>(0.045 * exp2(-212.0 * r * r)) + f.dye * (0.055 * exp2(-72.0 * trt * trt)));
    let forward = saturate(-dot(l, v));
    let through = (1.0 - f.depth) * lut.x * 0.18 * forward * forward;
    let wide = lut.y * 0.013 * (0.2 + 0.8 * forward);
    let tint = mix(f.dye, 3.5 * f.color, forward);
    return light * lut.x * (direct + specular) + tint * cross_section * (through + wide);
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let p = in.world_position.xyz;
    let v = normalize(scene::view.world_position - p);
    // Thin contour strips have zero shadow alpha. They would project isolated
    // full-sized texels on the scalp. W above two restores camera coverage.
    let wisp = in.world_tangent.w > 2.0;
    let gain = in.world_tangent.w - select(0.0, 2.0, wisp);
    let atlas = textureSample(base_color_texture, base_color_sampler, in.uv);
    let uv = in.uv_b + vec2<f32>(0.003 * (atlas.g - 0.5), 0.0);
    let grain = textureSampleBias(detail_tex, repeat_sampler, uv, -0.4).rg - 0.5;
    let lock = in.uv.x > 0.5 && in.uv.y > 0.5 && gain > 0.0;
    let edge = select(0.0, 1.0 - smoothstep(0.0, 0.52, abs(dot(in.world_normal, v))), lock);
    let alpha = select(atlas.a * (1.0 - 0.71 * edge), 1.0, wisp);
    var coverage = saturate(alpha + grain.r * 2.6 * alpha * (1.0 - alpha));
    @if(ALPHA_TO_COVERAGE)
    coverage = saturate((coverage - 0.5) / max(fwidth(coverage), 0.99) + 0.5);
    @if(!ALPHA_TO_COVERAGE)
    coverage = step(0.5, coverage);
    if coverage < 0.01 { discard; }

    let axis = normalize(in.world_tangent.xyz);
    let side = cross(in.world_normal, axis);
    let slope = 0.88 * (atlas.g - 0.5) + 0.36 * grain.g;
    let n = normalize(in.world_normal + slope * side);
    let t = normalize(axis + side * (0.18 * slope + 0.15 * grain.g));
    let brightness = clamp(0.56 + 0.88 * atlas.r + 1.04 * grain.r, 0.23, 1.85);
    let color = select(vec3<f32>(0.014, 0.009, 0.011),
        vec3<f32>(0.080, 0.034, 0.021) * gain * brightness, gain > 0.0);
    let f = Bundle(n, t, color, sqrt(color), atlas.b * (1.0 - 0.54 * edge),
        0.043 + 0.079 * grain.g + 0.040 * (atlas.g - 0.5), max(gain * brightness, 0.0));
    let z = position_world_to_view(p).z;
    let cluster = clustering::view_fragment_cluster_index(in.position.xy, z, false);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster);
    var direct = vec3<f32>(0.0);
    for (var i = 0u; i < scene::lights.n_directional_lights; i++) {
        let light = &scene::lights.directional_lights[i];
        var visibility = 1.0;
        if ((*light).flags & types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
            visibility = bundle_visibility(i, get_cascade_index(i, z), p, in.world_normal);
        }
        direct += (*light).color.rgb * response(f, v, (*light).direction_to_light, visibility);
    }
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let light = &scene::clustered_lights.data[clustering::get_clusterable_object_id(i)];
        let delta = (*light).position_radius.xyz - p;
        let d2 = max(dot(delta, delta), 0.0001);
        let photometry = (*light).color_inverse_square_range;
        let falloff = lighting::getDistanceAttenuation(d2, photometry.w);
        direct += photometry.rgb * falloff * response(f, v, delta * inverseSqrt(d2), 1.0);
    }
    var indirect = scene::lights.ambient_color.rgb * (color + 0.018);
    @if(ENVIRONMENT_MAP) {
        let nv = saturate(dot(n, v));
        let layer = lighting::LayerLightingInput(n, reflect(-v, n), nv, 0.54, 0.2916);
        let probe = compute_radiances(layer, &ranges, p, false);
        indirect += probe.irradiance * color + probe.radiance * 0.037;
    }
    var out: FragmentOutput;
    out.color = vec4<f32>(scene::view.exposure * (direct + 0.46 * indirect), coverage);
    return out;
}
