// Opaque MSAA microribbons. Normals carry root-to-tip axes. Both vertices
// share the centerline; the signed half-width is measured in 0.1 mm units.
import super::hs2_depth::{optical_depth, transport};
import bevy_pbr::render::{
    clustered_forward as clustering,
    forward_io::{FragmentOutput, Vertex, VertexOutput, decompress_vertex},
    mesh_view_bindings as scene,
    mesh_view_types as types,
    pbr_ambient::ambient_light,
    pbr_lighting as lighting,
    shadows,
    view_transformations::{position_world_to_clip, position_world_to_view},
};
@if(ENVIRONMENT_MAP)
import bevy_pbr::light_probe::environment_map::compute_radiances;

@vertex
fn vertex(input: Vertex) -> VertexOutput {
    let v = decompress_vertex(input, input.instance_index);
    let axis = normalize(v.normal);
    let cross_v = cross(axis, scene::view.world_position - v.position);
    let side = cross_v * inverseSqrt(max(dot(cross_v, cross_v), 1e-12));
    let p = v.position + side * (v.uv.x * 0.001);
    var out: VertexOutput;
    out.world_position = vec4<f32>(p, 1.0);
    out.position = position_world_to_clip(p);
    out.world_normal = axis;
    out.uv = v.uv;
    out.uv_b = v.uv_b;
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = input.instance_index;
    return out;
}

fn gaussian(x: f32, width: f32) -> f32 {
    let s = x / width;
    return 0.39894228 * exp(-0.5 * s * s) / width;
}

struct Fiber {
    axis: vec3<f32>,
    pigment: vec3<f32>,
    tilt: f32,
    width: f32,
}

// Longitudinal and azimuthal approximations to the surface reflection,
// transmission and internal reflection paths of a dielectric cylinder.
fn response(f: Fiber, v: vec3<f32>, l: vec3<f32>, radius: f32, tau: f32) -> vec3<f32> {
    let sv = clamp(dot(f.axis, v), -1.0, 1.0);
    let sl = clamp(dot(f.axis, l), -1.0, 1.0);
    let cv = sqrt(max(0.0, 1.0 - sv * sv));
    let cl = sqrt(max(0.0, 1.0 - sl * sl));
    let phi = clamp((dot(v, l) - sv * sl) / max(0.001, cv * cl), -1.0, 1.0);
    let half_phi = sqrt(0.5 + 0.5 * phi);
    let theta = 0.5 * (asin(sv) + asin(sl));
    let sigma = sqrt(f.width * f.width + 0.0625 * radius * radius);
    let fresnel = lighting::F_Schlick(0.0465, 0.42, half_phi);
    let transmit = (1.0 - fresnel) * (1.0 - fresnel);
    let r = 0.175 * fresnel * half_phi * gaussian(theta + 2.0 * f.tilt, sigma);
    let trt = 0.23 * transmit * fresnel * (0.5 + 0.5 * half_phi)
        * gaussian(theta - 3.0 * f.tilt, 1.8 * sigma);
    let tt = 0.095 * transmit * exp(-3.8 * (1.0 + phi)) * gaussian(theta - f.tilt, 1.5 * sigma);
    let tint = sqrt(f.pigment);
    let diffuse = f.pigment * (0.10 + 0.17 * half_phi);
    let single = diffuse + vec3<f32>(r) + tint * (tt + 1.7 * trt);
    let ballistic = exp(-tau);
    var sum = ballistic * single;
    if transport.w < 0.0 {
        // The number of intervening fibers is Poisson with mean tau.
        // Each forward event transmits a pigment-dependent fraction a.
        // Sum the entire series, separating one encounter from 2..infinity.
        let a = clamp(0.21 + 0.96 * tint, vec3<f32>(0.0), vec3<f32>(0.84));
        let once = ballistic * tau * a;
        let many = max(exp(-tau * (1.0 - a)) - ballistic - once, vec3<f32>(0.0));
        let spread = sqrt(sigma * sigma + 0.045);
        let wide = 0.21 * fresnel * half_phi * gaussian(theta + 2.0 * f.tilt, spread);
        let back = 0.125 * tint * (0.65 + 0.35 * half_phi);
        sum += once * (diffuse + wide + back) + many * (diffuse + 1.45 * back);
    }
    return cl * sum;
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let p = in.world_position.xyz;
    let axis = normalize(in.world_normal);
    let v = normalize(scene::view.world_position - p);
    let cylinder = v - axis * dot(v, axis);
    let n = cylinder * inverseSqrt(max(dot(cylinder, cylinder), 1e-8));
    let dye = in.uv_b.x;
    let along = in.uv.y;
    let root = mix(0.55, 1.0, smoothstep(0.0, 0.36, along));
    let pigment = vec3<f32>(0.079, 0.031, 0.019) * root * mix(0.56, 1.46, dye);
    let f = Fiber(axis, pigment, mix(0.031, 0.058, fract(dye * 9.7)), mix(0.044, 0.082, dye));
    let z = position_world_to_view(p).z;
    let cluster = clustering::view_fragment_cluster_index(in.position.xy, z, false);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster);
    var direct = vec3<f32>(0.0);
    for (var i = 0u; i < scene::lights.n_directional_lights; i++) {
        let light = &scene::lights.directional_lights[i];
        var visibility = 1.0;
        if ((*light).flags & types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
            visibility = shadows::fetch_directional_shadow(i, in.world_position, n, z, in.position.xy);
        }
        if visibility > 0.0 {
            let l = (*light).direction_to_light;
            let tau = optical_depth(p, l, 1.7, 0.48);
            direct += visibility * (*light).color.rgb * response(f, v, l, 0.0, tau);
        }
    }
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let id = clustering::get_clusterable_object_id(i);
        let light = &scene::clustered_lights.data[id];
        let delta = (*light).position_radius.xyz - p;
        let d2 = max(dot(delta, delta), 0.0001);
        let l = delta * inverseSqrt(d2);
        let photometry = (*light).color_inverse_square_range;
        let attenuation = lighting::getDistanceAttenuation(d2, photometry.w);
        let radius = saturate((*light).position_radius.w * inverseSqrt(d2));
        let tau = optical_depth(p, l, min(1.7, sqrt(d2)), 0.48);
        direct += photometry.rgb * attenuation * response(f, v, l, radius, tau);
    }
    let nv = max(dot(n, v), 0.001);
    let rough = 0.52;
    let f0 = vec3<f32>(0.0465);
    var indirect = ambient_light(in.world_position, n, v, nv, pigment, f0, rough, vec3<f32>(1.0));
    @if(ENVIRONMENT_MAP) {
        let layer = lighting::LayerLightingInput(n, reflect(-v, n), nv, rough, rough * rough);
        let probe = compute_radiances(layer, &ranges, p, false);
        let specular = lighting::EnvBRDFApprox(f0, lighting::F_AB(rough, nv));
        indirect += probe.irradiance * pigment * (1.0 - specular) + probe.radiance * specular;
    }
    var out: FragmentOutput;
    out.color = vec4<f32>(scene::view.exposure * (direct + 0.38 * indirect), 1.0);
    return out;
}
