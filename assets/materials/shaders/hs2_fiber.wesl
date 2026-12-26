// Forward shading for the HS2 hair cards. The bake supplies linear chestnut
// pigment, coverage, tangent-space normals and variance-filtered roughness.
import bevy_pbr::render::{
    clustered_forward as clustering,
    forward_io::{FragmentOutput, VertexOutput},
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
    mesh_view_bindings as scene,
    mesh_view_types as light_types,
    pbr_ambient::ambient_light,
    pbr_bindings::{base_color_sampler, base_color_texture},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_lighting as lighting,
    pbr_types::PbrInput,
    shadows,
    view_transformations::position_world_to_view,
};
@if(ENVIRONMENT_MAP)
import bevy_pbr::light_probe::environment_map::compute_radiances;

// x = hair part (0..6), y = specular, z = transmission, w = tip taper.
// Use 1 for the three scale factors. The extension uses a non-bindless group.
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> params: vec4<f32>;

struct Fiber {
    axis: vec3<f32>,
    pigment: vec3<f32>,
    sigma: f32,
    shift: f32,
    thinness: f32,
}

// Longitudinal Gaussian with integrated weight preserved as a light grows.
fn longitudinal(angle: f32, width: f32) -> f32 {
    let offset = angle / width;
    return 0.39894228 * exp(-0.5 * offset * offset) / width;
}

// Approximate the R (surface), TRT (internal reflection) and TT (through
// fiber) paths in longitudinal / azimuthal coordinates. The azimuthal
// profiles are fits for card rendering, not a full cylindrical path solver.
fn scatter(f: Fiber, V: vec3<f32>, N: vec3<f32>, L: vec3<f32>, radius: f32) -> vec3<f32> {
    let sv = clamp(dot(f.axis, V), -1.0, 1.0);
    let sl = clamp(dot(f.axis, L), -1.0, 1.0);
    let cv = sqrt(max(0.0, 1.0 - sv * sv));
    let cl = sqrt(max(0.0, 1.0 - sl * sl));
    let cos_phi = clamp((dot(V, L) - sv * sl) / max(cv * cl, 0.001), -1.0, 1.0);
    let cos_half_phi = sqrt(0.5 + 0.5 * cos_phi);
    let theta = 0.5 * (asin(sv) + asin(sl));
    let sigma = sqrt(f.sigma * f.sigma + 0.0625 * radius * radius);

    // The cuticle tilt shifts the two highlights in opposite directions.
    // F0 is for keratin at IOR 1.55. Bound grazing Fresnel on flat cards.
    let fresnel = lighting::F_Schlick(0.0465, 0.35, cos_half_phi);
    let transmission = (1.0 - fresnel) * (1.0 - fresnel);
    let r = 0.24 * cos_half_phi * fresnel * longitudinal(theta + 2.0 * f.shift, sigma);
    let trt = 0.18 * transmission * fresnel * (0.5 + 0.5 * cos_half_phi)
            * longitudinal(theta - 3.0 * f.shift, 1.7 * sigma);
    let tt = 0.11 * transmission * exp(-3.8 * (1.0 + cos_phi))
           * longitudinal(theta - f.shift, 1.4 * sigma) * (0.26 + 0.74 * f.thinness);

    // Wrap a small fraction of the diffuse term around the cylinder.
    // Attenuate reflection on the back side, leaving transmission visible.
    let nl = dot(N, L);
    let facing = smoothstep(-0.4, 0.5, nl);
    let diffuse = f.pigment * (1.0 - fresnel) * 0.31830989
                * (0.73 * saturate(nl) + 0.27 * cl * (0.3 + 0.7 * facing));
    let tint = sqrt(f.pigment);
    // Coherent bundles retain a narrower reflection across the sheet. Use
    // its mapped normal and mix with the strand response, not a second fill.
    let sum = V + L;
    let h = sum * inverseSqrt(max(dot(sum, sum), 1e-6));
    let nh = saturate(dot(N, h));
    let nv = saturate(dot(N, V));
    let alpha = 1.82 * sigma;
    let a2 = alpha * alpha;
    let d = 1.0 - (1.0 - a2) * nh * nh;
    let distribution = a2 / (3.14159265 * d * d);
    let v_smith = lighting::V_SmithGGXCorrelated(alpha, max(0.001, nv), max(0.001, nl));
    let bundle = distribution * v_smith * saturate(nl) * lighting::F_Schlick(0.0465, 1.0, saturate(dot(V,h)));
    let reflection = (vec3<f32>(mix(r, bundle, 0.32)) + trt * tint * 2.0) * facing * params.y;
    return diffuse + cl * (reflection + tt * tint * params.z);
}

fn shade(p: PbrInput, f: Fiber) -> vec3<f32> {
    let P = p.world_position.xyz;
    let view_z = position_world_to_view(P).z;
    let cluster = clustering::view_fragment_cluster_index(p.frag_coord.xy, view_z, p.is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster);
    let receives_shadow = (p.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u;
    var direct = vec3<f32>(0.0);

    for (var i = 0u; i < scene::lights.n_directional_lights; i++) {
        let light = &scene::lights.directional_lights[i];
        var visibility = 1.0;
        if receives_shadow && ((*light).flags & light_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
            visibility = shadows::fetch_directional_shadow(
                i, p.world_position, p.world_normal, view_z, p.frag_coord.xy
            ) * p.directional_shadow_factor;
        }
        let response = scatter(f, p.V, p.N, (*light).direction_to_light, 0.0);
        direct += response * (*light).color.rgb * visibility;
    }

    // Match Bevy's cluster ranges, radiometric attenuation and shadow IDs.
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_rect_light_index_offset; i++) {
        let id = clustering::get_clusterable_object_id(i);
        let light = &scene::clustered_lights.data[id];
        let delta = (*light).position_radius.xyz - P;
        let d2 = max(dot(delta, delta), 0.0001);
        let L = delta * inverseSqrt(d2);
        let photometry = (*light).color_inverse_square_range;
        var attenuation = lighting::getDistanceAttenuation(d2, photometry.w);
        let shadowed = receives_shadow && ((*light).flags & light_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u;
        if i >= ranges.first_spot_light_index_offset {
            let data = (*light).light_custom_data;
            let negative = ((*light).flags & light_types::POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE) != 0u;
            let y = select(1.0, -1.0, negative) * sqrt(max(0.0, 1.0 - dot(data.xy, data.xy)));
            let cone = saturate(dot(-L, vec3<f32>(data.x, y, data.y)) * data.z + data.w);
            attenuation *= cone * cone;
            if shadowed {
                attenuation *= shadows::fetch_spot_shadow(
                    id, p.world_position, p.world_normal, (*light).shadow_map_near_z, p.frag_coord.xy
                );
            }
        } else if shadowed {
            attenuation *= shadows::fetch_point_shadow(id, p.world_position, p.world_normal, p.frag_coord.xy);
        }
        let radius = saturate((*light).position_radius.w * inverseSqrt(d2));
        direct += scatter(f, p.V, p.N, L, radius) * photometry.rgb * attenuation;
    }

    // Bend the reflection toward a cylinder normal for the probe lookup.
    let cylinder = p.V - f.axis * dot(p.V, f.axis);
    let n = normalize(p.N + 0.72 * cylinder);
    let nv = max(dot(n, p.V), 0.001);
    let rough = p.material.perceptual_roughness;
    let f0 = vec3<f32>(0.0465);
    var indirect = ambient_light(p.world_position, n, p.V, nv, f.pigment, f0, rough, p.diffuse_occlusion);
    @if(ENVIRONMENT_MAP) {
        let layer = lighting::LayerLightingInput(n, reflect(-p.V, n), nv, rough, rough * rough);
        let probe = compute_radiances(layer, &ranges, P, false);
        let specular = lighting::EnvBRDFApprox(f0, lighting::F_AB(rough, nv));
        indirect += probe.irradiance * f.pigment * p.diffuse_occlusion * (1.0 - specular)
                  + probe.radiance * specular * p.specular_occlusion * params.y;
    }
    return scene::view.exposure * (direct + indirect);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var p = pbr_input_from_standard_material(in, is_front);
    let part = u32(params.x);
    let fringe = part == 5u;
    let tail = part == 2u || part == 6u;
    let uv = (p.material.uv_transform * vec3<f32>(in.uv, 1.0)).xy;
    let v = fract(uv.y);
    // The fringe ends near V=1. The ponytail and curls end near V=0.
    let tip = select(0.0, smoothstep(0.925, 1.0, v), fringe)
            + select(0.0, 1.0 - smoothstep(0.0, 0.12, v), tail);
    var root = select(0.0, smoothstep(0.76, 1.0, v), tail);
    @if(VERTEX_UVS_B)
    root = select(root, 1.0 - smoothstep(0.0, 0.21, in.uv_b.y), fringe);

    // Bevy has already sharpened A2C in pbr_input_from_standard_material.
    // Recover linear coverage first so tapering only sharpens the edge once.
    let raw = textureSampleLevel(base_color_texture, base_color_sampler, uv, 0.0).a;
    // Recover the smooth strand mask from the bake's roughness ramp.
    // This also attenuates unresolved fibers and is independent of hair dye.
    let strand = saturate((0.545 - p.material.perceptual_roughness) / 0.075);
    let grazing = 1.0 - smoothstep(0.0, 0.38, abs(dot(p.world_normal, p.V)));
    let taper = tip * mix(0.80, 0.12, strand)
              + select(0.0, 0.37 * grazing * (1.0 - strand), part == 1u);
    var coverage = raw * saturate(1.0 - params.w * taper);
    @if(ALPHA_TO_COVERAGE)
    coverage = saturate((coverage - p.material.alpha_cutoff) / max(fwidth(coverage), 0.12) + 0.5);
    p.material.base_color.a = coverage;
    p.material.base_color = alpha_discard(p.material.flags, p.material.alpha_cutoff, p.material.base_color);

    var out: FragmentOutput;
    if part == 3u {
        // The hair tie is a solid accessory.
        out.color = apply_pbr_lighting(p);
    } else {
        // This GLB's signed bitangent points toward decreasing V (area-
        // weighted dot with dP/dV is -0.976 on the bangs). Reverse it on
        // the fringe to orient the cuticles root-to-tip across mirrored UVs.
        let bitangent = cross(in.world_normal, in.world_tangent.xyz) * in.world_tangent.w;
        let unit_b = bitangent * inverseSqrt(max(1e-8, dot(bitangent, bitangent)));
        let axis = unit_b * select(-1.0, 1.0, tail);
        let occlusion = (1.0 - 0.34 * root) * select(1.0, 0.84, part == 4u);
        let f = Fiber(
            axis, p.material.base_color.rgb * occlusion,
            0.032 + 0.23 * p.material.perceptual_roughness * p.material.perceptual_roughness,
            mix(0.032, 0.061, strand),
            saturate(1.0 - raw + tip + 0.38 * grazing),
        );
        out.color = vec4<f32>(shade(p, f), p.material.base_color.a);
    }
    out.color = main_pass_post_lighting_processing(p, out.color);
    return out;
}
