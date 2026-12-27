// Forward skin diffusion. Integrate incident light in millimetres on a
// curved patch rather than filtering final pixels or blurring specular.
import super::hs2_depth::{optical_depth, transport};
import bevy_pbr::render::{
    clustered_forward as clustering,
    forward_io::{FragmentOutput, VertexOutput},
    mesh_view_bindings::{lights, view, clustered_lights},
    mesh_view_types::{DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT, POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, calculate_F0_dielectric, main_pass_post_lighting_processing},
    pbr_lighting as lighting,
    shadows::{get_cascade_index, world_to_directional_light_local, fetch_directional_shadow, fetch_point_shadow},
    shadow_sampling::sample_shadow_map_hardware
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> profile: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var thickness_map: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var thickness_sampler: sampler;

// The integrated radial mass outside r for normalized Burley diffusion.
// Multiplication by the polar Jacobian cancels the 1/r singularity.
fn outside(r: f32) -> vec3<f32> {
    let e = exp(-r / (3.0 * profile.xyz));
    return 0.25 * e * e * e + 0.75 * e;
}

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

// Diffusion also filters the entry-side shadows. A single PCF sample here
// imprints the light's texel grid on the helix of a backlit ear.
fn entry_visibility(id: u32, cascade: u32, p: vec3<f32>, l: vec3<f32>) -> f32 {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(l.y) > 0.92);
    let u = normalize(cross(up, l));
    let v = cross(l, u);
    var sum = 0.0;
    var norm = 0.0;
    for (var j = 0u; j < 24u; j++) {
        let a = f32(j) * 2.3999632;
        let s = (f32(j) + 0.5) / 24.0;
        let weight = exp(-2.25 * s);
        let offset = 0.069 * sqrt(s) * (cos(a) * u + sin(a) * v);
        sum += weight * visibility(id, cascade, p + offset, l);
        norm += weight;
    }
    return sum / norm;
}

fn pow5(x: f32) -> f32 {
    return x*x*x*x*x;
}

// Use the same diffuse BRDF as Bevy for the term being replaced.
fn surface_diffuse(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, pr: f32) -> f32 {
    let nl = saturate(dot(n, l));
    let nv = saturate(dot(n, v));
    let grazing = pr * pr * (1.0 + dot(v, l)) - 0.5;
    return nl * (1.0 + grazing * pow5(1.0 - nl)) * (1.0 + grazing * pow5(1.0 - nv));
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var skin = pbr_input_from_standard_material(in, front);
    var color = apply_pbr_lighting(skin);
    let p = skin.world_position.xyz;
    let n = normalize(skin.world_normal);
    let view_z = (view.view_from_world * skin.world_position).z;
    let thickness = max(1.0, 32.0 * textureSample(thickness_map, thickness_sampler, in.uv).r);
    let thin = profile.w * (1.0 - smoothstep(23.0, 32.0, thickness));

    // Solve for the shape operator in the local tangent frame. Limit the
    // slope at silhouettes or degenerate triangles to avoid folding the patch.
    let t = normalize(in.world_tangent.xyz - n * dot(n, in.world_tangent.xyz));
    let b = cross(n, t);
    let dx = dpdx(p);
    let dy = dpdy(p);
    let nx = dpdx(n);
    let ny = dpdy(n);
    let det = dot(cross(dx, dy), n);
    let inv_det = det / max(det * det, 1e-16);
    let nt = (nx * dot(dy,b) - ny * dot(dx,b)) * inv_det;
    let nb = (ny * dot(dx,t) - nx * dot(dy,t)) * inv_det;
    let kt = nt * min(1.0, 24.0 / max(length(nt), 0.001));
    let kb = nb * min(1.0, 24.0 / max(length(nb), 0.001));
    let radii = array<f32,4>(0.60, 1.85, 4.05, 8.30);
    let bounds = array<f32,4>(1.05, 2.95, 5.85, 13.0);
    let core = 1.0 - outside(0.24);
    var delta = vec3<f32>(0.0);
    // Re-evaluate only direct terms which are actually behind hair. These
    // skin materials are opaque dielectrics, with a single base layer.
    let pr = skin.material.perceptual_roughness;
    let nv = max(dot(skin.N, skin.V), 0.0001);
    var surface: lighting::LightingInput;
    surface.layers[lighting::LAYER_BASE] = lighting::LayerLightingInput(
        skin.N, reflect(-skin.V, skin.N), nv, pr, lighting::perceptualRoughnessToRoughness(pr));
    surface.P = p;
    surface.V = skin.V;
    surface.diffuse_color = skin.material.base_color.rgb;
    surface.metallic = 0.0;
    surface.F0_dielectric = calculate_F0_dielectric(skin.material.reflectance);
    surface.F0_metallic = skin.material.base_color.rgb;
    surface.F_ab = lighting::F_AB(pr, nv);
    let absorption = vec3<f32>(0.62, 0.74, 0.82);
    var blocked = vec3<f32>(0.0);
    for (var id = 0u; id < lights.n_directional_lights; id++) {
        let light = &lights.directional_lights[id];
        let l = (*light).direction_to_light;
        let nl = dot(n, l);
        let shadowed = ((*light).flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u;
        let cascade = get_cascade_index(id, view_z);
        var center = 1.0;
        if shadowed {
            center = fetch_directional_shadow(id, skin.world_position, skin.world_normal, view_z, in.position.xy);
        }
        let local = center * surface_diffuse(skin.N, skin.V, l, skin.material.perceptual_roughness);
        var gathered = core * local;
        var mass = 1.0 - core;
        // Four annuli, six points each, rotated between rings. Tail mass
        // goes to the last ring, so every wavelength integrates to one.
        for (var ring = 0u; ring < 4u; ring++) {
            let next = select(outside(bounds[ring]), vec3<f32>(0.0), ring == 3u);
            let r = radii[ring] * 0.01;
            var sum = 0.0;
            for (var j = 0u; j < 6u; j++) {
                let a = f32(j) * 1.04719755 + f32(ring) * 0.39996;
                let direction = vec2<f32>(cos(a), sin(a));
                let offset = (t * direction.x + b * direction.y) * r;
                let dn = (kt * direction.x + kb * direction.y) * r;
                let q = p + offset - 0.5 * n * dot(offset, dn);
                let normal = normalize(n + dn);
                var incident = saturate(dot(normal,l));
                if (shadowed && incident > 0.0) {
                    incident *= visibility(id, cascade, q, normal);
                }
                sum += incident;
            }
            gathered += (mass - next) * (sum / 6.0);
            mass = next;
        }

        // Thin slab: incoming radiance at the opposite surface. Test visibility
        // there, not on the occluded exit side. Absorption grows at grazing angles.
        var through = vec3<f32>(0.0);
        if (thin > 0.0 && nl < 0.12) {
            let path = thickness / max(0.52, -nl);
            let entry = p + l * (path * 0.01 + 0.025);
            var incoming = saturate(0.12 - nl);
            if shadowed {
                incoming *= entry_visibility(id, cascade, entry, l);
            }
            through = thin * incoming * exp(-path / vec3<f32>(5.0, 1.52, 0.81));
        }
        // Keep the direct GGX, environment lighting, and local point lights.
        // Hair is absent from opaque shadow maps. Apply spectral attenuation
        // to incoming diffuse light and unscattered visibility to the glint.
        let tau = optical_depth(p, l, 1.7, 0.0);
        let hair_t = exp(-tau * absorption);
        let diffuse = 0.24 * local + 0.76 * gathered + 0.68 * through;
        delta += (*light).color.rgb * (hair_t * diffuse - local);
        if tau > 0.0 && center > 0.0 {
            let spec = lighting::directional_light(id, &surface, false);
            blocked += spec * center * skin.directional_shadow_factor * (1.0 - exp(-tau));
        }
    }
    if transport.w != 0.0 {
        let cluster = clustering::view_fragment_cluster_index(in.position.xy, view_z, skin.is_orthographic);
        let ranges = clustering::unpack_clusterable_object_index_ranges(cluster);
        for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
            let id = clustering::get_clusterable_object_id(i);
            let light = &clustered_lights.data[id];
            let d = (*light).position_radius.xyz - p;
            let tau = optical_depth(p, normalize(d), min(1.7, length(d)), 0.0);
            if tau > 0.0 {
                var vis = 1.0;
                if ((*light).flags & POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                    vis = fetch_point_shadow(id, skin.world_position, skin.world_normal, in.position.xy);
                }
                let incident = lighting::point_light(id, &surface, true, true);
                blocked += incident * vis * (1.0 - exp(-tau * absorption));
            }
        }
    }
    let scattered = color.rgb + view.exposure * (delta * skin.material.base_color.rgb / 3.14159265 - blocked);
    color = vec4<f32>(max(vec3<f32>(0.0), scattered), color.a);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(skin, color);
    return out;
}
