// Forward skin diffusion. Integrate incident light in millimetres on a
// curved patch rather than filtering final pixels or blurring specular.
import bevy_pbr::render::{
    forward_io::{FragmentOutput, VertexOutput},
    mesh_view_bindings::{lights, view},
    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    shadows::{get_cascade_index, world_to_directional_light_local, fetch_directional_shadow},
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
        delta += (*light).color.rgb * (0.76 * (gathered - local) + 0.68 * through);
    }
    let scattered = color.rgb + delta * skin.material.base_color.rgb * (view.exposure / 3.14159265);
    color = vec4<f32>(max(vec3<f32>(0.0), scattered), color.a);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(skin, color);
    return out;
}
