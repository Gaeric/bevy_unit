// Forward-only optical layer for the Eyes_ primitive. The baked color map
// contains the iris and sclera; only the inner iris is seen through the dome.
import bevy_pbr::render::{
    forward_io::{FragmentOutput, VertexOutput},
    pbr_bindings::{base_color_sampler, base_color_texture, material},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing}
};

// IOR, central depth in UV units, limbus radius in UV units, lid occlusion.
@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> params: vec4<f32>;

// Symmetric quadratic fit to the visible UV0 boundary of both Eyes_ meshes
// against Head_ in a frontal orthographic projection. The contact shadow
// stays on the surface as the iris shifts underneath.
fn lid_visibility(offset: vec2<f32>) -> f32 {
    let x2 = offset.x * offset.x;
    let top = -0.201 + 0.853 * x2;
    let bottom = 0.303 - 0.785 * x2;
    let upper = 1.0 - smoothstep(-0.02, 0.18, offset.y - top);
    let lower = 1.0 - smoothstep(-0.02, 0.09, bottom - offset.y);
    return 1.0 - saturate(params.w) * max(upper, 0.75 * lower);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);

    @if(VERTEX_UVS_A && VERTEX_TANGENTS) {
        let ior = max(params.x, 1.0);
        let radius = clamp(params.z, 0.01, 0.49);
        let depth = clamp(params.y, 0.0, 0.8 * radius);
        let offset = (material.uv_transform * vec3<f32>(in.uv, 1.0)).xy - 0.5;
        let r2 = dot(offset, offset);
        let radial = sqrt(r2) / radius;
        let aperture = 1.0 - smoothstep(0.91, 1.0, radial);

        // Recover the optical axis from the mesh, independently for each
        // eye. Both exported bitangents point toward decreasing V. On the
        // two rings inside the limbus, sin(polar angle) ~= 1.94 * UV radius.
        let n = normalize(in.world_normal);
        let t = normalize(in.world_tangent.xyz - n * dot(n, in.world_tangent.xyz));
        let v_sign = -in.world_tangent.w;
        let b = v_sign * cross(n, t);
        let radial_dir = 1.94 * (offset.x * t + offset.y * b);
        let axis = normalize(n * sqrt(saturate(1.0 - dot(radial_dir, radial_dir))) - radial_dir);

        // Rotate T and B into the iris plane by the shortest rotation N -> axis.
        let u_axis = t - (axis + n) * (dot(t, axis) / (1.0 + dot(axis, n)));
        let v_axis = v_sign * cross(axis, u_axis);

        // Snell refraction at the wet surface, followed by intersection with
        // the iris plane. The gap under a spherical cap vanishes at the limbus.
        let wet_normal = pbr.N;
        let ray = refract(-pbr.V, wet_normal, 1.0 / ior);
        let curvature = (radius * radius + depth * depth) / max(2.0 * depth, 0.0001);
        let gap = max(0.0, depth - r2 / (curvature + sqrt(max(0.0, curvature * curvature - r2))));
        let path_length = gap / max(-dot(ray, axis), 0.22);
        let hit = offset + vec2<f32>(dot(ray, u_axis), dot(ray, v_axis)) * path_length;

        // Limit grazing rays to the pigmented disk. Keep the painted limbal
        // ring and sclera in place and never import white into the pupil.
        let bounded_hit = hit * min(1.0, radius / max(length(hit), 0.0001));
        let pigment_uv = mix(offset, bounded_hit, aperture) + 0.5;
        var pigment = textureSample(base_color_texture, base_color_sampler, pigment_uv).rgb;
        pigment *= material.base_color.rgb;
        @if(VERTEX_COLORS)
        pigment *= in.color.rgb;

        // A broken ring of inner pigment and sloped stromal fibers. Anchor
        // both in the refracted plane, independent of the surface reflection.
        let xy = (pigment_uv - 0.5) / radius;
        let rho = length(xy);
        let phi = atan2(xy.y, xy.x + 1e-7);
        let variation = 0.5 + 0.25 * sin(37.0 * phi + sin(phi * 11.0))
                      + 0.25 * cos(63.0 * phi + 6.0 * rho);
        let resolved = 1.0 - smoothstep(0.022, 0.065, fwidth(rho));
        let fiber = mix(0.5, variation, resolved);
        let collar = 1.0 - smoothstep(0.03, 0.17, abs(rho - (0.41 + 0.12 * fiber)));
        let stroma = aperture * smoothstep(0.29, 0.38, rho);
        let inner = vec3<f32>(1.95, 1.09, 0.56);
        let iris = pigment * mix(vec3<f32>(0.88, 0.79, 0.74), inner, collar * fiber);
        pigment = mix(pigment, iris * (0.76 + 0.42 * fiber), stroma);
        let slope = xy.x * u_axis + xy.y * v_axis;
        let iris_n = normalize(axis - (0.26 + 0.18 * fiber) * slope * stroma);
        let visible = lid_visibility(offset);
        let grazing = 1.0 - saturate(dot(wet_normal, pbr.V));
        let rim = aperture * smoothstep(0.65, 0.91, radial) * grazing;
        pigment *= mix(1.0, visible, 0.45) * (1.0 - 0.35 * rim);
        pbr.material.base_color = vec4<f32>(pigment, 1.0);
        pbr.diffuse_occlusion *= mix(1.0, visible, 0.70);
        pbr.specular_occlusion *= visible;

        @if(STANDARD_MATERIAL_CLEARCOAT) {
            // One PBR light loop with independent normals. Bevy's coat has
            // F0=0.04, so scale it to the air/cornea interface and suppress
            // the buried layer's specular lobe. Keep pigment lighting matte.
            let f = (ior - 1.0) / (ior + 1.0);
            pbr.material.clearcoat = saturate(f * f / 0.04);
            pbr.clearcoat_N = wet_normal;
            pbr.material.reflectance = vec3<f32>(0.0);
            pbr.N = normalize(mix(n, iris_n, aperture));

            // Broaden subpixel glints according to the screen-space variance
            // of the surface normal. GGX alpha is perceptual roughness squared.
            let dx = dpdx(wet_normal);
            let dy = dpdy(wet_normal);
            let variance = min(0.004, 0.20 * (dot(dx, dx) + dot(dy, dy)));
            let wet_pr = mix(pbr.material.perceptual_roughness, 0.115, aperture);
            let alpha = wet_pr * wet_pr;
            pbr.material.clearcoat_perceptual_roughness = sqrt(sqrt(alpha * alpha + variance));
            pbr.material.perceptual_roughness = 0.65;
        }
    }

    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr, apply_pbr_lighting(pbr));
    return out;
}
