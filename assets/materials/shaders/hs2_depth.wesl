// R8 sqrt-encoded projected area per voxel. xyz is the lower bound,
// abs(w) is voxels per world unit. An empty grid disables hair shadows.
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var fibers: texture_3d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var linear_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var<uniform> transport: vec4<f32>;

// Follow a narrow cone towards the light. Increase the integration step
// as the footprint grows. Near the receiver resolve single-voxel changes.
fn optical_depth(p: vec3<f32>, l: vec3<f32>, distance: f32, bias: f32) -> f32 {
    let scale = abs(transport.w);
    if scale == 0.0 || p.y < transport.y - distance || p.y > 20.71 + distance {
        return 0.0;
    }
    let inv_dim = 1.0 / vec3<f32>(textureDimensions(fibers));
    let o = (p - transport.xyz) * scale;
    let d = l * inv_dim;
    let start = o * inv_dim;
    var depth = 0.0;
    var t = bias;
    // Bias is in voxels, not camera-space pixels. Average projected
    // cylinder width over a hemisphere is pi/4 of the broadside width.
    for (var k = 0u; k < 17u; k++) {
        let step_size = min(0.82 + 0.29 * t, distance * scale - t);
        if step_size <= 0.0 || depth > 12.0 { break; }
        let uvw = start + (t + 0.5 * step_size) * d;
        let inside = all(uvw >= vec3<f32>(0.0)) && all(uvw <= vec3<f32>(1.0));
        if inside {
            let lod = max(0.0, log2(step_size * 0.76));
            let s = textureSampleLevel(fibers, linear_sampler, uvw, lod).r;
            depth += 4.0 * s * s * step_size;
        }
        t += step_size;
    }
    return 0.78539816 * depth;
}
