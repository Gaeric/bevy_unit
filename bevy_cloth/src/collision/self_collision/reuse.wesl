import super::super::super::solver::layout::Particle;
import super::self_layout::{params, valid_cell, distance_ratio_squared, bump_stat, SUBSTEPS, WIDE_REUSES};

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
// w == 1 only after a complete build of this row. GPU buffers start zeroed.
@group(0) @binding(2) var<storage, read> build_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> needs_build: atomic<u32>;
// One tightly packed (x,y,z) dispatch per scan level, starting at bucket count.
@group(0) @binding(4) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(64)
fn check_wide_rows(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let i = invocation.x;
    if i >= params.particle_count { return; }
    let built = build_positions[i];
    let current = particles[i].position;
    // Two endpoints moving < d/16 consume < d/8 of the d/4 search margin.
    // Avoid relying on subnormal differences or reciprocals at extreme scales.
    if built.w != 1.0 || !valid_cell(current / params.cell_width)
        || params.diameter < 1e-30f || params.diameter > 1e30f
        || !(distance_ratio_squared(current - built.xyz, params.diameter) < 1.0 / 256.0) {
        atomicStore(&needs_build, 1u);
    }
}

@compute @workgroup_size(1)
fn set_build_dispatches() {
    // Cross-workgroup decision; reset the vote for the next substep here.
    let rebuild = atomicExchange(&needs_build, 0u) != 0u;
    if !rebuild {
        bump_stat(SUBSTEPS);
        bump_stat(WIDE_REUSES);
    }
    var length = params.bucket_count;
    for (var index = 0u; index < arrayLength(&args); index += 3u) {
        let groups = (length + 63u) / 64u;
        args[index] = select(0u, groups, rebuild);
        args[index + 1u] = 1u;
        args[index + 2u] = 1u;
        length = groups;
    }
}
