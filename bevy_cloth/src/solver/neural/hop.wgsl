// Coarse and super graph hops, adapted from tinyNeDO (see vendor/LICENSE and
// vendor/NOTICE). Each workgroup processes two rows of [node][channel].
// First hop: fixed-point pool -> neighbor mean -> projection + SiLU.
// Second hop: floating-point features -> neighbor mean -> linear projection.
const WIDTH = 32u;
const POOL_SCALE = 4096.0;

struct Hierarchy {
    vertices: u32,
    blocks: u32,
    clusters: u32,
    supers: u32,
};

@group(0) @binding(0) var<uniform> hierarchy: Hierarchy;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<u32>;
@group(0) @binding(3) var<storage, read> neighbors: array<u32>;
@group(0) @binding(4) var<storage, read> features: array<f32>;
@group(0) @binding(5) var<storage, read_write> result: array<f32>;

// Membership CSR uses the same row layout as adjacency. Each parent/channel
// has a single writer, so neither a clear nor a contended atomic is needed.
fn gather(index: u32, count: u32) {
    let node = index / WIDTH;
    if node >= count { return; }
    let start = rows[node];
    let end = rows[node + 1u];
    var sum = 0i;
    for (var e = start; e < end; e++) {
        let value = features[neighbors[e] * WIDTH + index % WIDTH];
        sum += i32(round(value * POOL_SCALE));
    }
    result[index] = f32(sum) * ((1.0 / f32(end - start)) / POOL_SCALE);
}

@compute @workgroup_size(64)
fn nedo_restrict(@builtin(global_invocation_id) id: vec3<u32>) {
    gather(id.x, hierarchy.clusters);
}

@compute @workgroup_size(64)
fn super_restrict(@builtin(global_invocation_id) id: vec3<u32>) {
    gather(id.x, hierarchy.supers);
}

// Multiple coarse neighbors consume this sum. Compute it once per cluster.
@compute @workgroup_size(64)
fn super_prolong(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x / WIDTH;
    if c < hierarchy.clusters {
        result[id.x] += features[neighbors[c] * WIDTH + id.x % WIDTH];
    }
}

var<workgroup> means: array<f32, 64>;

// The 32x32 weight matrix is input-major, followed by its 32 biases.
// All channels read the same input value and adjacent output weights.
fn project(base: u32, lane: u32) -> f32 {
    let channel = lane % WIDTH;
    let row = lane - channel;
    var acc = weights[base + WIDTH * WIDTH + channel];
    for (var k = 0u; k < WIDTH; k += 4u) {
        let w = base + k * WIDTH + channel;
        acc += means[row + k] * weights[w];
        acc += means[row + k + 1u] * weights[w + WIDTH];
        acc += means[row + k + 2u] * weights[w + 2u * WIDTH];
        acc += means[row + k + 3u] * weights[w + 3u * WIDTH];
    }
    return acc;
}

fn hop(index: u32, count: u32, base: u32, activate: bool) {
    let node = index / WIDTH;
    let channel = index % WIDTH;
    let lane = index % 64u;
    if node < count {
        let start = rows[node];
        let end = rows[node + 1u];
        var sum = 0.0;
        for (var e = start; e < end; e++) {
            sum += features[neighbors[e] * WIDTH + channel];
        }
        means[lane] = sum * (1.0 / f32(max(end - start, 1u)));
    }
    workgroupBarrier();
    if node < count {
        var x = project(base, lane);
        if activate { x = x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }
        result[index] = x;
    }
}

// Element offsets from tiny_nedo_v3_w32.manifest.json.
@compute @workgroup_size(64)
fn nedo_coarse1(@builtin(global_invocation_id) id: vec3<u32>) {
    hop(id.x, hierarchy.clusters, 9160u, true);
}

@compute @workgroup_size(64)
fn super_hop1(@builtin(global_invocation_id) id: vec3<u32>) {
    hop(id.x, hierarchy.supers, 11272u, true);
}

@compute @workgroup_size(64)
fn super_hop2(@builtin(global_invocation_id) id: vec3<u32>) {
    hop(id.x, hierarchy.supers, 12328u, false);
}

@compute @workgroup_size(64)
fn nedo_coarse2(@builtin(global_invocation_id) id: vec3<u32>) {
    hop(id.x, hierarchy.clusters, 10216u, false);
}
