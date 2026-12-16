// FP32 tinyNeDO v3, adapted from wrong-nebula/tinyNeDO (vendor/LICENSE, NOTICE).
// Encode and Update run one vertex per invocation. All vertices traverse the
// same weights, four output channels at a time. No inter-lane exchange is needed.
// Manifest offsets are in scalar elements; the weight buffer is packed in fours.
struct Shape {
    vertices: u32,
    blocks: u32, // ceil(vertices / 64)
    clusters: u32,
    supers: u32,
};

@group(0) @binding(0) var<uniform> shape: Shape;
@group(0) @binding(1) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> grad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> last_grad: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> last_update: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> log_scale: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stats: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> normalization: vec4<f32>;
@group(0) @binding(8) var<storage, read_write> residual: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> features: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> rows: array<u32>;
@group(0) @binding(11) var<storage, read> neighbors: array<u32>;
@group(0) @binding(12) var<storage, read> cluster_id: array<u32>;
@group(0) @binding(13) var<storage, read> coarse: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> direction: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> pool: array<atomic<i32>, 32>;

const TINY = 1.17549435e-38;
const POOL_SCALE = 4096.0;
var<workgroup> peak: array<f32, 64>;
var<workgroup> free_count: array<f32, 64>;
var<workgroup> squares: array<f32, 64>;

// Preserve the peak-scaled reduction tree, including zero padding of the tail.
@compute @workgroup_size(64)
fn nedo_reduce(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    var g = vec3<f32>(0.0);
    if id.x < shape.vertices && grad[id.x].w < 0.5 {
        g = grad[id.x].xyz;
        free_count[t] = 1.0;
    }
    let a = abs(g);
    peak[t] = max(a.x, max(a.y, a.z));
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if t < stride {
            peak[t] = max(peak[t], peak[t + stride]);
            free_count[t] += free_count[t + stride];
        }
        workgroupBarrier();
    }
    let scaled = g * select(1.0, 1.0 / peak[0], peak[0] > 0.0);
    squares[t] = dot(scaled, scaled);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if t < stride { squares[t] += squares[t + stride]; }
        workgroupBarrier();
    }
    if t == 0u { stats[id.x / 64u] = vec4<f32>(peak[0], squares[0], free_count[0], 0.0); }
}

// Only one ordered scan of the block statistics per cloth, not per encoder tile.
@compute @workgroup_size(32)
fn nedo_rms(@builtin(local_invocation_index) t: u32) {
    atomicStore(&pool[t], 0);
    if t != 0u { return; }
    var largest = 0.0;
    var count = 0.0;
    for (var b = 0u; b < shape.blocks; b++) {
        largest = max(largest, stats[b].x);
        count += stats[b].z;
    }
    let inverse = select(1.0, 1.0 / largest, largest > 0.0);
    var total = 0.0;
    for (var b = 0u; b < shape.blocks; b++) {
        let ratio = stats[b].x * inverse;
        total += stats[b].y * (ratio * ratio);
    }
    let mean = total / max(3.0 * count, 1.0);
    let rms = max(largest * sqrt(max(mean, TINY)), TINY);
    normalization = vec4<f32>(1.0 / max(exp(log_scale[0].xyz), vec3<f32>(TINY)), 1.0 / rms);
}

fn silu(x: vec4<f32>) -> vec4<f32> {
    return x / (1.0 + exp(-clamp(x, vec4<f32>(-20.0), vec4<f32>(20.0))));
}

fn gelu(x: vec4<f32>) -> vec4<f32> {
    let z = x * 0.7071067811865476;
    let s = select(vec4<f32>(-1.0), vec4<f32>(1.0), z >= vec4<f32>(0.0));
    let a = abs(z);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return 0.5 * x * (1.0 + s * (1.0 - p * exp(-a * a)));
}

fn bounded_tanh(x: vec3<f32>) -> vec3<f32> {
    return tanh(clamp(x, vec3<f32>(-15.0), vec3<f32>(15.0)));
}

// One feature row. Neighbor reads use features[vertex * 8 + pack]. Only the
// owner accesses residual[pack * vertices + vertex] until the pool dispatch.
alias Row = array<vec4<f32>, 8>;

// Four consecutive input channels contribute to four adjacent outputs. Keep
// the scalar k order, including the bias/residual before the first product.
fn mac4(acc: vec4<f32>, x: vec4<f32>, w: u32, stride: u32) -> vec4<f32> {
    return acc + x.x * weights[w] + x.y * weights[w + stride]
        + x.z * weights[w + 2u * stride] + x.w * weights[w + 3u * stride];
}

// Fixed indices let the compiler keep the input row in registers. w and stride
// count vec4s; a 32-output matrix has stride 8, a 64-output matrix stride 16.
fn project32(init: vec4<f32>, x: Row, w: u32, stride: u32) -> vec4<f32> {
    var y = mac4(init, x[0], w, stride);
    y = mac4(y, x[1], w + 4u * stride, stride);
    y = mac4(y, x[2], w + 8u * stride, stride);
    y = mac4(y, x[3], w + 12u * stride, stride);
    y = mac4(y, x[4], w + 16u * stride, stride);
    y = mac4(y, x[5], w + 20u * stride, stride);
    y = mac4(y, x[6], w + 24u * stride, stride);
    return mac4(y, x[7], w + 28u * stride, stride);
}

// Return mean and reciprocal standard deviation. Keep both sums in channel
// order: reassociation can change the rounding in the fixed-point pools.
fn moments(x: Row) -> vec2<f32> {
    var mean = 0.0;
    for (var j = 0u; j < 8u; j++) {
        let v = x[j];
        mean = mean + v.x + v.y + v.z + v.w;
    }
    mean *= 1.0 / 32.0;
    var variance = 0.0;
    for (var j = 0u; j < 8u; j++) {
        let d = x[j] - mean;
        let v = d * d;
        variance = variance + v.x + v.y + v.z + v.w;
    }
    return vec2<f32>(mean, inverseSqrt(variance * (1.0 / 32.0) + 1.0e-5));
}

@compute @workgroup_size(64)
fn nedo_encode(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= shape.vertices { return; }
    let free = grad[i].w < 0.5;
    let zero = vec3<f32>(0.0);
    let g = select(zero, 10.0 * bounded_tanh(grad[i].xyz * normalization.w * 0.1), free);
    let lg = select(zero, 10.0 * bounded_tanh(last_grad[i].xyz * normalization.w * 0.1), free);
    let lu = select(zero, 10.0 * bounded_tanh(last_update[i].xyz * normalization.xyz * 0.1), free);

    // Three triplets. The remaining three columns of the padded input are zero.
    var h1: Row;
    for (var o = 0u; o < 8u; o++) {
        var y = mac4(weights[384u / 4u + o], vec4<f32>(g, lg.x), o, 8u);
        y = mac4(y, vec4<f32>(lg.yz, lu.xy), 32u + o, 8u);
        h1[o] = silu(y + lu.z * weights[64u + o]);
    }
    var h: Row;
    for (var o = 0u; o < 8u; o++) {
        h[o] = project32(weights[1440u / 4u + o], h1, 416u / 4u + o, 8u);
    }
    let n = moments(h);
    for (var o = 0u; o < 8u; o++) {
        residual[o * shape.vertices + i] = h[o];
        let normalized = (h[o] - n.x) * n.y;
        features[i * 8u + o] = normalized * weights[1472u / 4u + o] + weights[1504u / 4u + o];
    }
}

// Both heads use a 32x32 SiLU projection followed by 32x3 (padded to 4).
// Consume each four-channel intermediate immediately rather than storing a row.
fn head(x: Row, first: u32, second: u32) -> vec3<f32> {
    var y = weights[second / 4u + 32u];
    for (var o = 0u; o < 8u; o++) {
        let bias = weights[first / 4u + 256u + o];
        let h = silu(project32(bias, x, first / 4u + o, 8u));
        y = mac4(y, h, second / 4u + 4u * o, 1u);
    }
    return y.xyz;
}

@compute @workgroup_size(64)
fn nedo_update(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= shape.vertices { return; }
    let start = rows[i];
    let end = rows[i + 1u];
    var message: Row;
    for (var e = start; e < end; e++) {
        let nb = neighbors[e] * 8u;
        for (var k = 0u; k < 8u; k++) {
            message[k] += features[nb + k];
        }
    }
    let inverse_degree = 1.0 / f32(max(end - start, 1u));
    for (var k = 0u; k < 8u; k++) { message[k] *= inverse_degree; }

    var r: Row;
    for (var o = 0u; o < 8u; o++) {
        let h = residual[o * shape.vertices + i] + coarse[cluster_id[i] * 8u + o];
        r[o] = project32(h + weights[2560u / 4u + o], message, 1536u / 4u + o, 8u);
    }
    let n = moments(r);
    var normalized: Row;
    var output: Row;
    for (var o = 0u; o < 8u; o++) {
        normalized[o] = (r[o] - n.x) * n.y;
        output[o] = r[o] + weights[6752u / 4u + o];
    }
    // Stream 32 -> 64 -> 32. Each GELU pack contributes to all eight output
    // packs before the next one is computed. No 64-channel temporary or barrier.
    for (var block = 0u; block < 16u; block++) {
        let bias = weights[4640u / 4u + block];
        let mid = gelu(project32(bias, normalized, 2592u / 4u + block, 16u));
        for (var o = 0u; o < 8u; o++) {
            output[o] = mac4(output[o], mid, 4704u / 4u + block * 32u + o, 8u);
        }
    }
    let final_norm = moments(output);
    var pooled: Row;
    for (var k = 0u; k < 8u; k++) {
        pooled[k] = (output[k] - final_norm.x) * final_norm.y;
        // All neighbor reads use features, never this vertex's residual.
        residual[k * shape.vertices + i] = pooled[k];
    }
    direction[i] = vec4<f32>(bounded_tanh(head(pooled, 6784u, 7840u)), 0.0);
}

// Each lane reads a contiguous run of up to 64 vertices, rounded once per pack.
@compute @workgroup_size(8)
fn nedo_pool(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = group.x * 64u;
    let end = min(start + 64u, shape.vertices);
    var sum = vec4<f32>(0.0);
    for (var i = start; i < end; i++) {
        sum += residual[lane * shape.vertices + i];
    }
    let fixed = vec4<i32>(round(sum * POOL_SCALE));
    for (var j = 0u; j < 4u; j++) {
        atomicAdd(&pool[lane * 4u + j], fixed[j]);
    }
}

// Once per cloth, using the same head as the direction prediction.
@compute @workgroup_size(1)
fn nedo_finish() {
    let inverse = 1.0 / (POOL_SCALE * f32(shape.vertices));
    var x: Row;
    for (var k = 0u; k < 8u; k++) {
        let c = k * 4u;
        let sums = vec4<i32>(atomicLoad(&pool[c]), atomicLoad(&pool[c + 1u]),
            atomicLoad(&pool[c + 2u]), atomicLoad(&pool[c + 3u]));
        x[k] = vec4<f32>(sums) * inverse;
    }
    let ctrl = 2.0 * bounded_tanh(head(x, 7972u, 9028u) * 0.5) - 1.0;
    let next = clamp(log_scale[0].xyz + ctrl, vec3<f32>(-11.5), vec3<f32>(0.5));
    log_scale[1] = vec4<f32>(next, 0.0);
    log_scale[2] = vec4<f32>(exp(next), 0.0);
}
