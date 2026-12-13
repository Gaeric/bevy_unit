// ============================================================================
// Tiny-NeDO v2 (2-Level V-Cycle, width=32, mlp_mult=2, depth=1) — FP32 WGSL
// Exact parity with train_tiny_nedo_v2.py (11,272 f32 = 45,088 bytes).
// Every entry point uses <= 8 storage buffers/stage & < 16 KB workgroup SRAM.
// ============================================================================

const W: u32 = 32u;
const HIDDEN: u32 = 64u;
const WG_SIZE: u32 = 64u;
const NORM_EPS: f32 = 1.0e-5;
const TINY_F32: f32 = 1.17549435e-38;
const MIN_LOG_SCALE: f32 = -11.5;
const MAX_LOG_SCALE: f32 = 0.5;
const POOL_SCALE: f32 = 4096.0;

// Packed weight offsets (0..9159 identical to v1, 9160..11271 = 2-hop V-cycle)
const OFF_W1: u32     = 0u;
const OFF_B1: u32     = 384u;
const OFF_W2: u32     = 416u;
const OFF_B2: u32     = 1440u;
const OFF_GAMMA1: u32 = 1472u;
const OFF_BETA1: u32  = 1504u;
const OFF_PROJ_W: u32 = 1536u;
const OFF_PROJ_B: u32 = 2560u;
const OFF_W3: u32     = 2592u;
const OFF_B3: u32     = 4640u;
const OFF_W4: u32     = 4704u;
const OFF_B4: u32     = 6752u;
const OFF_D1_W: u32   = 6784u;
const OFF_D1_B: u32   = 7808u;
const OFF_D2_W: u32   = 7840u;
const OFF_D2_B: u32   = 7968u;
const OFF_S1_W: u32   = 7972u;
const OFF_S1_B: u32   = 8996u;
const OFF_S2_W: u32   = 9028u;
const OFF_S2_B: u32   = 9156u;
const OFF_WC1_W: u32  = 9160u;
const OFF_WC1_B: u32  = 10184u;
const OFF_WC2_W: u32  = 10216u;
const OFF_WC2_B: u32  = 11240u;

struct NedoUniforms {
    num_verts: u32,
    num_reduce_parts: u32,
    num_clusters: u32,
    _pad0: u32,
};

// Group 0: Uniforms + read-only static weights & 2-level CSR graphs
@group(0) @binding(0) var<uniform> u_nedo: NedoUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> csr_row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> csr_neighbors: array<u32>;
@group(0) @binding(4) var<storage, read> cluster_id: array<u32>;        // [N]
@group(0) @binding(5) var<storage, read> cluster_inv_size: array<f32>;  // [C]
@group(0) @binding(6) var<storage, read> coarse_row_ptr: array<u32>;    // [C + 1]
@group(0) @binding(7) var<storage, read> coarse_neighbors: array<u32>;  // [c_nnz]

// Group 1: Simulation gradient & optimizer history
@group(1) @binding(0) var<storage, read> grad_in: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> raw_grad: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> last_grad: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> last_update: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> log_scale: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> update_out: array<vec4<f32>>;

// Group 2: Per-iteration scratch + V-cycle coarse scratch
@group(2) @binding(0) var<storage, read_write> reduce_stats: array<vec4<f32>>;
@group(2) @binding(1) var<storage, read_write> h0_buf: array<f32>;
@group(2) @binding(2) var<storage, read_write> v_buf: array<f32>;
@group(2) @binding(3) var<storage, read_write> dir_buf: array<vec4<f32>>;
@group(2) @binding(4) var<storage, read_write> pool_acc: array<atomic<i32>, 32>;
@group(2) @binding(5) var<storage, read_write> coarse_acc: array<atomic<i32>>; // [C * 32]
@group(2) @binding(6) var<storage, read_write> coarse_h: array<f32>;           // [C * 32]
@group(2) @binding(7) var<storage, read_write> coarse_out: array<f32>;         // [C * 32]

fn safe_tanh(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn soft_clip(x: f32) -> f32 { return 10.0 * safe_tanh(x * 0.1); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }

fn approx_erf(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + approx_erf(x * 0.7071067811865476)); }

// STAGE 1: nedo_reduce (5 storage buffers)
var<workgroup> wg_peak: array<f32, 64>;
var<workgroup> wg_sq: array<f32, 64>;
var<workgroup> wg_free: array<f32, 64>;

@compute @workgroup_size(64)
fn nedo_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;

    if (wid.x == 0u && tid < W) {
        atomicStore(&pool_acc[tid], 0);
    }
    // Zero coarse_acc across threads (C * 32 entries)
    let c_total = u_nedo.num_clusters * W;
    let stride = max(u_nedo.num_reduce_parts * WG_SIZE, WG_SIZE);
    for (var ci: u32 = i; ci < c_total; ci += stride) {
        atomicStore(&coarse_acc[ci], 0);
    }

    var g = vec3<f32>(0.0);
    var is_free = 0.0;
    if (i < u_nedo.num_verts) {
        let g4 = grad_in[i];
        if (g4.w < 0.5) {
            g = g4.xyz;
            is_free = 1.0;
        }
        raw_grad[i] = vec4<f32>(g, g4.w);
    }

    let ag = abs(g);
    wg_peak[tid] = max(ag.x, max(ag.y, ag.z));
    wg_free[tid] = is_free;
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            wg_peak[tid] = max(wg_peak[tid], wg_peak[tid + s]);
            wg_free[tid] += wg_free[tid + s];
        }
        workgroupBarrier();
    }

    let block_peak = wg_peak[0];
    let inv_p = select(1.0, 1.0 / block_peak, block_peak > 0.0);
    let gs = g * inv_p;
    wg_sq[tid] = dot(gs, gs);
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
        if (tid < s) { wg_sq[tid] += wg_sq[tid + s]; }
        workgroupBarrier();
    }

    if (tid == 0u) {
        reduce_stats[wid.x] = vec4<f32>(block_peak, wg_sq[0], wg_free[0], 0.0);
    }
}

// STAGE 2: nedo_encode (8 storage buffers, 6 KB SRAM cache)
var<workgroup> wg_stage1_w: array<f32, 1536>;
var<workgroup> wg_rms: f32;

@compute @workgroup_size(64)
fn nedo_encode(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let i = gid.x;

    for (var idx: u32 = tid; idx < 1536u; idx += WG_SIZE) {
        wg_stage1_w[idx] = weights[idx];
    }

    if (tid == 0u) {
        var g_peak = 0.0;
        var total_free = 0.0;
        for (var p: u32 = 0u; p < u_nedo.num_reduce_parts; p++) {
            let st = reduce_stats[p];
            g_peak = max(g_peak, st.x);
            total_free += st.z;
        }
        let inv_gp = select(1.0, 1.0 / g_peak, g_peak > 0.0);
        var sq_sum = 0.0;
        for (var p: u32 = 0u; p < u_nedo.num_reduce_parts; p++) {
            let st = reduce_stats[p];
            let r = st.x * inv_gp;
            sq_sum += st.y * (r * r);
        }
        let mean_sq = sq_sum / max(3.0 * total_free, 1.0);
        wg_rms = max(g_peak * sqrt(max(mean_sq, TINY_F32)), TINY_F32);
    }
    workgroupBarrier();

    if (i >= u_nedo.num_verts) { return; }

    let inv_rms = 1.0 / wg_rms;
    let rg = raw_grad[i];
    let is_free = rg.w < 0.5;
    let lg = select(vec3<f32>(0.0), last_grad[i].xyz, is_free);
    let lu = select(vec3<f32>(0.0), last_update[i].xyz, is_free);
    let inv_scale = 1.0 / max(exp(log_scale[0].xyz), vec3<f32>(TINY_F32));

    var f: array<f32, 12>;
    f[0] = soft_clip(rg.x * inv_rms); f[1] = soft_clip(rg.y * inv_rms); f[2] = soft_clip(rg.z * inv_rms);
    f[3] = soft_clip(lg.x * inv_rms); f[4] = soft_clip(lg.y * inv_rms); f[5] = soft_clip(lg.z * inv_rms);
    f[6] = soft_clip(lu.x * inv_scale.x); f[7] = soft_clip(lu.y * inv_scale.y); f[8] = soft_clip(lu.z * inv_scale.z);
    f[9] = 0.0; f[10] = 0.0; f[11] = 0.0;

    var h1: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = wg_stage1_w[OFF_B1 + o];
        for (var k: u32 = 0u; k < 9u; k++) { acc += f[k] * wg_stage1_w[OFF_W1 + k * W + o]; }
        h1[o] = silu(acc);
    }

    var h0: array<f32, 32>;
    var mean = 0.0;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = wg_stage1_w[OFF_B2 + o];
        for (var k: u32 = 0u; k < W; k++) { acc += h1[k] * wg_stage1_w[OFF_W2 + k * W + o]; }
        h0[o] = acc;
        mean += acc;
    }
    mean *= (1.0 / 32.0);
    var var_sum = 0.0;
    for (var o: u32 = 0u; o < W; o++) { let d = h0[o] - mean; var_sum += d * d; }
    let inv_std = inverseSqrt(var_sum * (1.0 / 32.0) + NORM_EPS);

    let base = i * W;
    for (var o: u32 = 0u; o < W; o++) {
        let val = h0[o];
        h0_buf[base + o] = val;
        v_buf[base + o] = (val - mean) * inv_std * wg_stage1_w[OFF_GAMMA1 + o] + wg_stage1_w[OFF_BETA1 + o];
    }
}

// STAGE 2b: nedo_restrict — Fine -> Coarse cluster pooling (3 storage buffers)
@compute @workgroup_size(64)
fn nedo_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_nedo.num_verts) { return; }
    let cid = cluster_id[i];
    let v_base = i * W;
    let c_base = cid * W;
    for (var o: u32 = 0u; o < W; o++) {
        atomicAdd(&coarse_acc[c_base + o], i32(round(v_buf[v_base + o] * POOL_SCALE)));
    }
}

// STAGE 2c: nedo_coarse1 — Coarse Hop 1 + SiLU (6 storage buffers, ~1-2 workgroups!)
@compute @workgroup_size(64)
fn nedo_coarse1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u_nedo.num_clusters) { return; }
    let start = coarse_row_ptr[c];
    let end = coarse_row_ptr[c + 1u];
    let inv_deg = 1.0 / f32(max(end - start, 1u));

    var cm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { cm[o] = 0.0; }
    for (var e: u32 = start; e < end; e++) {
        let nb = coarse_neighbors[e];
        let nb_scale = cluster_inv_size[nb] / POOL_SCALE;
        let nb_base = nb * W;
        for (var o: u32 = 0u; o < W; o++) {
            cm[o] += f32(atomicLoad(&coarse_acc[nb_base + o])) * nb_scale;
        }
    }
    for (var o: u32 = 0u; o < W; o++) { cm[o] *= inv_deg; }

    let out_base = c * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = weights[OFF_WC1_B + o];
        for (var k: u32 = 0u; k < W; k++) { acc += cm[k] * weights[OFF_WC1_W + k * W + o]; }
        coarse_h[out_base + o] = silu(acc);
    }
}

// STAGE 2d: nedo_coarse2 — Coarse Hop 2 linear projection (5 storage buffers, ~1-2 workgroups!)
@compute @workgroup_size(64)
fn nedo_coarse2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u_nedo.num_clusters) { return; }
    let start = coarse_row_ptr[c];
    let end = coarse_row_ptr[c + 1u];
    let inv_deg = 1.0 / f32(max(end - start, 1u));

    var cm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { cm[o] = 0.0; }
    for (var e: u32 = start; e < end; e++) {
        let nb_base = coarse_neighbors[e] * W;
        for (var o: u32 = 0u; o < W; o++) { cm[o] += coarse_h[nb_base + o]; }
    }
    for (var o: u32 = 0u; o < W; o++) { cm[o] *= inv_deg; }

    let out_base = c * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = weights[OFF_WC2_B + o];
        for (var k: u32 = 0u; k < W; k++) { acc += cm[k] * weights[OFF_WC2_W + k * W + o]; }
        coarse_out[out_base + o] = acc;
    }
}

// STAGE 2e: nedo_prolong — Add coarse V-cycle message into h0_buf (3 storage buffers)
@compute @workgroup_size(64)
fn nedo_prolong(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_nedo.num_verts) { return; }
    let v_base = i * W;
    let c_base = cluster_id[i] * W;
    for (var o: u32 = 0u; o < W; o++) {
        h0_buf[v_base + o] += coarse_out[c_base + o];
    }
}

// STAGE 3: nedo_update (7 storage buffers)
var<workgroup> wg_pool_local: array<f32, 2048>;

@compute @workgroup_size(64)
fn nedo_update(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;
    let is_active = i < u_nedo.num_verts;

    var h_ln: array<f32, 32>;
    for (var c: u32 = 0u; c < W; c++) { h_ln[c] = 0.0; }

    if (is_active) {
        let start = csr_row_ptr[i];
        let end = csr_row_ptr[i + 1u];
        let inv_deg = 1.0 / f32(max(end - start, 1u));

        var m: array<f32, 32>;
        for (var c: u32 = 0u; c < W; c++) { m[c] = 0.0; }
        for (var e: u32 = start; e < end; e++) {
            let nb_base = csr_neighbors[e] * W;
            for (var c: u32 = 0u; c < W; c++) { m[c] += v_buf[nb_base + c]; }
        }
        for (var c: u32 = 0u; c < W; c++) { m[c] *= inv_deg; }

        let base = i * W;
        var r: array<f32, 32>;
        var r_mean = 0.0;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = h0_buf[base + o] + weights[OFF_PROJ_B + o];
            for (var k: u32 = 0u; k < W; k++) { acc += m[k] * weights[OFF_PROJ_W + k * W + o]; }
            r[o] = acc;
            r_mean += acc;
        }
        r_mean *= (1.0 / 32.0);
        var r_var = 0.0;
        for (var o: u32 = 0u; o < W; o++) { let d = r[o] - r_mean; r_var += d * d; }
        let r_inv_std = inverseSqrt(r_var * (1.0 / 32.0) + NORM_EPS);
        var r_ln: array<f32, 32>;
        for (var o: u32 = 0u; o < W; o++) { r_ln[o] = (r[o] - r_mean) * r_inv_std; }

        var mid: array<f32, 64>;
        for (var o: u32 = 0u; o < HIDDEN; o++) {
            var acc = weights[OFF_B3 + o];
            for (var k: u32 = 0u; k < W; k++) { acc += r_ln[k] * weights[OFF_W3 + k * HIDDEN + o]; }
            mid[o] = gelu(acc);
        }

        var h_out: array<f32, 32>;
        var h_mean = 0.0;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = r[o] + weights[OFF_B4 + o];
            for (var k: u32 = 0u; k < HIDDEN; k++) { acc += mid[k] * weights[OFF_W4 + k * W + o]; }
            h_out[o] = acc;
            h_mean += acc;
        }
        h_mean *= (1.0 / 32.0);
        var h_var = 0.0;
        for (var o: u32 = 0u; o < W; o++) { let d = h_out[o] - h_mean; h_var += d * d; }
        let h_inv_std = inverseSqrt(h_var * (1.0 / 32.0) + NORM_EPS);
        for (var o: u32 = 0u; o < W; o++) { h_ln[o] = (h_out[o] - h_mean) * h_inv_std; }

        var dh: array<f32, 32>;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = weights[OFF_D1_B + o];
            for (var k: u32 = 0u; k < W; k++) { acc += h_ln[k] * weights[OFF_D1_W + k * W + o]; }
            dh[o] = silu(acc);
        }
        var d3 = vec3<f32>(weights[OFF_D2_B], weights[OFF_D2_B + 1u], weights[OFF_D2_B + 2u]);
        for (var k: u32 = 0u; k < W; k++) {
            let v = dh[k];
            let row = OFF_D2_W + k * 4u;
            d3.x += v * weights[row];
            d3.y += v * weights[row + 1u];
            d3.z += v * weights[row + 2u];
        }
        dir_buf[i] = vec4<f32>(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0);
    }

    let pbase = tid * W;
    for (var c: u32 = 0u; c < W; c++) { wg_pool_local[pbase + c] = h_ln[c]; }
    workgroupBarrier();

    if (tid < W) {
        var sum = 0.0;
        for (var t: u32 = 0u; t < WG_SIZE; t++) { sum += wg_pool_local[t * W + tid]; }
        atomicAdd(&pool_acc[tid], i32(round(sum * POOL_SCALE)));
    }
}

// STAGE 4: nedo_finish (6 storage buffers)
var<workgroup> wg_next_scale: vec3<f32>;

@compute @workgroup_size(64)
fn nedo_finish(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let i = gid.x;

    if (tid == 0u) {
        let inv_n = 1.0 / (POOL_SCALE * f32(max(u_nedo.num_verts, 1u)));
        var pooled: array<f32, 32>;
        for (var c: u32 = 0u; c < W; c++) {
            pooled[c] = f32(atomicLoad(&pool_acc[c])) * inv_n;
        }
        var sh: array<f32, 32>;
        for (var o: u32 = 0u; o < W; o++) {
            var acc = weights[OFF_S1_B + o];
            for (var k: u32 = 0u; k < W; k++) { acc += pooled[k] * weights[OFF_S1_W + k * W + o]; }
            sh[o] = silu(acc);
        }
        var z = vec3<f32>(weights[OFF_S2_B], weights[OFF_S2_B + 1u], weights[OFF_S2_B + 2u]);
        for (var k: u32 = 0u; k < W; k++) {
            let v = sh[k];
            let row = OFF_S2_W + k * 4u;
            z.x += v * weights[row];
            z.y += v * weights[row + 1u];
            z.z += v * weights[row + 2u];
        }
        let ctrl = vec3<f32>(
            2.0 * safe_tanh(z.x * 0.5) - 1.0,
            2.0 * safe_tanh(z.y * 0.5) - 1.0,
            2.0 * safe_tanh(z.z * 0.5) - 1.0
        );
        let next_ls = clamp(log_scale[0].xyz + ctrl, vec3<f32>(MIN_LOG_SCALE), vec3<f32>(MAX_LOG_SCALE));
        if (wid.x == 0u) {
            log_scale[1] = vec4<f32>(next_ls, 0.0);
        }
        wg_next_scale = exp(next_ls);
    }
    workgroupBarrier();

    if (i < u_nedo.num_verts) {
        let free_mask = select(0.0, 1.0, raw_grad[i].w < 0.5);
        let d = dir_buf[i];
        update_out[i] = vec4<f32>(wg_next_scale * d.xyz * free_mask, free_mask);
    }
}
