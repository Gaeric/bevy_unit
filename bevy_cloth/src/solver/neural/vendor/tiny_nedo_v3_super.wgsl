// ============================================================================
// Tiny-NeDO v3 — Level-2 Ultra-Coarse Super-Cluster V-Cycle Extension (WGSL)
// ============================================================================
// Slots cleanly between `nedo_coarse1` and `nedo_coarse2`, reading offsets
// 11272..13383 from `tiny_nedo_v3_w32.{f16,f32}.bin` (+4.2 KB FP16!).
// Works identically on BOTH `shader-f16` (is_f16 = 1, `unpack2x16float`) and
// portable `f32` (is_f16 = 0, `bitcast<f32>`) devices with <= 6 storage buffers.
// ============================================================================

const W: u32 = 32u;
const WG_SIZE: u32 = 64u;
const POOL_SCALE: f32 = 4096.0;
const OFF_WS1_W: u32 = 11272u;
const OFF_WS2_W: u32 = 12328u;

struct SuperParams {
    num_clusters: u32,
    num_supers: u32,
    is_f16: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> sp: SuperParams;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> super_id: array<u32>;         // [C1] -> super index in [0, C2)
@group(0) @binding(3) var<storage, read> super_inv_size: array<f32>;   // [C2]
@group(0) @binding(4) var<storage, read> super_row_ptr: array<u32>;    // [C2 + 1]
@group(0) @binding(5) var<storage, read> super_neighbors: array<u32>;

@group(1) @binding(0) var<storage, read_write> coarse_h: array<f32>;         // [C1 * 32]
@group(1) @binding(1) var<storage, read_write> super_acc: array<atomic<i32>>;// [C2 * 32]
@group(1) @binding(2) var<storage, read_write> super_h: array<f32>;          // [C2 * 32]
@group(1) @binding(3) var<storage, read_write> super_out: array<f32>;        // [C2 * 32]

fn read_w(idx: u32) -> f32 {
    if (sp.is_f16 != 0u) {
        let pair = unpack2x16float(weights_u32[idx >> 1u]);
        return select(pair.y, pair.x, (idx & 1u) == 0u);
    }
    return bitcast<f32>(weights_u32[idx]);
}

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }

@compute @workgroup_size(64)
fn super_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < sp.num_supers * W) {
        atomicStore(&super_acc[i], 0);
    }
}

@compute @workgroup_size(64)
fn super_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= sp.num_clusters) { return; }
    let sid = super_id[c];
    let cb = c * W;
    let sb = sid * W;
    for (var o: u32 = 0u; o < W; o++) {
        atomicAdd(&super_acc[sb + o], i32(round(coarse_h[cb + o] * POOL_SCALE)));
    }
}

@compute @workgroup_size(64)
fn super_hop1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= sp.num_supers) { return; }
    let st = super_row_ptr[s];
    let en = super_row_ptr[s + 1u];
    let inv_d = 1.0 / f32(max(en - st, 1u));
    var sm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { sm[o] = 0.0; }
    for (var e: u32 = st; e < en; e++) {
        let nb = super_neighbors[e];
        let sc = super_inv_size[nb] / POOL_SCALE;
        let nbb = nb * W;
        for (var o: u32 = 0u; o < W; o++) {
            sm[o] += f32(atomicLoad(&super_acc[nbb + o])) * sc;
        }
    }
    for (var o: u32 = 0u; o < W; o++) { sm[o] *= inv_d; }

    let ob = s * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = read_w(OFF_WS1_W + 1024u + o);
        for (var k: u32 = 0u; k < W; k++) {
            acc += sm[k] * read_w(OFF_WS1_W + k * W + o);
        }
        super_h[ob + o] = silu(acc);
    }
}

@compute @workgroup_size(64)
fn super_hop2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= sp.num_supers) { return; }
    let st = super_row_ptr[s];
    let en = super_row_ptr[s + 1u];
    let inv_d = 1.0 / f32(max(en - st, 1u));
    var sm: array<f32, 32>;
    for (var o: u32 = 0u; o < W; o++) { sm[o] = 0.0; }
    for (var e: u32 = st; e < en; e++) {
        let nbb = super_neighbors[e] * W;
        for (var o: u32 = 0u; o < W; o++) { sm[o] += super_h[nbb + o]; }
    }
    for (var o: u32 = 0u; o < W; o++) { sm[o] *= inv_d; }

    let ob = s * W;
    for (var o: u32 = 0u; o < W; o++) {
        var acc = read_w(OFF_WS2_W + 1024u + o);
        for (var k: u32 = 0u; k < W; k++) {
            acc += sm[k] * read_w(OFF_WS2_W + k * W + o);
        }
        super_out[ob + o] = acc;
    }
}

@compute @workgroup_size(64)
fn super_prolong(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= sp.num_clusters) { return; }
    let cb = c * W;
    let sb = super_id[c] * W;
    for (var o: u32 = 0u; o < W; o++) {
        coarse_h[cb + o] += super_out[sb + o];
    }
}
