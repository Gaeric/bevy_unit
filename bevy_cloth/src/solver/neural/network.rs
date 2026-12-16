//! Cached tinyNeDO v3 forward pass. Activations and history stay in FP32.

use wgpu::{Buffer, BufferUsages, Device, util::DeviceExt};

use super::{Kernel, TickTiming, TimingStage, record_timed};
use crate::prepare::TinyNedoGraph;

#[path = "network_limits.rs"]
mod limits;

const WIDTH: u32 = 32;
const WORKGROUP: u32 = 64;
const FP32_WEIGHTS: &[u8; 53_536] = include_bytes!("vendor/tiny_nedo_v3_w32.f32.bin");

struct Stage {
    timing: TimingStage,
    kernel: Kernel,
    workgroups: u32,
}

/// Invert a validated child -> parent map once, preserving child order within each row.
fn membership(ids: &[u32], parents: u32) -> (Vec<u32>, Vec<u32>) {
    let mut rows = vec![0; parents as usize + 1];
    for &parent in ids {
        rows[parent as usize + 1] += 1;
    }
    for i in 1..rows.len() {
        rows[i] += rows[i - 1];
    }
    let mut next = rows.clone();
    let mut children = vec![0; ids.len()];
    for (child, &parent) in ids.iter().enumerate() {
        let offset = &mut next[parent as usize];
        children[*offset as usize] = child as u32;
        *offset += 1;
    }
    (rows, children)
}

/// All external vector buffers are packed vec4<f32>; grad.w is the pin flag.
/// A forward reads log_scale[0], writes the next log to [1] and exp(next) to [2].
/// Apply owns promotion and suppresses updates at rest.
pub(crate) struct NeuralNetwork {
    pub(crate) grad: Buffer,
    pub(crate) last_grad: Buffer,
    pub(crate) last_update: Buffer,
    pub(crate) log_scale: Buffer,
    pub(crate) direction: Buffer,
    stages: Vec<Stage>,
}

impl NeuralNetwork {
    pub(crate) fn new(device: &Device, graph: &TinyNedoGraph) -> Result<Self, String> {
        let limits::Shape {
            vertices,
            clusters,
            supers,
        } = limits::Shape::checked(graph, &device.limits())?;
        let blocks = vertices.div_ceil(WORKGROUP);
        // Graph hops distribute each feature row across WIDTH invocations.
        let coarse_groups = (clusters * WIDTH).div_ceil(WORKGROUP);
        let super_groups = (supers * WIDTH).div_ceil(WORKGROUP);

        let storage = BufferUsages::STORAGE;
        let io = storage | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let upload = |label, bytes: &[u8], usage| {
            // An empty CSR edge list still needs a bindable array<u32>.
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if bytes.is_empty() { &[0; 4] } else { bytes },
                usage,
            })
        };
        let uniform = |label, words: [u32; 4]| {
            upload(label, bytemuck::cast_slice(&words), BufferUsages::UNIFORM)
        };
        // No CPU payload for scratch/history. wgpu supplies zeros on first use.
        let allocate = |label, words: u32, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(words) * 4,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = uniform("nedo shape", [vertices, blocks, clusters, supers]);
        let weights = upload("nedo weights", FP32_WEIGHTS, storage);
        let map = |label, ids: &[u32]| upload(label, bytemuck::cast_slice(ids), storage);
        let members = |ids: &[u32], parents| {
            let (offsets, children) = membership(ids, parents);
            (
                map("nedo member offsets", &offsets),
                map("nedo members", &children),
            )
        };
        let rows = map("nedo rows", &graph.rows);
        let neighbors = map("nedo neighbors", &graph.neighbors);
        let cluster_id = map("nedo cluster id", &graph.cluster_id);
        let (cluster_offsets, cluster_members) = members(&graph.cluster_id, clusters);
        let coarse_rows = map("nedo coarse rows", &graph.coarse_rows);
        let coarse_neighbors = map("nedo coarse neighbors", &graph.coarse_neighbors);
        let super_id = map("nedo super id", &graph.super_id);
        let (super_offsets, super_members) = members(&graph.super_id, supers);
        let super_rows = map("nedo super rows", &graph.super_rows);
        let super_neighbors = map("nedo super neighbors", &graph.super_neighbors);

        let grad = allocate("nedo grad", vertices * 4, io);
        let last_grad = allocate("nedo last grad", vertices * 4, io);
        let last_update = allocate("nedo last update", vertices * 4, io);
        let direction = allocate("nedo direction", vertices * 4, io);
        let z = 1e-4_f32.ln();
        let log_scale = upload(
            "nedo log scales and next multiplier",
            bytemuck::cast_slice(&[z, z, z, 0.0, z, z, z, 0.0, 0.0, 0.0, 0.0, 0.0]),
            io,
        );
        let stats = allocate("nedo reduce stats", blocks * 4, storage);
        let normalization = allocate("nedo normalization", 4, storage);
        let h0 = allocate("nedo h0 then pool input", vertices * WIDTH, storage);
        let v = allocate("nedo v", vertices * WIDTH, storage);
        let pool = allocate("nedo pool", WIDTH, storage);
        let coarse_acc = allocate("nedo coarse accumulator", clusters * WIDTH, storage);
        let coarse_h = allocate("nedo coarse h", clusters * WIDTH, storage);
        let coarse_out = allocate("nedo coarse out", clusters * WIDTH, storage);
        let super_acc = allocate("nedo super accumulator", supers * WIDTH, storage);
        let super_h = allocate("nedo super h", supers * WIDTH, storage);
        let super_out = allocate("nedo super out", supers * WIDTH, storage);

        let shader = |label, source: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let fine = shader("nedo fine", include_str!("fine.wgsl"));
        let graph_hop = shader("nedo hierarchy", include_str!("hop.wgsl"));
        let stage = |module, timing: TimingStage, workgroups, bindings: &[(u32, &Buffer)]| Stage {
            timing,
            kernel: Kernel::new(device, module, timing.label(), bindings),
            workgroups,
        };
        // Bind groups retain the weights, graph and scratch allocations.
        let stages = vec![
            stage(
                &fine,
                TimingStage::Reduce,
                blocks,
                &[(0, &params), (2, &grad), (6, &stats)],
            ),
            stage(
                &fine,
                TimingStage::Rms,
                1,
                &[
                    (0, &params),
                    (5, &log_scale),
                    (6, &stats),
                    (7, &normalization),
                    (15, &pool),
                ],
            ),
            stage(
                &fine,
                TimingStage::Encode,
                blocks,
                &[
                    (0, &params),
                    (1, &weights),
                    (2, &grad),
                    (3, &last_grad),
                    (4, &last_update),
                    (7, &normalization),
                    (8, &h0),
                    (9, &v),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::Restrict,
                coarse_groups,
                &[
                    (0, &params),
                    (2, &cluster_offsets),
                    (3, &cluster_members),
                    (4, &v),
                    (5, &coarse_acc),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::Coarse1,
                coarse_groups,
                &[
                    (0, &params),
                    (1, &weights),
                    (2, &coarse_rows),
                    (3, &coarse_neighbors),
                    (4, &coarse_acc),
                    (5, &coarse_h),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::SuperRestrict,
                super_groups,
                &[
                    (0, &params),
                    (2, &super_offsets),
                    (3, &super_members),
                    (4, &coarse_h),
                    (5, &super_acc),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::SuperHop1,
                super_groups,
                &[
                    (0, &params),
                    (1, &weights),
                    (2, &super_rows),
                    (3, &super_neighbors),
                    (4, &super_acc),
                    (5, &super_h),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::SuperHop2,
                super_groups,
                &[
                    (0, &params),
                    (1, &weights),
                    (2, &super_rows),
                    (3, &super_neighbors),
                    (4, &super_h),
                    (5, &super_out),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::SuperProlong,
                coarse_groups,
                &[
                    (0, &params),
                    (3, &super_id),
                    (4, &super_out),
                    (5, &coarse_h),
                ],
            ),
            stage(
                &graph_hop,
                TimingStage::Coarse2,
                coarse_groups,
                &[
                    (0, &params),
                    (1, &weights),
                    (2, &coarse_rows),
                    (3, &coarse_neighbors),
                    (4, &coarse_h),
                    (5, &coarse_out),
                ],
            ),
            stage(
                &fine,
                TimingStage::Update,
                blocks,
                &[
                    (0, &params),
                    (1, &weights),
                    (8, &h0),
                    (9, &v),
                    (10, &rows),
                    (11, &neighbors),
                    (12, &cluster_id),
                    (13, &coarse_out),
                    (14, &direction),
                ],
            ),
            stage(
                &fine,
                TimingStage::Pool,
                blocks,
                &[(0, &params), (8, &h0), (15, &pool)],
            ),
            stage(
                &fine,
                TimingStage::Finish,
                1,
                &[(0, &params), (1, &weights), (5, &log_scale), (15, &pool)],
            ),
        ];
        Ok(Self {
            grad,
            last_grad,
            last_update,
            log_scale,
            direction,
            stages,
        })
    }

    pub(crate) fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        mut timing: Option<&mut TickTiming>,
    ) {
        for stage in &self.stages {
            record_timed(timing.as_deref_mut(), pass, stage.timing, |pass| {
                stage.kernel.record(pass, stage.workgroups);
            });
        }
    }
}

#[cfg(test)]
#[path = "network_test.rs"]
mod tests;
