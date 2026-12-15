//! Cached FP32 tinyNeDO v3 forward pass for one prepared cloth hierarchy.

use wgpu::{Buffer, BufferUsages, Device, ShaderModule, util::DeviceExt};

use super::{TickTiming, TimingStage, record_timed};
use crate::prepare::TinyNedoGraph;

#[path = "network_limits.rs"]
mod limits;

const WIDTH: u32 = 32;
const WORKGROUP: u32 = 64;
const WEIGHTS: &[u8; 53_536] = include_bytes!("vendor/tiny_nedo_v3_w32.f32.bin");
const FINE_SHADER: &str = include_str!("vendor/tiny_nedo_v2.wgsl");
const SUPER_SHADER: &str = include_str!("vendor/tiny_nedo_v3_super.wgsl");

/// Entry-point-specific auto layouts preserve the pinned shaders' sparse binding numbers.
#[derive(Debug)]
struct Stage {
    timing: TimingStage,
    pipeline: wgpu::ComputePipeline,
    groups: Vec<wgpu::BindGroup>,
    workgroups: u32,
}

impl Stage {
    fn new(
        device: &Device,
        module: &ShaderModule,
        timing: TimingStage,
        workgroups: u32,
        bindings: &[&[(u32, &Buffer)]],
    ) -> Self {
        let entry = timing.label();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut groups = Vec::with_capacity(bindings.len());
        for (index, group) in bindings.iter().enumerate() {
            let entries: Vec<_> = group
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &pipeline.get_bind_group_layout(index as u32),
                entries: &entries,
            }));
        }
        Self {
            timing,
            pipeline,
            groups,
            workgroups,
        }
    }
}

/// All external vector buffers are packed vec4<f32>; grad.w is the pin flag.
/// A forward reads log_scale[0] and writes log_scale[1]. The caller owns history
/// promotion across iterations and substeps, and suppresses updates at rest.
#[derive(Debug)]
pub(crate) struct NeuralNetwork {
    pub(crate) grad: Buffer,
    pub(crate) last_grad: Buffer,
    pub(crate) last_update: Buffer,
    pub(crate) log_scale: Buffer,
    pub(crate) update: Buffer,
    stages: Vec<Stage>,
}

impl NeuralNetwork {
    pub(crate) fn new(device: &Device, graph: &TinyNedoGraph) -> Result<Self, String> {
        let limits::Shape {
            vertices,
            clusters,
            supers,
        } = limits::Shape::checked(graph, &device.limits())?;
        let wg_v = vertices.div_ceil(WORKGROUP);
        let wg_c = clusters.div_ceil(WORKGROUP);
        let wg_s = supers.div_ceil(WORKGROUP);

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
        let params = uniform("nedo params", [vertices, wg_v, clusters, 0]);
        let super_params = uniform("nedo super params", [clusters, supers, 0, 0]);
        let weights = upload("nedo FP32 weights", WEIGHTS, storage);
        let map = |label, ids: &[u32]| upload(label, bytemuck::cast_slice(ids), storage);
        let inv = |label, sizes: &[f32]| upload(label, bytemuck::cast_slice(sizes), storage);
        let rows = map("nedo rows", &graph.rows);
        let neighbors = map("nedo neighbors", &graph.neighbors);
        let cluster_id = map("nedo cluster id", &graph.cluster_id);
        let cluster_inv = inv("nedo inverse cluster size", &graph.cluster_inv);
        let coarse_rows = map("nedo coarse rows", &graph.coarse_rows);
        let coarse_neighbors = map("nedo coarse neighbors", &graph.coarse_neighbors);
        let super_id = map("nedo super id", &graph.super_id);
        let super_inv = inv("nedo inverse super size", &graph.super_inv);
        let super_rows = map("nedo super rows", &graph.super_rows);
        let super_neighbors = map("nedo super neighbors", &graph.super_neighbors);

        let grad = allocate("nedo grad", vertices * 4, io);
        let last_grad = allocate("nedo last grad", vertices * 4, io);
        let last_update = allocate("nedo last update", vertices * 4, io);
        let update = allocate("nedo update", vertices * 4, io);
        let z = 1e-4_f32.ln();
        let log_scale = upload(
            "nedo log scale (current, next)",
            bytemuck::cast_slice(&[z, z, z, 0.0, z, z, z, 0.0]),
            io,
        );
        let raw = allocate("nedo raw grad", vertices * 4, storage);
        let stats = allocate("nedo reduce stats", wg_v * 4, storage);
        let h0 = allocate("nedo h0", vertices * WIDTH, storage);
        let v = allocate("nedo v", vertices * WIDTH, storage);
        let dir = allocate("nedo dir", vertices * 4, storage);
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
        let nedo = shader("tiny_nedo_v2", FINE_SHADER);
        let super_nedo = shader("tiny_nedo_v3_super", SUPER_SHADER);
        let fine = |entry, count, bindings: &[&[(u32, &Buffer)]]| {
            Stage::new(device, &nedo, entry, count, bindings)
        };
        let upper = |entry, count, bindings: &[&[(u32, &Buffer)]]| {
            Stage::new(device, &super_nedo, entry, count, bindings)
        };
        // Bind groups retain the weights, graph and scratch allocations.
        let stages = vec![
            // reduce clears pool (32 lanes even for N=1) and every C*32 entry
            // in strides of wg_v*64. Do not derive num_reduce_parts from C.
            fine(
                TimingStage::Reduce,
                wg_v,
                &[
                    &[(0, &params)],
                    &[(0, &grad), (1, &raw)],
                    &[(0, &stats), (4, &pool), (5, &coarse_acc)],
                ],
            ),
            fine(
                TimingStage::Encode,
                wg_v,
                &[
                    &[(0, &params), (1, &weights)],
                    &[
                        (1, &raw),
                        (2, &last_grad),
                        (3, &last_update),
                        (4, &log_scale),
                    ],
                    &[(0, &stats), (1, &h0), (2, &v)],
                ],
            ),
            fine(
                TimingStage::Restrict,
                wg_v,
                &[
                    &[(0, &params), (4, &cluster_id)],
                    &[],
                    &[(2, &v), (5, &coarse_acc)],
                ],
            ),
            fine(
                TimingStage::Coarse1,
                wg_c,
                &[
                    &[
                        (0, &params),
                        (1, &weights),
                        (5, &cluster_inv),
                        (6, &coarse_rows),
                        (7, &coarse_neighbors),
                    ],
                    &[],
                    &[(5, &coarse_acc), (6, &coarse_h)],
                ],
            ),
            upper(
                TimingStage::SuperClear,
                (supers * WIDTH).div_ceil(WORKGROUP),
                &[&[(0, &super_params)], &[(1, &super_acc)]],
            ),
            upper(
                TimingStage::SuperRestrict,
                wg_c,
                &[
                    &[(0, &super_params), (2, &super_id)],
                    &[(0, &coarse_h), (1, &super_acc)],
                ],
            ),
            upper(
                TimingStage::SuperHop1,
                wg_s,
                &[
                    &[
                        (0, &super_params),
                        (1, &weights),
                        (3, &super_inv),
                        (4, &super_rows),
                        (5, &super_neighbors),
                    ],
                    &[(1, &super_acc), (2, &super_h)],
                ],
            ),
            upper(
                TimingStage::SuperHop2,
                wg_s,
                &[
                    &[
                        (0, &super_params),
                        (1, &weights),
                        (4, &super_rows),
                        (5, &super_neighbors),
                    ],
                    &[(2, &super_h), (3, &super_out)],
                ],
            ),
            upper(
                TimingStage::SuperProlong,
                wg_c,
                &[
                    &[(0, &super_params), (2, &super_id)],
                    &[(0, &coarse_h), (3, &super_out)],
                ],
            ),
            fine(
                TimingStage::Coarse2,
                wg_c,
                &[
                    &[
                        (0, &params),
                        (1, &weights),
                        (6, &coarse_rows),
                        (7, &coarse_neighbors),
                    ],
                    &[],
                    &[(6, &coarse_h), (7, &coarse_out)],
                ],
            ),
            fine(
                TimingStage::Prolong,
                wg_v,
                &[
                    &[(0, &params), (4, &cluster_id)],
                    &[],
                    &[(1, &h0), (7, &coarse_out)],
                ],
            ),
            fine(
                TimingStage::Update,
                wg_v,
                &[
                    &[(0, &params), (1, &weights), (2, &rows), (3, &neighbors)],
                    &[],
                    &[(1, &h0), (2, &v), (3, &dir), (4, &pool)],
                ],
            ),
            fine(
                TimingStage::Finish,
                wg_v,
                &[
                    &[(0, &params), (1, &weights)],
                    &[(1, &raw), (4, &log_scale), (5, &update)],
                    &[(3, &dir), (4, &pool)],
                ],
            ),
        ];
        Ok(Self {
            grad,
            last_grad,
            last_update,
            log_scale,
            update,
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
                pass.set_pipeline(&stage.pipeline);
                for (index, group) in stage.groups.iter().enumerate() {
                    pass.set_bind_group(index as u32, group, &[]);
                }
                pass.dispatch_workgroups(stage.workgroups, 1, 1);
            });
        }
    }
}

#[cfg(test)]
#[path = "network_test.rs"]
mod tests;
