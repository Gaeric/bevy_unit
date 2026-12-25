//! Experimental tinyNeDO v3 optimizer for the inertial, membrane and hinge energies.

#[cfg(test)]
mod gradient_test;
mod network;

use bevy::render::renderer::RenderDevice;
use bytemuck::{Pod, Zeroable};
use wgpu::{Buffer, BufferUsages, ComputePass, Device, util::DeviceExt};

use crate::{
    components::ClothVbdMaterial,
    debug::timing::{TickTiming, TimingStage},
    prepare::{
        TinyNedoGraph,
        vbd::{VbdIncident, VbdRestData},
    },
};

use super::{gpu::ClothBuffers, layout::Particle, tick::record_timed, vbd};
use network::NeuralNetwork;

// These are the storage records read by physics.wgsl. No VBD color schedule is uploaded.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Membrane {
    particles: [u32; 3],
    rest_area: f32,
    grad1: [f32; 2],
    grad2: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Hinge {
    particles: [u32; 4],
    rest_angle: f32,
    rest_edge_length: f32,
    padding: [u32; 2],
}

/// Shared WESL imports must stay on one line. Concatenation supplies the
/// dependencies in order; tinyNeDO keeps its own inertia and contact updates.
fn physics_source() -> String {
    let mut source = String::new();
    for module in [
        include_str!("../layout.wesl"),
        include_str!("../constraint_math.wesl"),
        include_str!("../vbd_energy.wesl"),
        include_str!("../vbd/energy/membrane.wesl"),
        include_str!("../vbd/energy/bending.wesl"),
        include_str!("physics.wgsl"),
    ] {
        for line in module.lines().filter(|line| !line.starts_with("import ")) {
            source.push_str(line);
            source.push('\n');
        }
    }
    source
}

fn storage_array<T: Pod>(device: &Device, label: &str, entries: &[T]) -> Buffer {
    // wgpu needs one complete element, even for a table with no incidents.
    let placeholder = [T::zeroed()];
    let entries = if entries.is_empty() {
        &placeholder
    } else {
        entries
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(entries),
        usage: BufferUsages::STORAGE,
    })
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
}

impl Kernel {
    fn new(
        device: &Device,
        module: &wgpu::ShaderModule,
        entry: &str,
        buffers: &[(u32, &Buffer)],
    ) -> Self {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self { pipeline, bindings }
    }

    fn record(&self, pass: &mut ComputePass<'_>, workgroups: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
}

pub(crate) struct NeuralCloth {
    pub(super) contacts: bevy::render::render_resource::Buffer,
    network: NeuralNetwork,
    predict: Kernel,
    clear_activity: Kernel,
    gather: Kernel,
    apply: Kernel,
    velocity: Kernel,
    workgroups: u32,
}

impl NeuralCloth {
    pub(crate) fn new(
        device: &RenderDevice,
        cloth: &ClothBuffers,
        rest: &VbdRestData,
        material: ClothVbdMaterial,
        contact_stiffness: f32,
        graph: &TinyNedoGraph,
    ) -> Result<Self, String> {
        let n = graph.cluster_id.len();
        if n == 0
            || rest.offsets.len() != n + 1
            || cloth.particles.size() != (n * size_of::<Particle>()) as u64
        {
            return Err(
                "tinyNeDO requires matching, nonempty graph, rest and particle buffers".into(),
            );
        }
        if cloth.previous_positions.size() != 32 * n as u64
            || cloth.velocities.size() != 16 * n as u64
        {
            return Err("tinyNeDO requires N velocities and 2*N substep positions".into());
        }
        if !material.is_valid() || material.membrane_damping != 0.0 || material.bend_damping != 0.0
        {
            return Err(
                "tinyNeDO requires finite nonnegative elastic coefficients and no material damping"
                    .into(),
            );
        }
        let limits = device.limits();
        let storage_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let contact_count = if contact_stiffness > 0.0 { n as u32 } else { 0 };
        let sizes = [
            cloth.previous_positions.size(),
            u64::from(contact_count.max(1)) * vbd::CONTACT_STRIDE,
            4 * rest.offsets.len() as u64 + 12 * rest.incidents.len() as u64,
            size_of::<Membrane>() as u64 * rest.membranes.len().max(1) as u64,
            size_of::<Hinge>() as u64 * rest.hinges.len().max(1) as u64,
        ];
        let workgroups = u32::try_from(n)
            .map_err(|_| "tinyNeDO vertex count exceeds u32")?
            .div_ceil(64);
        // gather_gradient uses eight storage + two uniform buffers, with the
        // sparse group-0 binding indices extending through needs_update (14).
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_uniform_buffers_per_shader_stage < 2
            || limits.max_bindings_per_bind_group < 15
            || limits.max_uniform_buffer_binding_size < cloth.step_params.size()
            || (limits.max_buffers_and_acceleration_structures_per_shader_stage != 0
                && limits.max_buffers_and_acceleration_structures_per_shader_stage < 10)
            || workgroups > limits.max_compute_workgroups_per_dimension
            || sizes.into_iter().any(|size| size > storage_limit)
        {
            return Err("tinyNeDO physics exceeds device buffer binding or dispatch limits".into());
        }

        let contacts = vbd::contact_records(device, contact_count);
        let device = device.wgpu_device();
        let network = NeuralNetwork::new(device, graph)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tinyNeDO cloth physics"),
            source: wgpu::ShaderSource::Wgsl(physics_source().into()),
        });
        let stage =
            |entry: &str, buffers: &[(u32, &Buffer)]| Kernel::new(device, &module, entry, buffers);
        let material = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tinyNeDO material"),
            contents: bytemuck::bytes_of(&[
                material.shear,
                material.area,
                material.bend,
                contact_stiffness,
            ]),
            usage: BufferUsages::UNIFORM,
        });
        // Pack CSR into one binding to leave room for contacts on eight-buffer devices.
        let mut topology = Vec::with_capacity(rest.offsets.len() + 3 * rest.incidents.len());
        topology.extend_from_slice(&rest.offsets);
        for &entry in &rest.incidents {
            topology.extend(match entry {
                VbdIncident::Membrane { element, corner } => [0, element, corner],
                VbdIncident::Hinge { element, corner } => [1, element, corner],
                VbdIncident::SoftAttachment { .. } => return Err("tinyNeDO does not support soft pins".into()),
                VbdIncident::Spring { .. } => return Err("tinyNeDO does not support springs".into()),
            });
        }
        let topology = storage_array(device, "tinyNeDO topology", &topology);
        let membranes: Vec<_> = rest
            .membranes
            .iter()
            .map(|tri| Membrane {
                particles: tri.particles,
                rest_area: tri.rest_area,
                grad1: tri.grad1,
                grad2: tri.grad2,
            })
            .collect();
        let membranes = storage_array(device, "tinyNeDO membranes", &membranes);
        let hinges: Vec<_> = rest
            .hinges
            .iter()
            .map(|hinge| Hinge {
                particles: hinge.particles,
                rest_angle: hinge.rest_angle,
                rest_edge_length: hinge.rest_edge_length,
                padding: [0; 2],
            })
            .collect();
        let hinges = storage_array(device, "tinyNeDO hinges", &hinges);
        let activity = storage_array(device, "tinyNeDO cloth gradient above roundoff", &[0u32]);

        // Optimizer history belongs to the cloth, not the substep.
        let predict = stage(
            "predict",
            &[
                (0, &cloth.step_params),
                (1, &cloth.particles),
                (2, &cloth.previous_positions),
                (3, &cloth.velocities),
                (4, &material),
                (6, &contacts),
            ],
        );
        let clear_activity = stage("clear_activity", &[(14, &activity)]);
        let gather = stage(
            "gather_gradient",
            &[
                (0, &cloth.step_params),
                (1, &cloth.particles),
                (2, &cloth.previous_positions),
                (4, &material),
                (5, &topology),
                (6, &contacts),
                (7, &membranes),
                (8, &hinges),
                (9, &network.grad),
                (14, &activity),
            ],
        );
        let apply = stage(
            "apply_and_accept",
            &[
                (0, &cloth.step_params),
                (1, &cloth.particles),
                (4, &material),
                (6, &contacts),
                (9, &network.grad),
                (10, &network.last_grad),
                (11, &network.last_update),
                (12, &network.log_scale),
                (13, &network.direction),
                (14, &activity),
            ],
        );
        let velocity = stage(
            "reconstruct_velocity",
            &[
                (0, &cloth.step_params),
                (1, &cloth.particles),
                (2, &cloth.previous_positions),
                (3, &cloth.velocities),
            ],
        );
        Ok(Self {
            contacts,
            network,
            predict,
            clear_activity,
            gather,
            apply,
            velocity,
            workgroups,
        })
    }

    /// Gather +dE/dx at the current positions, with fixed y in the second half
    /// of `cloth.previous_positions`. Does not move particles or advance history.
    pub(crate) fn record_gradient(&self, pass: &mut ComputePass<'_>) {
        self.clear_activity.record(pass, 1);
        self.gather.record(pass, self.workgroups);
    }

    /// One vec4 per vertex: (positive gradient, pin flag). Pins have zero xyz.
    #[cfg(test)]
    pub(crate) fn gradient_buffer(&self) -> &Buffer {
        &self.network.grad
    }

    pub(crate) fn predict(&self, pass: &mut ComputePass<'_>) {
        self.predict.record(pass, self.workgroups);
    }

    // The caller applies moving pins between prediction and the first gradient.
    pub(crate) fn solve(
        &self,
        pass: &mut ComputePass<'_>,
        iterations: u32,
        mut timing: Option<&mut TickTiming>,
    ) {
        for _ in 0..iterations {
            record_timed(timing.as_deref_mut(), pass, TimingStage::Gradient, |pass| {
                self.record_gradient(pass);
            });
            self.network.record(pass, timing.as_deref_mut());
            record_timed(timing.as_deref_mut(), pass, TimingStage::Apply, |pass| {
                self.apply.record(pass, self.workgroups);
            });
        }
    }

    pub(crate) fn reconstruct_velocity(&self, pass: &mut ComputePass<'_>) {
        self.velocity.record(pass, self.workgroups);
    }
}
