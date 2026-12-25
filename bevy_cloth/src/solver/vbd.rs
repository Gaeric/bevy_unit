//! GPU prediction, normal contact candidates and colored vertex-block sweeps.

use bevy::{
    asset::load_embedded_asset,
    prelude::*,
    render::{
        render_resource::{
            BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            BindingResource, Buffer, BufferBinding, BufferDescriptor, BufferInitDescriptor,
            BufferUsages, CachedComputePipelineId, ComputePass, ComputePipeline,
            ComputePipelineDescriptor, DynamicBindGroupEntries, PipelineCache, ShaderStages,
            binding_types::{
                storage_buffer_read_only_sized, storage_buffer_sized, uniform_buffer_sized,
            },
        },
        renderer::RenderDevice,
    },
};
use bytemuck::{Pod, Zeroable};
use std::{mem::size_of, num::NonZeroU64};

use crate::{
    components::ClothVbdMaterial,
    prepare::{
        ConstraintColorRange,
        vbd::{RestSpring, VbdIncident, VbdRestData},
    },
};

use super::{
    bindings::ContactBindGroupLayout,
    gpu::{ClothBuffers, constraint_range_param_stride, pack_constraint_range_params},
    layout::{ConstraintRangeParams, Particle, StepParams},
    pipeline::WORKGROUP_SIZE,
};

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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Incident {
    kind: u32,
    element: u32,
    corner: u32,
}

// WGSL ContactRecord: 32-byte NormalContact + current and previous 8-byte winner keys.
pub(super) const CONTACT_STRIDE: u64 = 48;

pub(super) fn contact_records(device: &RenderDevice, count: u32) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("normal contact records"),
        size: u64::from(count.max(1)) * CONTACT_STRIDE,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl VbdPipelines {
    pub(super) fn contact_binding(
        &self,
        device: &RenderDevice,
        cache: &PipelineCache,
        cloth: &ClothBuffers,
        records: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(
            "normal contact candidates",
            &cache.get_bind_group_layout(&self.contact_layout),
            &BindGroupEntries::with_indices((
                (0, cloth.step_params.as_entire_binding()),
                (1, cloth.particles.as_entire_binding()),
                (12, records.as_entire_binding()),
            )),
        )
    }
}

pub(crate) enum VbdCollider<'a> {
    Static(&'a BindGroup),
    Skinned(&'a BindGroup),
}

#[derive(Clone, Copy)]
pub(crate) struct VbdContactPipelines<'a> {
    pub reset: &'a ComputePipeline,
    pub gather_static: &'a ComputePipeline,
    pub gather_skinned: &'a ComputePipeline,
}

struct SolvePipelines {
    layout: BindGroupLayoutDescriptor,
    base: CachedComputePipelineId,
    reinforced: CachedComputePipelineId,
    orthotropic: CachedComputePipelineId,
    orthotropic_reinforced: CachedComputePipelineId,
}

#[derive(Resource)]
pub(crate) struct VbdPipelines {
    predict_layout: BindGroupLayoutDescriptor,
    solve: SolvePipelines,
    spring_solve: Option<SolvePipelines>,
    contact_layout: BindGroupLayoutDescriptor,
    pub predict: CachedComputePipelineId,
    pub reset_contacts: CachedComputePipelineId,
    pub gather_contacts: CachedComputePipelineId,
    pub gather_skinned_contacts: CachedComputePipelineId,
    // Keep imported WESL modules resident for the lifetime of the pipelines.
    _energy_shaders: [Handle<Shader>; 9],
}

pub(crate) fn init_vbd_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    collider_layout: Res<ContactBindGroupLayout>,
) {
    // Keep XPBD available on devices that cannot bind the VBD solve layout.
    if device.limits().max_storage_buffers_per_shader_stage < 7 {
        return;
    }
    let step = uniform_buffer_sized(false, NonZeroU64::new(size_of::<StepParams>() as u64));
    let particles = storage_buffer_sized(false, NonZeroU64::new(size_of::<Particle>() as u64));
    let writable_vec4 = storage_buffer_sized(false, NonZeroU64::new(16));
    let read_storage = |size| storage_buffer_read_only_sized(false, NonZeroU64::new(size));
    let predict_layout = BindGroupLayoutDescriptor::new(
        "vbd prediction layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (step, particles, writable_vec4, read_storage(16)),
        ),
    );
    let solve_layout = BindGroupLayoutDescriptor::new(
        "vbd solve layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, step),
                (1, particles),
                (2, writable_vec4),
                (
                    5,
                    uniform_buffer_sized(
                        true,
                        NonZeroU64::new(size_of::<ConstraintRangeParams>() as u64),
                    ),
                ),
                (6, uniform_buffer_sized(false, NonZeroU64::new(48))),
                (7, read_storage(4)),
                (9, read_storage(size_of::<Incident>() as u64)),
                (10, read_storage(size_of::<Membrane>() as u64)),
                (11, read_storage(size_of::<Hinge>() as u64)),
                (
                    12,
                    storage_buffer_sized(false, NonZeroU64::new(CONTACT_STRIDE)),
                ),
            ),
        ),
    );
    let contact_layout = BindGroupLayoutDescriptor::new(
        "vbd contact candidates layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, step),
                (1, particles),
                (
                    12,
                    storage_buffer_sized(false, NonZeroU64::new(CONTACT_STRIDE)),
                ),
            ),
        ),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "vbd.wesl");
    let queue = |entry: &'static str, layout: Vec<BindGroupLayoutDescriptor>| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(entry.into()),
            layout,
            shader: shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let queue_solve = |layout: BindGroupLayoutDescriptor, springs: bool| {
        let variant = |fibers: bool, orthotropic: bool| {
            let mut label = String::from("solve_vbd_color");
            let mut shader_defs = Vec::new();
            if orthotropic {
                label.push_str("_orthotropic");
                shader_defs.push("VBD_ORTHOTROPIC".into());
            }
            if springs {
                label.push_str("_springs");
                shader_defs.push("VBD_SPRINGS".into());
            }
            if fibers {
                label.push_str("_fibers");
                shader_defs.push("VBD_FIBERS".into());
            }
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(label.into()),
                layout: vec![layout.clone()],
                shader: shader.clone(),
                shader_defs,
                entry_point: Some("solve_vbd_color".into()),
                ..default()
            })
        };
        SolvePipelines {
            base: variant(false, false),
            reinforced: variant(true, false),
            orthotropic: variant(false, true),
            orthotropic_reinforced: variant(true, true),
            layout,
        }
    };
    // Keep the seven-storage-buffer layout and shader for cloths without springs.
    let spring_solve = (device.limits().max_storage_buffers_per_shader_stage >= 8).then(|| {
        let mut layout = solve_layout.clone();
        layout.label = "vbd solve with springs".into();
        let extra = BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            ((13, read_storage(size_of::<RestSpring>() as u64)),),
        );
        layout.entries.extend_from_slice(&extra);
        queue_solve(layout, true)
    });
    commands.insert_resource(VbdPipelines {
        solve: queue_solve(solve_layout, false),
        spring_solve,
        predict: queue("predict_vbd", vec![predict_layout.clone()]),
        reset_contacts: queue("reset_vbd_contacts", vec![contact_layout.clone()]),
        gather_contacts: queue(
            "gather_vbd_contacts",
            vec![contact_layout.clone(), collider_layout.collider.clone()],
        ),
        gather_skinned_contacts: queue(
            "gather_vbd_skinned_contacts",
            vec![contact_layout.clone(), collider_layout.collider.clone()],
        ),
        predict_layout,
        contact_layout,
        _energy_shaders: [
            load_embedded_asset!(asset_server.as_ref(), "vbd_energy.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/inertia.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/spring.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/soft_attachment.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/membrane.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/orthotropic.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/fiber.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/bending.wesl"),
            load_embedded_asset!(asset_server.as_ref(), "vbd/energy/contact.wesl"),
        ],
    });
}

pub(crate) struct VbdBindings {
    pub predict: BindGroup,
    pub solve_pipeline: CachedComputePipelineId,
    solve: Option<BindGroup>,
    pub contacts: Option<BindGroup>,
    range_stride: u32,
}

impl VbdBindings {
    pub fn check_limits(
        device: &RenderDevice,
        rest: &VbdRestData,
        step: &StepParams,
        contact_stiffness: f32,
    ) -> Result<(), &'static str> {
        let limits = device.limits();
        if !rest.springs.is_empty() && limits.max_storage_buffers_per_shader_stage < 8 {
            return Err("VBD springs require eight compute storage bindings");
        }
        let particle_count = u64::from(step.particle_count);
        let schedule_words =
            rest.offsets.len() as u64 + rest.vertices.len() as u64 + 3 * rest.fibers.len() as u64;
        if schedule_words > u64::from(u32::MAX) {
            return Err("VBD vertex schedule and fiber data exceed u32 indexing");
        }
        let largest_storage = [
            rest.springs.len() as u64 * size_of::<RestSpring>() as u64,
            particle_count * 32 + u64::from(rest.soft_count) * 16, // x_n, y, soft targets
            schedule_words * 4,
            if contact_stiffness > 0.0 && !rest.colors.is_empty() {
                particle_count * CONTACT_STRIDE
            } else {
                CONTACT_STRIDE
            },
            rest.incidents.len() as u64 * size_of::<Incident>() as u64,
            rest.membranes.len() as u64 * size_of::<Membrane>() as u64,
            rest.hinges.len() as u64 * size_of::<Hinge>() as u64,
        ]
        .into_iter()
        .max()
        .unwrap_or_default();
        let range_bytes =
            rest.colors.len() as u64 * u64::from(constraint_range_param_stride(device));
        if particle_count == 0 {
            return Err("VBD requires at least one particle");
        }
        if largest_storage
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || range_bytes > limits.max_buffer_size.min(u64::from(u32::MAX))
            || step.particle_count.div_ceil(WORKGROUP_SIZE)
                > limits.max_compute_workgroups_per_dimension
        {
            return Err("VBD data exceed device storage, uniform offsets or dispatch limits");
        }
        Ok(())
    }

    pub fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        pipelines: &VbdPipelines,
        cloth: &ClothBuffers,
        rest: &VbdRestData,
        material: ClothVbdMaterial,
        contact_stiffness: f32,
    ) -> Self {
        let predict = device.create_bind_group(
            "vbd prediction bind group",
            &cache.get_bind_group_layout(&pipelines.predict_layout),
            &BindGroupEntries::sequential((
                cloth.step_params.as_entire_binding(),
                cloth.particles.as_entire_binding(),
                cloth.previous_positions.as_entire_binding(),
                cloth.velocities.as_entire_binding(),
            )),
        );
        let variants = if rest.springs.is_empty() {
            &pipelines.solve
        } else {
            pipelines
                .spring_solve
                .as_ref()
                .expect("spring binding support checked before upload")
        };
        let solve_layout = &variants.layout;
        let solve_pipeline = match (rest.orthotropic.is_some(), !rest.fibers.is_empty()) {
            (false, false) => variants.base,
            (false, true) => variants.reinforced,
            (true, false) => variants.orthotropic,
            (true, true) => variants.orthotropic_reinforced,
        };
        let range_stride = constraint_range_param_stride(device);
        let mut contacts = None;
        let solve = (!rest.colors.is_empty()).then(|| {
            let contact_enabled = contact_stiffness > 0.0;
            let count = (cloth.particles.size() / size_of::<Particle>() as u64) as u32;
            let contact_buffer = contact_records(device, if contact_enabled { count } else { 0 });
            if contact_enabled {
                contacts = Some(pipelines.contact_binding(device, cache, cloth, &contact_buffer));
            }
            let upload = |label, contents: &[u8], usage| {
                device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
            };
            let ranges = upload(
                "vbd color ranges",
                &pack_constraint_range_params(&rest.colors, range_stride as usize),
                BufferUsages::UNIFORM,
            );
            let [warp, weft, shear, coupling] = rest.orthotropic.unwrap_or_default();
            // Material words 6 and 7 index the read-only tail of binding 7.
            let fiber_offset = (rest.offsets.len() + rest.vertices.len()) as u32;
            let fiber_count = rest
                .fibers
                .len()
                .checked_div(rest.membranes.len())
                .unwrap_or(0);
            let material = upload(
                "vbd material",
                bytemuck::bytes_of(&[
                    material.shear.to_bits(),
                    material.area.to_bits(),
                    material.bend.to_bits(),
                    contact_stiffness.to_bits(),
                    material.membrane_damping.to_bits(),
                    material.bend_damping.to_bits(),
                    fiber_offset,
                    fiber_count as u32,
                    warp.to_bits(),
                    weft.to_bits(),
                    shear.to_bits(),
                    coupling.to_bits(),
                ]),
                BufferUsages::UNIFORM,
            );
            let vertex_schedule = upload_array(
                device,
                "vbd incident offsets, colored vertices and fibers",
                rest.offsets
                    .iter()
                    .chain(&rest.vertices)
                    .copied()
                    .chain(rest.fibers.iter().flatten().map(|x| x.to_bits())),
            );
            let incidents = upload_array(
                device,
                "vbd incidents",
                rest.incidents.iter().map(|&entry| match entry {
                    VbdIncident::Membrane { element, corner } => Incident {
                        kind: 0,
                        element,
                        corner,
                    },
                    VbdIncident::Hinge { element, corner } => Incident {
                        kind: 1,
                        element,
                        corner,
                    },
                    VbdIncident::SoftAttachment { element } => Incident {
                        kind: 3,
                        element,
                        corner: 0,
                    },
                    VbdIncident::Spring { element, corner } => Incident {
                        kind: 2,
                        element,
                        corner,
                    },
                }),
            );
            let membranes = upload_array(
                device,
                "vbd rest membranes",
                rest.membranes.iter().map(|entry| Membrane {
                    particles: entry.particles,
                    rest_area: entry.rest_area,
                    grad1: entry.grad1,
                    grad2: entry.grad2,
                }),
            );
            let hinges = upload_array(
                device,
                "vbd rest hinges",
                rest.hinges.iter().map(|entry| Hinge {
                    particles: entry.particles,
                    rest_angle: entry.rest_angle,
                    rest_edge_length: entry.rest_edge_length,
                    padding: [0; 2],
                }),
            );
            let mut entries = DynamicBindGroupEntries::new_with_indices((
                (0, cloth.step_params.as_entire_binding()),
                (1, cloth.particles.as_entire_binding()),
                (2, cloth.previous_positions.as_entire_binding()),
                (
                    5,
                    BindingResource::Buffer(BufferBinding {
                        buffer: &ranges,
                        offset: 0,
                        size: NonZeroU64::new(size_of::<ConstraintRangeParams>() as u64),
                    }),
                ),
                (6, material.as_entire_binding()),
                (7, vertex_schedule.as_entire_binding()),
                (9, incidents.as_entire_binding()),
                (10, membranes.as_entire_binding()),
                (11, hinges.as_entire_binding()),
                (12, contact_buffer.as_entire_binding()),
            ));
            let springs;
            if !rest.springs.is_empty() {
                springs = upload(
                    "vbd rest springs",
                    bytemuck::cast_slice(&rest.springs),
                    BufferUsages::STORAGE,
                );
                entries = entries.extend_with_indices(((13, springs.as_entire_binding()),));
            }
            device.create_bind_group(
                "vbd solve bind group",
                &cache.get_bind_group_layout(solve_layout),
                &entries,
            )
        });
        Self {
            predict,
            solve_pipeline,
            solve,
            contacts,
            range_stride,
        }
    }

}

impl VbdContactPipelines<'_> {
    /// Refresh one nearest record per vertex across all eligible meshes.
    pub fn record_contacts(
        self,
        pass: &mut ComputePass<'_>,
        binding: &BindGroup,
        colliders: &[VbdCollider<'_>],
        workgroups: u32,
    ) {
        // Always invalidate old records, even when the last collider disappeared.
        pass.set_pipeline(self.reset);
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        for collider in colliders {
            let (pipeline, binding) = match collider {
                VbdCollider::Static(binding) => (self.gather_static, *binding),
                VbdCollider::Skinned(binding) => (self.gather_skinned, *binding),
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, binding, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
    }

}

impl VbdBindings {
    /// The caller selects the solve pipeline. Later colors see earlier writes.
    pub fn record_colors(&self, pass: &mut ComputePass<'_>, colors: &[ConstraintColorRange]) {
        let Some(bind_group) = &self.solve else {
            return;
        };
        for (color, range) in colors.iter().enumerate() {
            pass.set_bind_group(0, bind_group, &[color as u32 * self.range_stride]);
            pass.dispatch_workgroups(range.count.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
    }
}

fn upload_array<T: Pod>(
    device: &RenderDevice,
    label: &str,
    entries: impl Iterator<Item = T>,
) -> Buffer {
    let mut entries: Vec<_> = entries.collect();
    // An empty array still needs a valid binding. No incident refers to this slot.
    if entries.is_empty() {
        entries.push(T::zeroed());
    }
    device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(&entries),
        usage: BufferUsages::STORAGE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn storage_layout_matches_vbd_shader() {
        assert_eq!(size_of::<RestSpring>(), 16);
        assert_eq!(offset_of!(RestSpring, rest_length), 8);
        assert_eq!(offset_of!(RestSpring, stiffness), 12);
        assert_eq!(size_of::<Membrane>(), 32);
        assert_eq!(offset_of!(Membrane, rest_area), 12);
        assert_eq!(offset_of!(Membrane, grad1), 16);
        assert_eq!(offset_of!(Membrane, grad2), 24);
        assert_eq!(size_of::<Hinge>(), 32);
        assert_eq!(offset_of!(Hinge, rest_angle), 16);
        assert_eq!(offset_of!(Hinge, rest_edge_length), 20);
        assert_eq!(size_of::<Incident>(), 12);
        assert_eq!(offset_of!(Incident, element), 4);
        assert_eq!(offset_of!(Incident, corner), 8);
    }
}
