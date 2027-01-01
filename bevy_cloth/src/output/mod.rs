//! Render output data, binding preparation and mesh output command recording.

use bevy::{
    asset::AssetId,
    prelude::*,
    render::{
        Extract,
        mesh::{RenderMesh, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_resource::{
            Buffer, BufferInitDescriptor, BufferUsages, ComputePassDescriptor, PipelineCache,
            VertexFormat,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue},
        sync_world::RenderEntity,
    },
};
use bytemuck::{Pod, Zeroable};

pub(crate) mod bindings;
pub(crate) mod mapping;
pub(crate) mod pipeline;

use crate::{
    debug::timing::{OutputTiming, RenderTimings},
    prepare::PreparedCloth,
    solver::{gpu::ClothBuffers, pipeline::WORKGROUP_SIZE},
};

use self::{
    bindings::{ClothOutputBindGroup, ClothOutputBindGroupLayout},
    pipeline::ClothOutputPipeline,
};

/// Mesh output addressing; offsets and stride are in four-byte words.
#[repr(C)]
#[derive(Component, Clone, Copy, Pod, Zeroable)]
pub(crate) struct OutputVertexParams {
    pub vertex_start: u32,
    pub stride_words: u32,
    pub position_offset_words: u32,
    pub normal_offset_words: u32,
    pub vertex_count: u32,
    pub tangent_offset_words: u32,
    pub mapped: u32,
    _pad: u32,
}

impl OutputVertexParams {
    fn new(mesh: &RenderMesh, vertex_start: u32, mapped: bool) -> Self {
        let tangent_offset_words = if mapped {
            let layout = mesh
                .layout
                .0
                .get_layout(&[Mesh::ATTRIBUTE_TANGENT.at_shader_location(0)])
                .expect("split output requires TANGENT");
            let tangent = &layout.attributes[0];
            assert_eq!(tangent.format, VertexFormat::Float32x4);
            assert_eq!(tangent.offset % 4, 0);
            (tangent.offset / 4) as u32
        } else {
            0
        };
        let layout = mesh
            .layout
            .0
            .get_layout(&[
                Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
                Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            ])
            .expect("cloth output requires POSITION and NORMAL");

        let position = &layout.attributes[0];
        let normal = &layout.attributes[1];

        // The output shader writes each attribute as three f32 values.
        assert_eq!(position.format, VertexFormat::Float32x3);
        assert_eq!(normal.format, VertexFormat::Float32x3);
        assert_eq!(layout.array_stride % 4, 0);
        assert_eq!(position.offset % 4, 0);
        assert_eq!(normal.offset % 4, 0);
        assert!(layout.array_stride >= 12);
        assert!(position.offset <= layout.array_stride - 12);
        assert!(normal.offset <= layout.array_stride - 12);
        assert!(position.offset.abs_diff(normal.offset) >= 12);

        Self {
            vertex_start,
            stride_words: (layout.array_stride / 4) as u32,
            position_offset_words: (position.offset / 4) as u32,
            normal_offset_words: (normal.offset / 4) as u32,
            vertex_count: mesh.vertex_count,
            tangent_offset_words,
            mapped: mapped.into(),
            _pad: 0,
        }
    }
}

/// Output data buffers only; bindings and pipelines are managed separately.
#[derive(Component)]
pub(crate) struct ClothOutputBuffers {
    pub normal_offsets: Buffer,
    pub normal_pairs: Buffer,
    pub local_from_world: Buffer,
    pub vertex_params: Buffer,
    split: Buffer,
}

impl ClothOutputBuffers {
    fn new(
        device: &RenderDevice,
        prepared: &PreparedCloth,
        input: &ClothOutputInput,
        params: &OutputVertexParams,
    ) -> Self {
        Self {
            split: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("cloth split rest frames"),
                contents: prepared
                    .render_map
                    .as_ref()
                    .map_or(&[0; size_of::<mapping::SplitVertex>()][..], |map| {
                        bytemuck::cast_slice(&map.vertices)
                    }),
                usage: BufferUsages::STORAGE,
            }),
            normal_offsets: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd normal offsets"),
                contents: bytemuck::cast_slice(&prepared.normal_offsets),
                usage: BufferUsages::STORAGE,
            }),
            normal_pairs: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd normal pairs"),
                contents: bytemuck::cast_slice(&prepared.normal_pairs),
                usage: BufferUsages::STORAGE,
            }),
            local_from_world: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd output world to local"),
                contents: bytemuck::bytes_of(&input.local_from_world.to_cols_array_2d()),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            }),
            vertex_params: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd output vertex params"),
                contents: bytemuck::bytes_of(params),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            }),
        }
    }
}

/// Output inputs derived from Bevy's main-world components.
#[derive(Component)]
pub(crate) struct ClothOutputInput {
    pub mesh: AssetId<Mesh>,
    pub local_from_world: Mat4,
}

pub(crate) fn extract_output_inputs(
    mut commands: Commands,
    cloths: Extract<Query<(RenderEntity, &Mesh3d, &GlobalTransform, &PreparedCloth)>>,
    targets: Extract<Query<(&Mesh3d, &GlobalTransform)>>,
) {
    for (entity, mesh, transform, prepared) in &cloths {
        let input = if let Some(map) = &prepared.render_map {
            targets.get(map.target).ok().and_then(|(target, world)| {
                let local_from_world = world.to_matrix().inverse() * map.world_from_simulation;
                (target.id() == map.mesh && local_from_world.is_finite()).then_some(
                    ClothOutputInput {
                        mesh: map.mesh,
                        local_from_world,
                    },
                )
            })
        } else {
            Some(ClothOutputInput {
                mesh: mesh.id(),
                local_from_world: transform.to_matrix().inverse(),
            })
        };
        if let Some(input) = input {
            commands.entity(entity).insert(input);
        } else {
            // No stale writes or rigid receipts when the target disappears.
            commands
                .entity(entity)
                .remove::<(ClothOutputInput, ClothOutputBindGroup)>();
        }
    }
}

pub(crate) fn prepare_output_data(
    mut commands: Commands,
    device: Res<RenderDevice>,
    allocator: Res<MeshAllocator>,
    meshes: Res<RenderAssets<RenderMesh>>,
    cloths: Query<(Entity, &ClothOutputInput, &PreparedCloth), Without<ClothOutputBuffers>>,
) {
    for (entity, input, prepared) in &cloths {
        let Some(mesh) = meshes.get(input.mesh) else {
            continue;
        };
        let Some(slice) = allocator.mesh_vertex_slice(&input.mesh) else {
            continue;
        };

        let count = prepared
            .render_map
            .as_ref()
            .map_or(prepared.particles.len(), |map| map.vertices.len());
        let mapped = prepared.render_map.is_some();
        let limits = device.limits();
        let max_split =
            limits.max_storage_buffer_binding_size as usize / size_of::<mapping::SplitVertex>();
        let groups = mesh.vertex_count.div_ceil(WORKGROUP_SIZE);
        if mesh.vertex_count as usize != count
            || slice.range.len() != count
            || groups > limits.max_compute_workgroups_per_dimension
            || (mapped && count > max_split)
        {
            warn!(?entity, count, "invalid cloth output allocation");
            continue;
        }

        let params = OutputVertexParams::new(mesh, slice.range.start, mapped);
        let output_buffers = ClothOutputBuffers::new(&device, prepared, input, &params);

        commands.entity(entity).insert((output_buffers, params));
    }
}

pub(crate) fn update_output_params(
    queue: Res<RenderQueue>,
    allocator: Res<MeshAllocator>,
    mut cloths: Query<(
        &ClothOutputInput,
        &ClothOutputBuffers,
        &mut OutputVertexParams,
    )>,
) {
    for (input, output_buffers, mut params) in &mut cloths {
        queue.write_buffer(
            &output_buffers.local_from_world,
            0,
            bytemuck::bytes_of(&input.local_from_world.to_cols_array_2d()),
        );

        let Some(slice) = allocator.mesh_vertex_slice(&input.mesh) else {
            continue;
        };

        if params.vertex_start != slice.range.start {
            params.vertex_start = slice.range.start;

            queue.write_buffer(
                &output_buffers.vertex_params,
                0,
                bytemuck::bytes_of(&*params),
            );
        }
    }
}

/// Create output bindings once and rebuild them when the allocator replaces a buffer.
pub(crate) fn prepare_output_bind_groups(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    layout: Res<ClothOutputBindGroupLayout>,
    allocator: Res<MeshAllocator>,
    cloths: Query<(
        Entity,
        &ClothOutputInput,
        &ClothBuffers,
        &ClothOutputBuffers,
        &OutputVertexParams,
        Option<&ClothOutputBindGroup>,
    )>,
) {
    for (entity, input, cloth_buffers, output_buffers, params, binding) in &cloths {
        let Some(slice) = allocator
            .mesh_vertex_slice(&input.mesh)
            .filter(|slice| slice.range.len() == params.vertex_count as usize)
        else {
            if binding.is_some() {
                commands.entity(entity).remove::<ClothOutputBindGroup>();
            }
            continue;
        };

        if binding.is_some_and(|binding| binding.vertex_buffer == slice.buffer.id()) {
            continue;
        }

        if slice.buffer.size() > u64::from(device.limits().max_storage_buffer_binding_size) {
            warn!(
                ?entity,
                "XPBD output vertex buffer exceeds the storage binding size limit"
            );
            commands.entity(entity).remove::<ClothOutputBindGroup>();
            continue;
        }

        let binding =
            layout.create_bind_group(&device, &cache, cloth_buffers, output_buffers, slice.buffer);
        commands.entity(entity).insert(binding);
    }
}

/// Single-flight streams present the acknowledged state before the next solve;
/// ordinary cloths keep writing their latest state after simulation.
pub(crate) fn output_cloths<const BEFORE_SOLVE: bool>(
    mut context: RenderContext,
    cache: Res<PipelineCache>,
    pipeline: Res<ClothOutputPipeline>,
    allocator: Res<MeshAllocator>,
    cloths: Query<(
        Entity,
        &ClothOutputInput,
        &ClothOutputBindGroup,
        &OutputVertexParams,
        &crate::solver::tick::ClothSimulation,
        Option<&crate::ClothRigidSync>,
    )>,
    mut timings: Option<ResMut<RenderTimings>>,
) {
    let Some(output_pipeline) = cache.get_compute_pipeline(pipeline.output_mesh) else {
        return;
    };

    for (entity, input, binding, params, simulation, sync) in &cloths {
        if BEFORE_SOLVE != sync.is_some()
            || sync.is_some_and(|s| !s.visible(simulation.tick_cursor.unwrap_or(0)))
        {
            continue;
        }
        let Some(slice) = allocator.mesh_vertex_slice(&input.mesh) else {
            continue;
        };
        if binding.vertex_buffer != slice.buffer.id() || params.vertex_count == 0 {
            continue;
        }

        let sample = timings
            .as_deref_mut()
            .and_then(|timings| timings.begin_output(entity, context.render_device()));
        // Separate passes avoid overlapping writable slab bindings between cloths.
        let encoder = context.command_encoder();
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("xpbd cloth mesh output"),
                timestamp_writes: sample.as_ref().map(OutputTiming::writes),
            });
            pass.set_pipeline(output_pipeline);
            pass.set_bind_group(0, &binding.bind_group, &[]);
            pass.dispatch_workgroups(params.vertex_count.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        if let (Some(timings), Some(sample)) = (timings.as_deref_mut(), sample) {
            timings.finish_output(sample, encoder);
        }
    }
}
