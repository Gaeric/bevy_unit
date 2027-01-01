//! One shared rigid frame for XPBD pins and normal-only mesh contacts.

use bevy::{
    asset::load_embedded_asset,
    prelude::*,
    render::{
        RenderApp,
        extract_component::ExtractComponent,
        render_resource::{
            BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            BindingResource, Buffer, BufferBinding, BufferDescriptor, BufferUsages,
            CachedComputePipelineId, ComputePipelineDescriptor, PipelineCache, ShaderStages,
            binding_types::uniform_buffer_sized,
        },
        renderer::{RenderDevice, RenderQueue},
    },
};
use std::{
    num::NonZeroU64,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use super::{attachments::AttachmentPipeline, bindings::ContactBindGroupLayout};

/// Opt-in XPBD pose stream. All dynamic pin targets and matching rigid colliders
/// stay in a common stationary reference frame. Each entry maps that frame to
/// world space at a substep endpoint. No external friction or skinned colliders.
/// Submit exactly one full tick per increment of `sequence`, starting paused at 0.
/// This stream replaces FixedUpdate requests for this instance only.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
#[extract_component_filter(Changed<ClothRigidBatch>)]
pub struct ClothRigidBatch {
    pub sequence: u64,
    pub poses: Vec<Isometry3d>,
}

/// Optional single-flight mailbox. Spawn a fresh one with each rigid batch.
/// Extraction copies the presentation cursor but shares the recording receipt.
/// Never clone across cloths. Hold each request until recorded. Present its
/// matching pose before (or in the same frame as) submitting the next one.
#[derive(Component, Clone, Default, ExtractComponent)]
#[extract_app(RenderApp)]
#[extract_component_filter(Changed<ClothRigidSync>)]
pub struct ClothRigidSync {
    recorded: Arc<AtomicU64>,
    presented: u64,
}

impl ClothRigidSync {
    /// Last tick encoded by the render world, NOT a GPU fence or a readback.
    pub fn recorded(&self) -> u64 {
        self.recorded.load(Ordering::Acquire)
    }

    /// Publish with the matching character pose. No speculative mesh writes.
    pub fn present(&mut self, sequence: u64) -> bool {
        if self.recorded() != sequence || sequence < self.presented {
            return false;
        }
        self.presented = sequence;
        true
    }

    pub(crate) fn visible(&self, cursor: u64) -> bool {
        self.presented == cursor
    }

    pub(crate) fn acknowledge(&self, cursor: u64) {
        self.recorded.store(cursor, Ordering::Release);
    }
}

impl ClothRigidBatch {
    pub(crate) fn follows(&self, cursor: u64) -> bool {
        cursor.checked_add(1) == Some(self.sequence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_without_double_record_or_early_presentation() {
        let mut main = ClothRigidSync::default();
        let render = main.clone();
        let mut batch = ClothRigidBatch {
            sequence: 1,
            poses: vec![Isometry3d::IDENTITY],
        };
        let mut cursor = 0;
        for ready in [false, false, true, true] {
            if !ready {
                assert!(batch.follows(cursor));
                assert!(!main.present(1));
            } else if batch.follows(cursor) {
                cursor += 1;
                render.acknowledge(cursor);
            }
        }
        assert_eq!(cursor, 1);
        assert!(!render.visible(1));
        assert!(main.present(1));
        assert!(main.clone().visible(1));
        batch.sequence = 3;
        assert!(!batch.follows(cursor));
        assert!(!main.present(3));
        assert!(!main.present(0));
        assert_eq!(ClothRigidSync::default().recorded(), 0);
    }
}

#[derive(Resource)]
pub(crate) struct BatchPipelines {
    layout: BindGroupLayoutDescriptor,
    pub pins: CachedComputePipelineId,
    pub contact: CachedComputePipelineId,
}

pub(crate) fn init(
    mut commands: Commands,
    server: Res<AssetServer>,
    cache: Res<PipelineCache>,
    pins: Res<AttachmentPipeline>,
    contact: Res<ContactBindGroupLayout>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "rigid frame",
        &BindGroupLayoutEntries::single(
            ShaderStages::COMPUTE,
            uniform_buffer_sized(true, NonZeroU64::new(64)),
        ),
    );
    let queue = |shader, entry: &'static str, mut groups: Vec<BindGroupLayoutDescriptor>| {
        groups.push(layout.clone());
        ComputePipelineDescriptor {
            label: Some(entry.into()),
            shader,
            layout: groups,
            entry_point: Some(entry.into()),
            shader_defs: vec!["RIGID_BATCH".into()],
            ..default()
        }
    };
    let contact = queue(
        load_embedded_asset!(server.as_ref(), "contact.wesl"),
        "rigid_contact",
        vec![contact.cloth.clone(), contact.collider.clone()],
    );
    let contact = cache.queue_compute_pipeline(contact);
    commands.insert_resource(BatchPipelines {
        pins: cache.queue_compute_pipeline(queue(
            load_embedded_asset!(server.as_ref(), "attachments.wesl"),
            "rigid_pins",
            vec![pins.layout.clone()],
        )),
        contact,
        layout,
    });
}

#[derive(Component)]
pub(crate) struct GpuBatch {
    buffer: Buffer,
    pub binding: BindGroup,
    pub stride: u32,
    pub sequence: u64,
}

pub(crate) fn upload(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    pipeline: Res<BatchPipelines>,
    mut cloths: Query<(
        Entity,
        Ref<ClothRigidBatch>,
        &crate::ClothStepSettings,
        Option<&mut GpuBatch>,
    )>,
) {
    let stride = device.limits().min_uniform_buffer_offset_alignment.max(64);
    for (entity, batch, settings, gpu) in &mut cloths {
        if !batch.is_changed() && gpu.is_some() {
            continue;
        }
        let count = batch.poses.len();
        if count != settings.substeps as usize || !(1..=64).contains(&count) {
            warn!(?entity, "rigid batch needs one pose per substep (1..=64)");
            continue;
        }
        let capacity = count * stride as usize;
        let mut bytes = vec![0; capacity];
        let mut valid = true;
        for (pose, slot) in batch
            .poses
            .iter()
            .zip(bytes.chunks_exact_mut(stride as usize))
        {
            if !pose.rotation.is_normalized() || !pose.translation.is_finite() {
                valid = false;
                break;
            }
            let matrix = Mat4::from_rotation_translation(pose.rotation, pose.translation.into());
            slot[..64].copy_from_slice(bytemuck::bytes_of(&matrix.to_cols_array()));
        }
        if !valid {
            warn!(?entity, "invalid rigid pose");
            continue;
        }
        if let Some(mut gpu) = gpu {
            queue.write_buffer(&gpu.buffer, 0, &bytes);
            gpu.sequence = batch.sequence;
            continue;
        }
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("rigid batch"),
            size: capacity as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &bytes);
        let binding = device.create_bind_group(
            "rigid batch",
            &cache.get_bind_group_layout(&pipeline.layout),
            &BindGroupEntries::single(BindingResource::Buffer(BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: NonZeroU64::new(64),
            })),
        );
        commands.entity(entity).insert(GpuBatch {
            buffer,
            binding,
            stride,
            sequence: batch.sequence,
        });
    }
}
