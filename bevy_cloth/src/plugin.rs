//! Cloth plugin assembly and execution order across Main World and Render World.

use bevy::{
    asset::{AssetEventSystems, embedded_asset},
    core_pipeline::schedule::camera_driver,
    prelude::*,
    render::{
        ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
        extract_component::ExtractComponentPlugin,
        extract_resource::ExtractResourcePlugin,
        mesh::allocator::MeshAllocatorSettings,
        render_resource::BufferUsages,
        renderer::{RenderGraph, RenderGraphSystems},
    },
    transform::TransformSystems,
};

use crate::{
    collision::{
        self, PreparedCollider, gpu as collider_gpu,
        motion::{ContactMotionBatch, prepare_contact_motion},
        refit as collider_refit,
        self_collision::{init_self_collision_pipeline, report_self_collision_stats},
        transform as collider_transform,
    },
    components::{ClothStepSettings, CollisionGroup, VbdStaticCollider},
    compute_skinning::ComputeSkinningSystems,
    output::{self, bindings::ClothOutputBindGroupLayout, pipeline::init_output_pipeline},
    prepare::{self, PreparedCloth, attachments as pin_targets},
    solver::{
        attachments as gpu_pins, bindings,
        jacobi::{JacobiLayouts, init_jacobi_pipelines},
        layout::StepParams,
        pipeline, rigid_batch,
        tick::{self, ClothTicks},
        upload,
        vbd::init_vbd_pipelines,
    },
};

/// Prepares, simulates and writes newly added cloth meshes on GPU.
pub struct ClothPlugin;

impl Plugin for ClothPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "solver/layout.wesl");
        embedded_asset!(app, "solver/attachments.wesl");
        embedded_asset!(app, "solver/integration.wesl");
        embedded_asset!(app, "solver/stretch.wesl");
        embedded_asset!(app, "solver/contact.wesl");
        embedded_asset!(app, "solver/bending.wesl");
        embedded_asset!(app, "solver/constraint_math.wesl");
        embedded_asset!(app, "solver/jacobi.wesl");
        embedded_asset!(app, "solver/vbd.wesl");
        embedded_asset!(app, "solver/vbd_energy.wesl");
        embedded_asset!(app, "solver/vbd/energy/inertia.wesl");
        embedded_asset!(app, "solver/vbd/energy/spring.wesl");
        embedded_asset!(app, "solver/vbd/energy/soft_attachment.wesl");
        embedded_asset!(app, "solver/vbd/energy/membrane.wesl");
        embedded_asset!(app, "solver/vbd/energy/orthotropic.wesl");
        embedded_asset!(app, "solver/vbd/energy/fiber.wesl");
        embedded_asset!(app, "solver/vbd/energy/bending.wesl");
        embedded_asset!(app, "solver/vbd/energy/contact.wesl");
        embedded_asset!(app, "solver/tether.wesl");
        embedded_asset!(app, "output/output.wesl");
        embedded_asset!(app, "collision/bvh_query.wesl");
        embedded_asset!(app, "collision/collider_transform.wesl");
        embedded_asset!(app, "collision/collider_refit.wesl");
        embedded_asset!(app, "collision/self_collision/self_layout.wesl");
        embedded_asset!(app, "collision/self_collision/hash.wesl");
        embedded_asset!(app, "collision/self_collision/reuse.wesl");
        embedded_asset!(app, "collision/self_collision/scan.wesl");
        embedded_asset!(app, "collision/self_collision/contact.wesl");

        app.init_resource::<ClothTicks>()
            .add_plugins((
                ExtractComponentPlugin::<PreparedCollider>::default(),
                ExtractComponentPlugin::<CollisionGroup>::default(),
                ExtractComponentPlugin::<VbdStaticCollider>::default(),
                ExtractResourcePlugin::<ClothTicks>::default(),
                ExtractComponentPlugin::<PreparedCloth>::default(),
                ExtractComponentPlugin::<crate::ClothGsTail64>::default(),
                ExtractComponentPlugin::<crate::ClothRigidBatch>::default(),
                ExtractComponentPlugin::<crate::ClothRigidSync>::default(),
                ExtractComponentPlugin::<crate::ClothRigidDirectBvh>::default(),
                ExtractComponentPlugin::<pin_targets::AttachmentTargets>::default(),
                ExtractComponentPlugin::<pin_targets::SoftTargets>::default(),
                ExtractComponentPlugin::<StepParams>::default(),
                ExtractComponentPlugin::<ClothStepSettings>::default(),
            ))
            .add_systems(FixedUpdate, tick::request_tick)
            .add_systems(
                PostUpdate,
                (
                    prepare::prepare_added_cloths,
                    pin_targets::update_attachment_targets,
                    pin_targets::update_soft_targets,
                )
                    .after(TransformSystems::Propagate),
            )
            .add_systems(
                PostUpdate,
                (
                    collision::clear_removed_colliders,
                    collision::prepare_colliders.after(AssetEventSystems),
                )
                    .chain(),
            );

        let render_app = app.sub_app_mut(RenderApp);
        // This applies globally to allocator buffers, including non-cloth meshes.
        // Set before the allocator creates its GPU buffers.
        render_app
            .world_mut()
            .resource_mut::<MeshAllocatorSettings>()
            .extra_buffer_usages |= BufferUsages::STORAGE;

        render_app
            .init_resource::<ContactMotionBatch>()
            .insert_resource(bindings::ClothIntegrationBindGroupLayout::new())
            .insert_resource(bindings::ClothStretchBindGroupLayout::new())
            .insert_resource(bindings::ClothBendBindGroupLayout::new())
            .insert_resource(bindings::ClothTetherBindGroupLayout::new())
            .insert_resource(JacobiLayouts::new())
            .insert_resource(ClothOutputBindGroupLayout::new())
            .insert_resource(bindings::ContactBindGroupLayout::new())
            .add_systems(
                ExtractSchedule,
                (
                    output::extract_output_inputs,
                    collider_transform::extract_collider_transforms,
                ),
            )
            .add_systems(
                RenderStartup,
                (
                    pipeline::init_integration_pipelines,
                    gpu_pins::init_attachment_pipeline,
                    rigid_batch::init.after(gpu_pins::init_attachment_pipeline),
                    pipeline::init_colored_gs_pipelines,
                    init_jacobi_pipelines,
                    init_vbd_pipelines,
                    init_output_pipeline,
                    pipeline::init_contact_pipeline,
                    collider_transform::init_transform_pipeline,
                    collider_refit::init_refit_pipeline,
                    init_self_collision_pipeline,
                ),
            )
            .add_systems(
                Render,
                (
                    upload::upload_cloths,
                    rigid_batch::upload,
                    gpu_pins::upload_attachment_targets,
                    gpu_pins::upload_soft_targets,
                    collider_gpu::upload_colliders,
                    collider_transform::prepare_transform_bind_groups,
                    collider_refit::prepare_refits,
                    output::prepare_output_data,
                    output::update_output_params,
                    output::prepare_output_bind_groups,
                )
                    .chain()
                    .in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(
                RenderGraph,
                (
                    collider_transform::transform_collider_vertices,
                    collider_refit::refit_colliders.after(ComputeSkinningSystems),
                    prepare_contact_motion,
                    output::output_cloths::<true>,
                    tick::simulate_cloths,
                    report_self_collision_stats,
                    output::output_cloths::<false>,
                )
                    .chain()
                    .in_set(RenderGraphSystems::Render)
                    .before(camera_driver),
            );
    }
}
