use bevy::{camera::visibility::NoFrustumCulling, prelude::*};

use crate::{
    components::{
        Cloth, ClothDynamicAttachments, ClothExternalFriction, ClothLongRangeAttachments,
        ClothSelfCollision, ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdContact,
        ClothVbdMaterial, ClothVbdSprings,
    },
    prepare::{
        ConstraintSchedule,
        attachments::{AttachmentTargets, PreparedDynamicPins},
    },
    solver::layout::StepParams,
};

/// Prepare newly added cloths once, after world transforms have propagated.
/// Source meshes must already be loaded and CPU-readable.
pub(crate) fn prepare_added_cloths(
    mut commands: Commands,
    meshes: Res<Assets<Mesh>>,
    time: Res<Time<Fixed>>,
    transforms: Query<&GlobalTransform>,
    maps: Query<&crate::ClothRenderMap>,
    targets: Query<&Mesh3d>,
    cloths: Query<
        (
            Entity,
            &Mesh3d,
            &GlobalTransform,
            &Cloth,
            &ClothStepSettings,
            &ClothSolver,
            (
                Option<&ClothVbdMaterial>,
                Option<&ClothVbdSprings>,
                Option<&crate::ClothVbdFibers>,
                Option<&crate::ClothVbdOrthotropic>,
                Option<&ClothVbdContact>,
            ),
            Has<ClothUniformMass>,
            Option<&ClothDynamicAttachments>,
            Option<&crate::ClothSoftAttachments>,
            Option<&ClothLongRangeAttachments>,
            Option<&ClothExternalFriction>,
            Option<&ClothSelfCollision>,
            Option<&crate::ClothAirDrag>,
        ),
        Added<Cloth>,
    >,
) {
    for (
        entity,
        mesh_handle,
        transform,
        config,
        settings,
        solver,
        (material, springs, fibers, orthotropic, vbd_contact),
        uniform_mass,
        dynamic,
        soft,
        long_range,
        friction,
        self_collision,
        air_drag,
    ) in &cloths
    {
        if !settings.gravity.is_finite() || settings.substeps == 0 || settings.iterations == 0 {
            warn!(
                ?entity,
                "Cloth settings require finite gravity and nonzero substeps/iterations"
            );
            continue;
        }

        let mesh = meshes
            .get(&mesh_handle.0)
            .expect("adding Cloth requires a loaded Mesh");
        let external_friction = friction.map_or(0.0, |friction| friction.coefficient);
        if !external_friction.is_finite() || external_friction < 0.0 {
            warn!(
                ?entity,
                "Cloth external friction must be finite and nonnegative"
            );
            continue;
        }
        let mesh_solver = match super::mesh::MeshSolver::resolve(
            *solver,
            material.copied(),
            vbd_contact.map(|contact| contact.stiffness),
            friction.is_some(),
        ) {
            Ok(solver) => solver,
            Err(error) => {
                warn!(?entity, ?solver, %error, "cloth preparation failed");
                continue;
            }
        };
        let pins = dynamic.map_or(&[][..], |attachments| attachments.0.as_slice());
        let mut prepared = match super::mesh::prepare_mesh(
            mesh,
            transform,
            config,
            pins,
            mesh_solver,
            super::mesh::MeshFeatures {
                uniform_mass,
                springs,
                fibers,
                orthotropic,
                soft,
                long_range: long_range.copied(),
                self_collision: self_collision.copied(),
            },
        ) {
            Ok(prepared) => prepared,
            Err(error) => {
                warn!(?entity, ?solver, %error, "cloth preparation failed");
                continue;
            }
        };
        if let Ok(map) = maps.get(entity) {
            let Some((id, target)) = targets
                .get(map.target)
                .ok()
                .and_then(|handle| meshes.get(&handle.0).map(|target| (handle.id(), target)))
            else {
                warn!(?entity, "missing split output mesh");
                continue;
            };
            if id == mesh_handle.id() {
                warn!(?entity, "split output needs a separate mesh");
                continue;
            }
            match map.prepare(mesh, target, id) {
                Ok(data) => prepared.render_map = Some(data),
                Err(error) => {
                    warn!(?entity, %error, "split output preparation failed");
                    continue;
                }
            }
        }
        let (stretch_colors, bend_colors, vertex_colors) = match &prepared.schedule {
            ConstraintSchedule::ColoredGs(gs) => (gs.stretch_colors.len(), gs.bend_colors.len(), 0),
            ConstraintSchedule::Jacobi(_) | ConstraintSchedule::TinyNedoV3 { .. } => (0, 0, 0),
            ConstraintSchedule::Vbd { rest, .. } => (0, 0, rest.colors.len()),
        };
        let substep_dt = time.timestep().as_secs_f32() / settings.substeps as f32;
        let drag = air_drag.map_or(0.0, |d| d.rate);
        if !drag.is_finite()
            || drag < 0.0
            || (air_drag.is_some()
                && !matches!(solver, ClothSolver::ColoredGs | ClothSolver::Jacobi))
        {
            warn!(
                ?entity,
                "ClothAirDrag requires XPBD and a finite nonnegative rate"
            );
            continue;
        }
        let velocity_loss = -(-drag * substep_dt).exp_m1();
        let step_params = StepParams {
            gravity: settings.gravity.extend(velocity_loss).to_array(),
            substep_dt,
            particle_count: prepared.particles.len() as u32,
            stretch_count: prepared.stretch_constraints.len() as u32,
            substeps: settings.substeps,
            collision_margin: config.collision_margin,
            double_sided: u32::from(config.double_sided),
            bend_count: prepared.bend_constraints.len() as u32,
            external_friction,
        };

        info!(
            ?entity,
            particles = prepared.particles.len(),
            stretch = prepared.stretch_constraints.len(),
            ?solver,
            colors = stretch_colors,
            bend = prepared.bend_constraints.len(),
            bend_colors,
            vertex_colors,
            uniform_mass,
            fixed = config.attachments.len(),
            dynamic = pins.len(),
            tethers = prepared.tethers.len(),
            external_friction,
            self_collision = prepared.self_collision.is_some(),
            substeps = settings.substeps,
            iterations = settings.iterations,
            "cloth prepared"
        );

        // GPU deformation does not update the mesh's CPU-side bounds.
        let mut entity_commands = commands.entity(entity);
        if pins.is_empty() {
            entity_commands.remove::<(PreparedDynamicPins, AttachmentTargets)>();
        } else {
            let targets = AttachmentTargets::initialize(&mut prepared, pins, &transforms);
            entity_commands.insert((PreparedDynamicPins(pins.to_vec()), targets));
        }
        use super::attachments::{PreparedSoftPins, SoftTargets};
        if let Some(soft) = soft.filter(|pins| !pins.0.is_empty()) {
            let targets = SoftTargets::initialize(&prepared, &soft.0, &transforms);
            entity_commands.insert((PreparedSoftPins(soft.0.clone()), targets));
        } else {
            entity_commands.remove::<(PreparedSoftPins, SoftTargets)>();
        }
        entity_commands.insert((prepared, step_params, NoFrustumCulling));
    }
}
