//! Online XPBD turn. Only rigid GLB motion; one outstanding GPU batch at most.

use bevy::{
    gltf::GltfMaterialName,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    world_serialization::WorldInstanceReady,
};
use bevy_cloth::{
    Cloth, ClothAirDrag, ClothDynamicAttachments, ClothPlugin, ClothRenderMap, ClothRigidBatch,
    ClothRigidSync, ClothStepSettings, DynamicAttachment, MeshCollider,
};
use std::collections::HashMap;

const STEPS: usize = 24;
const WARMUP: u64 = 45;

mod playback;
#[cfg(test)]
mod probe;

pub(crate) fn install(app: &mut App, interactive: bool) {
    app.add_plugins(ClothPlugin)
        .insert_resource(Time::<Fixed>::from_hz(60.0))
        .add_observer(bind);
    if interactive {
        app.add_systems(Update, playback::drive);
    }
}

struct Geometry {
    points: Vec<Vec3>,
    indices: Vec<u32>,
    render_to_particle: Vec<u32>,
}

fn geometry(mesh: &Mesh, matrix: Mat4, weld: bool) -> Option<Geometry> {
    let mut points = Vec::new();
    let mut ids = Vec::new();
    let mut welded = HashMap::new();
    for &xyz in mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()? {
        let key = xyz.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        let next = points.len() as u32;
        let id = if weld {
            *welded.entry(key).or_insert(next)
        } else {
            next
        };
        if id == next {
            points.push(matrix.transform_point3(Vec3::from_array(xyz)));
        }
        ids.push(id);
    }
    let indices = mesh
        .indices()?
        .iter()
        .map(|i| ids.get(i).copied())
        .collect::<Option<_>>()?;
    Some(Geometry {
        points,
        indices,
        render_to_particle: ids,
    })
}

fn surface(points: &[Vec3], indices: Vec<u32>) -> Mesh {
    let positions: Vec<_> = points.iter().map(|p| p.to_array()).collect();
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_indices(Indices::U32(indices));
    mesh.compute_normals();
    mesh
}

fn bind(
    ready: On<WorldInstanceReady>,
    args: Res<crate::Args>,
    children: Query<&Children>,
    nodes: Query<&Transform>,
    primitives: Query<(Entity, &GltfMaterialName, &ChildOf, &Transform, &Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
) -> Result {
    let joint = commands.spawn(Transform::IDENTITY).id();
    let mut count = 0;
    for entity in children.iter_descendants(ready.entity) {
        let Ok((entity, material, parent, local, handle)) = primitives.get(entity) else {
            continue;
        };
        let skirt = material.0 == "clothing_";
        if !skirt && material.0 != "Torso_" {
            continue;
        }
        let matrix = nodes.get(parent.parent())?.to_matrix() * local.to_matrix();
        let source = meshes.get(&handle.0).ok_or("missing GLB mesh")?;
        let Geometry {
            points,
            indices,
            render_to_particle,
        } = geometry(source, matrix, skirt).ok_or("bad GLB mesh")?;
        count += 1;
        if !skirt {
            if indices.len() != 30304 * 3 {
                return Err("wrong torso".into());
            }
            let body = meshes.add(surface(&points, indices));
            commands.spawn((Mesh3d(body), MeshCollider));
            continue;
        }
        if points.len() != 1113
            || indices.len() != 2122 * 3
            || render_to_particle.len() != 1135
            || !source.contains_attribute(Mesh::ATTRIBUTE_UV_0)
        {
            return Err("wrong skirt topology".into());
        }
        let mut edges = HashMap::new();
        for f in indices.chunks_exact(3) {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                *edges.entry((f[i].min(f[j]), f[i].max(f[j]))).or_insert(0) += 1;
            }
        }
        let mut pins = Vec::new();
        for ((a, b), n) in edges {
            if n == 1 {
                pins.extend([a, b]);
            }
        }
        pins.sort_unstable();
        pins.dedup();
        pins.retain(|&i| points[i as usize].y > 1.35);
        if pins.len() != 42 {
            return Err("wrong waist".into());
        }
        let pins = pins
            .into_iter()
            .map(|particle| DynamicAttachment {
                particle,
                target: joint,
                local_offset: points[particle as usize],
            })
            .collect();
        // Keep the material, hierarchy and split local frames. Inverting the
        // published target transform removes both yaw and node TRS exactly once.
        let render = source.clone();
        commands.entity(entity).insert((
            Mesh3d(meshes.add(render)),
            bevy::camera::visibility::NoFrustumCulling,
        ));
        let map = ClothRenderMap {
            target: entity,
            world_from_simulation: Mat4::from_scale(Vec3::splat(10.0)),
            render_to_particle,
        };
        let mesh = meshes.add(surface(&points, indices));
        info!(
            "Live skirt split vertices={} particles={}",
            map.render_to_particle.len(),
            points.len()
        );
        spawn_solver(&mut commands, Mesh3d(mesh), pins, map, &args);
    }
    if count != 2 {
        return Err("missing live garment or body".into());
    }
    Ok(())
}

fn spawn_solver(
    commands: &mut Commands,
    mesh: Mesh3d,
    pins: Vec<DynamicAttachment>,
    map: ClothRenderMap,
    args: &crate::Args,
) {
    let mut entity = commands.spawn((solver(mesh, pins), map));
    if args.skirt_tail64 {
        entity.insert(bevy_cloth::ClothGsTail64);
    }
    if args.skirt_direct_bvh {
        entity.insert(bevy_cloth::ClothRigidDirectBvh);
    }
}

/// Mesh writes happen on the GPU; the CPU mesh remains the exact rest input.
fn solver(mesh: Mesh3d, pins: Vec<DynamicAttachment>) -> impl Bundle {
    (
        mesh,
        Cloth {
            particle_mass: 0.00007,
            stretch_compliance: 0.001,
            bend_compliance: 5000.0,
            attachments: vec![],
            collision_margin: 0.003,
            double_sided: false,
        },
        ClothStepSettings {
            gravity: Vec3::NEG_Y * 9.81,
            substeps: STEPS as u32,
            iterations: 4,
        },
        ClothDynamicAttachments(pins),
        ClothAirDrag { rate: 30.0 },
        ClothRigidSync::default(),
        ClothRigidBatch {
            sequence: 0,
            poses: vec![Isometry3d::IDENTITY; STEPS],
        },
    )
}

fn request(batch: &mut ClothRigidBatch, smooth: bool) {
    batch.sequence += 1;
    if batch.sequence <= WARMUP {
        return;
    }
    let tick = (batch.sequence - WARMUP) as usize;
    for (i, pose) in batch.poses.iter_mut().enumerate() {
        let sample = (tick - 1) * STEPS + i + 1;
        let span = 30 * STEPS;
        let phase = sample.saturating_sub(span).min(span) as f32 / span as f32;
        // Use the exact f32 operation order from the R2 batch-smooth fixture.
        let fraction = if smooth {
            phase * phase * (3.0 - 2.0 * phase)
        } else {
            phase
        };
        pose.rotation = Quat::from_rotation_y(fraction * std::f32::consts::FRAC_PI_3);
    }
}

/// Publish only a recorded tick. The render world retries pending input without
/// another upload. Mesh output precedes the next solve, including on capture frames.
pub(crate) fn capture_tick(
    (mut batch, mut sync): (Mut<ClothRigidBatch>, Mut<ClothRigidSync>),
    tick: u32,
    end: u32,
    smooth: bool,
) -> bool {
    let sequence = batch.sequence;
    if sync.recorded() != sequence || !sync.present(sequence) {
        return false;
    }
    let ready = sequence == WARMUP + u64::from(tick);
    if sequence < WARMUP || (ready && tick < end) {
        request(&mut batch, smooth);
    }
    if ready {
        info!("Live skirt tick {tick} sequence={sequence}");
    }
    ready
}
