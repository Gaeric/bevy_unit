//! C2c capture playback only. One GLB primitive, with separate render and particle indices.

use bevy::{
    gltf::GltfMaterialName, mesh::VertexAttributeValues::Float32x4, prelude::*,
    world_serialization::WorldInstanceReady,
};
use std::{collections::HashMap, fs::File, io::Write};

const COUNT: usize = 1113;
const FRAMES: usize = 121;

#[derive(Resource)]
pub(super) struct Trace {
    mesh: Handle<Mesh>,
    rest: Mesh,
    ids: Vec<usize>,
    faces: Vec<[usize; 3]>,
    rest_axes: Vec<Vec3>,
    frames: Vec<Vec3>,
    tick: usize,
    settled: bool,
}

fn axes(points: &[Vec3], faces: &[[usize; 3]]) -> Option<Vec<Vec3>> {
    let mut axes = vec![Vec3::ZERO; points.len()];
    for &[a, b, c] in faces {
        let normal = (points[b] - points[a]).cross(points[c] - points[a]);
        for i in [a, b, c] {
            axes[i] += normal;
        }
    }
    axes.into_iter().map(Vec3::try_normalize).collect()
}

impl Trace {
    fn new(rest: &Mesh, node: Mat4, data: &[u8], warmup: usize) -> Option<Self> {
        if data.len() != (warmup + FRAMES) * COUNT * 12 || rest.count_vertices() != 1135 {
            return None;
        }
        let mut welded = HashMap::new();
        let mut points = Vec::new();
        let mut ids = Vec::new();
        for &xyz in rest.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()? {
            let key = xyz.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
            ids.push(*welded.entry(key).or_insert_with(|| {
                points.push(Vec3::from_array(xyz));
                points.len() - 1
            }));
        }
        let indices: Vec<_> = rest.indices()?.iter().map(|i| ids[i]).collect();
        if points.len() != COUNT || indices.len() != 2122 * 3 {
            return None;
        }
        let faces: Vec<_> = indices
            .chunks_exact(3)
            .map(|f| [f[0], f[1], f[2]])
            .collect();
        let rest_axes = axes(&points, &faces)?;
        let mut frames = Vec::with_capacity(FRAMES * COUNT);
        let mut words = data.chunks_exact(4);
        let mut next = || f32::from_le_bytes(words.next().unwrap().try_into().unwrap());
        for tick in 0..warmup + FRAMES {
            let phase = tick.saturating_sub(warmup + 30).min(30) as f32 / 30.0;
            let world = Mat4::from_rotation_y(phase * std::f32::consts::FRAC_PI_3) * node;
            let inverse = world.inverse();
            for &p in &points {
                let q = Vec3::new(next(), next(), next());
                let expected = world.transform_point3(p);
                if !q.is_finite() || (tick == 0 && q.distance(expected) > 1e-6) {
                    return None;
                }
                if tick >= warmup {
                    frames.push(inverse.transform_point3(q));
                }
            }
        }
        Some(Self {
            mesh: Handle::default(),
            rest: rest.clone(),
            ids,
            faces,
            rest_axes,
            frames,
            tick: 0,
            settled: warmup > 0,
        })
    }

    fn pose(&self, tick: usize, mesh: &mut Mesh) -> Option<()> {
        if tick == 0 && !self.settled {
            *mesh = self.rest.clone();
            return Some(());
        }
        let points = self.frames.get(tick * COUNT..(tick + 1) * COUNT)?;
        let axes = axes(points, &self.faces)?;
        let normals = self.rest.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
        let Float32x4(tangents) = self.rest.attribute(Mesh::ATTRIBUTE_TANGENT)? else {
            return None;
        };
        // Transport authored split normals by the welded surface's normal change.
        // The solid material has no tangent-space normal texture.
        let mut xyz = Vec::with_capacity(self.ids.len());
        let mut n = Vec::with_capacity(self.ids.len());
        let mut t = Vec::with_capacity(self.ids.len());
        for (i, &id) in self.ids.iter().enumerate() {
            let rot = Quat::from_rotation_arc(self.rest_axes[id], axes[id]);
            let [x, y, z, w] = tangents[i];
            xyz.push(points[id].to_array());
            n.push((rot * Vec3::from_array(normals[i])).to_array());
            t.push((rot * Vec3::new(x, y, z)).extend(w).to_array());
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, xyz);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, n);
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, t);
        Some(())
    }
}

pub(super) fn bind(
    ready: On<WorldInstanceReady>,
    args: Res<crate::Args>,
    children: Query<&Children>,
    nodes: Query<(&Name, &Transform)>,
    mut primitives: Query<(&GltfMaterialName, &ChildOf, &Transform, &mut Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(path) = &args.skirt_trace else {
        return;
    };
    for entity in children.iter_descendants(ready.entity) {
        let Ok((material, parent, local, mut mesh)) = primitives.get_mut(entity) else {
            continue;
        };
        let Ok((name, node)) = nodes.get(parent.parent()) else {
            continue;
        };
        if material.0 != "clothing_" || name.as_str() != "o_bot_skirt_tsk3_a" {
            continue;
        }
        let transform = node.to_matrix() * local.to_matrix();
        let data = std::fs::read(path);
        if let Ok(bytes) = data
            && let Some(rest) = meshes.get(&mesh.0)
            && let Some(mut trace) = Trace::new(rest, transform, &bytes, args.skirt_warmup as usize)
        {
            let mut initial = trace.rest.clone();
            if trace.pose(0, &mut initial).is_none() {
                break;
            }
            trace.mesh = meshes.add(initial);
            mesh.0 = trace.mesh.clone();
            commands.insert_resource(trace);
            info!("Skirt bound: {COUNT} particles, {FRAMES} frames");
            return;
        }
        break;
    }
    error!(
        "Missing or incompatible skirt mesh/trace: {}",
        path.display()
    );
    exit.write(AppExit::error());
}

// Audit actual expanded render vertices after hierarchy propagation, not the input trace.
pub(super) fn dump(
    args: Res<crate::Args>,
    trace: Res<Trace>,
    meshes: Res<Assets<Mesh>>,
    query: Query<(&Mesh3d, &GlobalTransform)>,
    mut previous: Local<Option<usize>>,
    mut file: Local<Option<File>>,
) -> Result {
    let Some(path) = &args.skirt_dump else {
        return Ok(());
    };
    if *previous == Some(trace.tick) {
        return Ok(());
    }
    let (_, world) = query
        .iter()
        .find(|(mesh, _)| mesh.0 == trace.mesh)
        .ok_or("missing skirt instance")?;
    let points = meshes
        .get(&trace.mesh)
        .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
        .and_then(|p| p.as_float3())
        .ok_or("missing skirt vertices")?;
    if file.is_none() {
        *file = Some(File::create_new(path)?);
    }
    let mut bytes = Vec::with_capacity(4 + points.len() * 12);
    bytes.extend((trace.tick as u32).to_le_bytes());
    for &p in points {
        for x in (world.transform_point(Vec3::from_array(p)) / 10.0).to_array() {
            bytes.extend(x.to_le_bytes());
        }
    }
    file.as_mut()
        .ok_or("missing skirt dump")?
        .write_all(&bytes)?;
    *previous = Some(trace.tick);
    Ok(())
}

pub(super) fn apply(
    args: Res<crate::Args>,
    turn: Query<&super::tail::dynamics::Turn>,
    mut trace: ResMut<Trace>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut exit: MessageWriter<AppExit>,
) {
    let tick = turn
        .single()
        .map_or(args.turn_tick.unwrap_or(0), |t| t.tick) as usize;
    if tick == trace.tick {
        return;
    }
    if meshes
        .get_mut(&trace.mesh)
        .and_then(|mut mesh| trace.pose(tick, &mut mesh))
        .is_none()
    {
        error!("Cannot pose skirt at tick {tick}");
        exit.write(AppExit::error());
        return;
    }
    trace.tick = tick;
    info!("Skirt tick {tick}");
}
