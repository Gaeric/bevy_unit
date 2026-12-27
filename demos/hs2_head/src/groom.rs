//! Expand static world-space centerlines on the GPU.
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};
use std::path::Path;

use crate::{Args, portrait::Stage};

const GRID: UVec3 = UVec3::new(144, 304, 256);
const ORIGIN: Vec3 = Vec3::new(-1.12, 15.84, -2.88);
const STEP: f32 = 0.016;

#[derive(Component)]
pub struct Groom;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
struct Strands {}

impl Material for Strands {
    fn vertex_shader() -> ShaderRef {
        "materials/shaders/hs2_strands.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

pub fn install(app: &mut App, stage: Stage) {
    if stage >= Stage::Strands {
        app.add_plugins(MaterialPlugin::<Strands>::default());
    }
    app.add_systems(PostStartup, setup);
}

// Each group has fixed samples per curve, stored root-first at 10 µm resolution.
fn curves(mut data: &[u8], mut add: impl FnMut(usize, &[Vec3])) -> Option<()> {
    data = data.strip_prefix(b"HS2G0001")?;
    for group in 0..4 {
        let count = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) as usize;
        let samples = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?) as usize;
        data = data.get(8..)?;
        if !(2..=256).contains(&samples) || !(1..=100_000).contains(&count) {
            return None;
        }
        let mut points = Vec::with_capacity(samples);
        for _ in 0..count {
            points.clear();
            for p in data.get(..6 * samples)?.as_chunks::<6>().0 {
                let coord = |i: usize| i16::from_le_bytes([p[i], p[i + 1]]) as f32 * 0.0001;
                let point = Vec3::new(coord(0), coord(2) + 18.0, coord(4));
                let cell = (point - ORIGIN) / STEP;
                if cell.min_element() < 1.0
                    || cell.cmpge(GRID.as_vec3() - 1.0).any()
                    || points.last() == Some(&point)
                {
                    return None;
                }
                points.push(point);
            }
            data = &data[6 * samples..];
            add(group, &points);
        }
    }
    data.is_empty().then_some(())
}

fn seed(id: u32) -> f32 {
    let x = id.wrapping_mul(0x9e37_79b9);
    let y = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    (y >> 8) as f32 / 16777216.0
}

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    camera: Single<&Transform, With<Camera3d>>,
    mut meshes: ResMut<Assets<Mesh>>,
    materials: Option<ResMut<Assets<Strands>>>,
) {
    let mut strands = 0u32;
    let mut positions = Vec::new();
    let mut axes = Vec::new();
    let mut widths = Vec::new();
    let mut variation = Vec::new();
    // Draw near segments first to reject hidden fragments.
    let mut bins = vec![Vec::new(); 384];
    let forward = camera.forward().as_vec3();
    if materials.is_some() {
        let path = Path::new(&crate::shared_assets_path()).join("materials/hs2_groom.bin");
        let bytes = std::fs::read(path).expect("Missing hs2_groom.bin. Run tools/build_groom.py");
        curves(&bytes, |group, points| {
            strands += 1;
            let dye = seed(strands);
            let diameter = [0.00132, 0.00130, 0.00142, 0.00104][group]
                * (0.80 + 0.40 * seed(strands + 100_000));
            let last = points.len() - 1;
            for (i, &p) in points.iter().enumerate() {
                let a = points[i.saturating_sub(1)];
                let b = points[(i + 1).min(last)];
                let axis = ((p - a).normalize_or_zero() + (b - p).normalize_or_zero())
                    .try_normalize()
                    .unwrap_or_else(|| (p - a).normalize());
                let t = i as f32 / last as f32;
                let tip = ((t - 0.74) / 0.26).clamp(0.0, 1.0);
                let radius = 0.5 * diameter * (1.0 - 0.94 * tip * tip);
                let j = positions.len() as u32;
                positions.extend([p.to_array(); 2]);
                axes.extend([axis.to_array(); 2]);
                widths.extend([[-radius * 1000.0, t], [radius * 1000.0, t]]);
                variation.extend([[dye, group as f32]; 2]);
                if i > 0 {
                    let z = (a.midpoint(p) - Vec3::new(0.0, 19.0, -0.6)).dot(forward);
                    let bin = ((z * 60.0 + 192.0) as usize).min(bins.len() - 1);
                    bins[bin].extend([j - 2, j - 1, j, j, j - 1, j + 1]);
                }
            }
        })
        .expect("Invalid HS2 groom centerlines");
    }
    if let Some(mut materials) = materials {
        let indices: Vec<_> = bins.into_iter().flatten().collect();
        info!(
            "Groom: {strands} strands, {} segments, stage {:?}",
            indices.len() / 6,
            args.stage
        );
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, axes)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, widths)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, variation)
        .with_inserted_indices(Indices::U32(indices));
        let material = materials.add(Strands {});
        commands.spawn((
            Name::new("HS2 strands"),
            Groom,
            if args.orbit {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(material),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_curves_fit_grid_and_reject_truncation() {
        let path = Path::new(&crate::shared_assets_path()).join("materials/hs2_groom.bin");
        let data = std::fs::read(path).unwrap();
        let mut counts = [0usize; 4];
        let mut segments = 0;
        assert!(
            curves(&data, |group, points| {
                counts[group] += 1;
                segments += points.len() - 1;
            })
            .is_some()
        );
        assert!(counts.iter().all(|&n| n > 700));
        assert!(segments > 900_000);
        assert!(curves(&data[..data.len() - 1], |_, _| {}).is_none());
        assert!(curves(&data[..7], |_, _| {}).is_none());
    }
}
