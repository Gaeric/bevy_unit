//! Expand static world-space centerlines on the GPU. The same curves also
//! deposit projected fiber area into a view-independent extinction field.
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, SpecializedMeshPipelineError,
        TextureDimension, TextureFormat,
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

#[derive(Resource)]
pub struct Volume {
    pub image: Handle<Image>,
    pub transport: Vec4,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
struct Strands {
    #[texture(103, dimension = "3d")]
    #[sampler(104)]
    density: Handle<Image>,
    #[uniform(105)]
    transport: Vec4,
}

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
        // Self-shadowing and shadowing on skin use the volume instead.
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
    if stage < Stage::Strands {
        // Skin shares a layout with the volume presets. A zero transport scale
        // returns before any texture fetch and needs only a one-byte binding.
        let image = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(extinction_image(vec![0.0], UVec3::ONE));
        app.insert_resource(Volume {
            image,
            transport: Vec4::ZERO,
        });
        return;
    }
    app.add_plugins(MaterialPlugin::<Strands>::default())
        .add_systems(PostStartup, setup);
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

// Trilinear deposition conserves projected area even at cell boundaries.
// Density here is projected area / cell face area, i.e. depth per voxel.
fn deposit(field: &mut [f32], a: Vec3, b: Vec3, diameter: f32) {
    let length = a.distance(b);
    let n = (length / (STEP * 0.68)).ceil() as u32;
    let share = diameter * length / (STEP * STEP * n as f32);
    for i in 0..n {
        let p = (a.lerp(b, (i as f32 + 0.5) / n as f32) - ORIGIN) / STEP - 0.5;
        let cell = p.as_uvec3();
        let w = p - cell.as_vec3();
        let index = (cell.z * GRID.y + cell.y) * GRID.x + cell.x;
        for (dz, wz) in [(0, 1.0 - w.z), (GRID.x * GRID.y, w.z)] {
            for (dy, wy) in [(0, 1.0 - w.y), (GRID.x, w.y)] {
                let j = (index + dz + dy) as usize;
                let weight = share * wz * wy;
                field[j] += weight * (1.0 - w.x);
                field[j + 1] += weight * w.x;
            }
        }
    }
}

fn seed(id: u32) -> f32 {
    let x = id.wrapping_mul(0x9e37_79b9);
    let y = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    (y >> 8) as f32 / 16777216.0
}

// Build the cone-filter levels in linear extinction space *before* packing.
// Voxel values stay in base-voxel units at every level.
fn extinction_image(mut field: Vec<f32>, size: UVec3) -> Image {
    let levels = if size == UVec3::ONE { 1 } else { 5 };
    let mut image = Image::new_uninit(
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: size.z,
        },
        TextureDimension::D3,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    let mut data = Vec::new();
    let mut dims = size;
    for level in 0..levels {
        // Square-root companding preserves low-density flyaways in R8.
        data.extend(field.iter().map(|d| (d.sqrt() * 127.5).round() as u8));
        if level + 1 == levels {
            break;
        }
        let pitch = dims.x as usize;
        let plane = pitch * dims.y as usize;
        let next = dims / 2;
        let mut coarse = Vec::with_capacity(next.element_product() as usize);
        for z in 0..next.z {
            for y in 0..next.y {
                let start = 2 * (z as usize * plane + y as usize * pitch);
                for x in 0..next.x {
                    let p = start + 2 * x as usize;
                    let pair = |j: usize| field[j] + field[j + 1];
                    coarse.push(
                        (pair(p) + pair(p + pitch) + pair(p + plane) + pair(p + plane + pitch))
                            * 0.125,
                    );
                }
            }
        }
        dims = next;
        field = coarse;
    }
    image.texture_descriptor.mip_level_count = levels;
    image.data = Some(data);
    image.sampler = ImageSampler::linear();
    image
}

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    camera: Single<&Transform, With<Camera3d>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    materials: Option<ResMut<Assets<Strands>>>,
) {
    let deep = args.stage >= Stage::Deep;
    let size = if deep { GRID } else { UVec3::ONE };
    let mut density = vec![0.0; size.element_product() as usize];
    let mut strands = 0u32;
    let mut positions = Vec::new();
    let mut axes = Vec::new();
    let mut widths = Vec::new();
    let mut variation = Vec::new();
    // Draw near segments first to reject hidden fragments before integrating
    // extinction. Depth testing still determines visibility if the camera moves.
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
            let mut prev_radius = 0.0;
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
                    if deep {
                        deposit(&mut density, a, p, prev_radius + radius);
                    }
                }
                prev_radius = radius;
            }
        })
        .expect("Invalid HS2 groom centerlines");
    }
    let image = images.add(extinction_image(density, size));
    let transport = ORIGIN.extend(if deep { 1.0 / STEP } else { 0.0 });
    commands.insert_resource(Volume {
        image: image.clone(),
        transport,
    });
    if let Some(mut materials) = materials {
        let indices: Vec<_> = bins.into_iter().flatten().collect();
        info!(
            "Groom: {strands} strands, {} segments, {size} extinction field, stage {:?}",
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
        // Sign selects multiple scattering, magnitude is inverse voxel size.
        let mut params = transport;
        if args.stage == Stage::Groom {
            params.w = -params.w;
        }
        let material = materials.add(Strands {
            density: image,
            transport: params,
        });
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

    #[test]
    fn splats_conserve_cross_section_across_voxel_boundaries() {
        let mut field = vec![0.0; (GRID.x * GRID.y * 5) as usize];
        let a = ORIGIN + Vec3::new(3.2, 4.1, 1.6) * STEP;
        let b = ORIGIN + Vec3::new(9.8, 2.9, 3.9) * STEP;
        let diameter = 0.001;
        deposit(&mut field, a, b, diameter);
        let area = field.iter().sum::<f32>() * STEP * STEP;
        assert!((area - diameter * a.distance(b)).abs() < 1e-8);
    }

    #[test]
    fn constant_extinction_is_preserved_at_every_lod() {
        let image = extinction_image(vec![1.0; 16 * 16 * 16], UVec3::splat(16));
        let values = image.data.unwrap();
        assert_eq!(values.len(), 4096 + 512 + 64 + 8 + 1);
        assert!(values.iter().all(|&v| v == 128));
    }
}
