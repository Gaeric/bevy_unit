//! Compare two simultaneous XPBD streams: split GLB output vs direct particle output.
//! No diagnostic buffers or CPU vertex uploads in the application.

use bevy::{
    gltf::GltfAssetLabel,
    mesh::VertexAttributeValues,
    prelude::*,
    render::{
        RenderApp,
        mesh::{
            RenderMesh,
            allocator::{MeshAllocator, MeshAllocatorSettings},
        },
        render_asset::RenderAssets,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType,
        },
        renderer::{RenderDevice, RenderQueue},
    },
};
use bevy_cloth::{ClothDynamicAttachments, ClothRenderMap, ClothRigidBatch, ClothRigidSync};
use std::time::{Duration, Instant};

use super::{TurnTick, WARMUP, setup};
use crate::realtime::live_skirt::{capture_tick, solver};

pub(super) fn enable(app: &mut App) {
    app.sub_app_mut(RenderApp)
        .world_mut()
        .resource_mut::<MeshAllocatorSettings>()
        .extra_buffer_usages |= BufferUsages::COPY_SRC;
}

fn read(world: &World, buffer: &Buffer, offset: u64, size: u64) -> Vec<u8> {
    let device = world.resource::<RenderDevice>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("split skirt audit"),
        size,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
    let submission = world.resource::<RenderQueue>().submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |result| result.unwrap());
    device
        .poll(PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(10)),
        })
        .unwrap();
    let bytes = slice.get_mapped_range().unwrap().to_vec();
    staging.unmap();
    bytes
}

struct Rows {
    bytes: Vec<u8>,
    stride: usize,
    offsets: Vec<usize>,
}

impl Rows {
    fn get<const N: usize>(&self, i: usize, attr: usize) -> [f32; N] {
        let base = self.stride * i + self.offsets[attr];
        std::array::from_fn(|k| {
            let start = base + k * 4;
            f32::from_le_bytes(self.bytes[start..start + 4].try_into().unwrap())
        })
    }
}

fn rows(app: &App, handle: &Mesh3d, original: Option<&Mesh>) -> Rows {
    let world = app.sub_app(RenderApp).world();
    let mesh = world
        .resource::<RenderAssets<RenderMesh>>()
        .get(handle.id())
        .unwrap();
    let allocator = world.resource::<MeshAllocator>();
    let mut attrs = vec![Mesh::ATTRIBUTE_POSITION.at_shader_location(0)];
    if let Some(original) = original {
        attrs.extend([
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_TANGENT.at_shader_location(2),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(3),
        ]);
        let indices = original.get_index_buffer_bytes().unwrap();
        let slice = allocator.mesh_index_slice(&handle.id()).unwrap();
        let width = indices.len() / (2122 * 3);
        let offset = u64::from(slice.range.start) * width as u64;
        assert_eq!(
            read(world, slice.buffer, offset, indices.len() as u64),
            indices
        );
    }
    let layout = mesh.layout.0.get_layout(&attrs).unwrap();
    let stride = layout.array_stride;
    let slice = allocator.mesh_vertex_slice(&handle.id()).unwrap();
    assert_eq!(
        mesh.vertex_count,
        if original.is_some() { 1135 } else { 1113 }
    );
    Rows {
        bytes: read(
            world,
            slice.buffer,
            u64::from(slice.range.start) * stride,
            u64::from(mesh.vertex_count) * stride,
        ),
        stride: stride as usize,
        offsets: layout
            .attributes
            .iter()
            .map(|a| a.offset as usize)
            .collect(),
    }
}

fn axes(points: &[Vec3], indices: &[usize]) -> Vec<Vec3> {
    let mut sums = vec![Vec3::ZERO; points.len()];
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]];
        let face = (points[b] - points[a]).cross(points[c] - points[a]);
        for i in tri {
            sums[*i] += face;
        }
    }
    sums.into_iter().map(Vec3::normalize).collect()
}

#[test]
#[ignore = "requires a compute-capable GPU adapter and HS2 assets"]
fn split_output_gpu() {
    use std::io::Write;
    let smooth = std::env::var_os("HS2_SMOOTH_PROBE").is_some();
    let mut dump = std::env::var_os("HS2_SPLIT_DUMP")
        .map(|path| std::io::BufWriter::new(std::fs::File::create_new(path).unwrap()));
    let (mut app, _) = setup(false, smooth);
    let deadline = Instant::now() + Duration::from_secs(180);
    let original: Handle<Mesh> = app.world().resource::<AssetServer>().load(
        GltfAssetLabel::Primitive {
            mesh: 5,
            primitive: 0,
        }
        .from_asset("materials/hs2_body_greybox_mini_2.glb"),
    );
    let mut live = app
        .world_mut()
        .query::<(&ClothRenderMap, &Mesh3d, &ClothDynamicAttachments)>();
    let (target, welded, pins) = loop {
        assert!(Instant::now() < deadline);
        app.update();
        if let Ok((map, mesh, pins)) = live.single(app.world()) {
            break (map.target, mesh.clone(), pins.0.clone());
        }
    };
    let split = app.world().get::<Mesh3d>(target).unwrap().clone();
    assert_ne!(split.id(), original.id());
    let source = app
        .world()
        .resource::<Assets<Mesh>>()
        .get(&original)
        .unwrap()
        .clone();
    let rest = source
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap();
    let normals = source
        .attribute(Mesh::ATTRIBUTE_NORMAL)
        .unwrap()
        .as_float3()
        .unwrap();
    let VertexAttributeValues::Float32x4(tangents) =
        source.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap()
    else {
        panic!()
    };
    let VertexAttributeValues::Float32x2(uv) = source.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
    else {
        panic!()
    };
    // Independent first-occurrence weld from the untouched GLB primitive.
    let mut points = Vec::new();
    let mut first = Vec::new();
    let mut ids = Vec::new();
    for (i, &p) in rest.iter().enumerate() {
        let p = Vec3::from_array(p);
        let j = points.iter().position(|&q| q == p).unwrap_or_else(|| {
            first.push(i);
            points.push(p);
            points.len() - 1
        });
        ids.push(j);
    }
    assert_eq!((points.len(), ids.len()), (1113, 1135));
    let indices: Vec<_> = source.indices().unwrap().iter().map(|i| ids[i]).collect();
    let rest_axes = axes(&points, &indices);
    let splits: Vec<_> = (0..ids.len())
        .filter(|&i| normals[i] != normals[first[ids[i]]])
        .collect();
    assert_eq!(splits.len(), 14);
    app.world_mut().spawn(solver(welded.clone(), pins));
    let mut streams = app
        .world_mut()
        .query::<(&mut ClothRigidBatch, &mut ClothRigidSync)>();
    let mut peak = [0.0_f32; 3];
    let mut motion = 0.0_f32;
    let mut waist = 0.0_f32;
    for seq in 0..=WARMUP + 120 {
        while streams.iter(app.world()).any(|(_, s)| s.recorded() < seq) {
            assert!(Instant::now() < deadline);
            app.update();
        }
        let tick = seq.saturating_sub(WARMUP) as u32;
        assert_eq!(streams.iter(app.world()).count(), 2);
        for (batch, sync) in streams.iter_mut(app.world_mut()) {
            assert_eq!(batch.sequence, seq);
            assert_eq!(
                capture_tick((batch, sync), tick, 120, smooth),
                seq >= WARMUP
            );
        }
        app.world_mut().resource_mut::<TurnTick>().0 = tick;
        app.update(); // both outputs must precede the next solve
        if seq != 0 && seq < WARMUP {
            continue;
        }
        let world = app.world().get::<GlobalTransform>(target).unwrap();
        let draw = rows(&app, &split, Some(&source));
        let direct = rows(&app, &welded, None);
        let local: Vec<_> = first
            .iter()
            .map(|&i| Vec3::from_array(draw.get(i, 0)))
            .collect();
        let current = axes(&local, &indices);
        for (i, &j) in ids.iter().enumerate() {
            let p = Vec3::from_array(draw.get(i, 0));
            let particle = Vec3::from_array(direct.get(j, 0));
            let q = Quat::from_rotation_arc(rest_axes[j], current[j]);
            let n = Vec3::from_array(draw.get(i, 1));
            let t = Vec4::from_array(draw.get(i, 2));
            let tex = draw.get(i, 3);
            let check = |point, normal: Vec3, tangent: Vec4, tex: [f32; 2]| {
                if point != local[j] {
                    return Err("open seam");
                }
                if tangent.w.to_bits() != tangents[i][3].to_bits() {
                    return Err("handedness");
                }
                if tex.map(f32::to_bits) != uv[i].map(f32::to_bits) {
                    return Err("UV");
                }
                let errors = [
                    (world.transform_point(point) / 10.).distance(particle),
                    normal.distance(q * Vec3::from_array(normals[i])),
                    tangent
                        .truncate()
                        .distance(q * Vec4::from_array(tangents[i]).truncate()),
                ];
                // glam's small-arc cutoff is ~0.00069 rad. Rounding can put
                // two nearly identical axes on opposite sides of the cutoff.
                for k in 0..3 {
                    if !errors[k].is_finite() || errors[k] >= [1e-6, 1e-3, 1e-3][k] {
                        return Err(["position", "normal", "tangent"][k]);
                    }
                }
                Ok(errors)
            };
            let errors = check(p, n, t, tex)
                .unwrap_or_else(|why| panic!("{why} seq={seq} vertex={i} particle={j}"));
            if tick == 64 && i == splits[0] {
                let merged = Vec3::from_array(draw.get(first[j], 1));
                assert_eq!(check(p, merged, t, tex), Err("normal"));
                assert_eq!(check(p + Vec3::X, n, t, tex), Err("open seam"));
                assert_eq!(check(p, n, t + Vec4::X, tex), Err("tangent"));
                assert_eq!(check(p, n, -t, tex), Err("handedness"));
                assert_eq!(check(p, n, t, [tex[0] + 1., tex[1]]), Err("UV"));
            }
            for k in 0..3 {
                peak[k] = peak[k].max(errors[k]);
            }
            motion = motion.max(n.distance(Vec3::from_array(normals[i])));
        }
        if seq >= WARMUP
            && let Some(file) = &mut dump
        {
            file.write_all(&tick.to_le_bytes()).unwrap();
            for i in 0..ids.len() {
                let p = world.transform_point(Vec3::from_array(draw.get(i, 0))) / 10.;
                for x in p.to_array() {
                    file.write_all(&x.to_le_bytes()).unwrap();
                }
            }
        }
        let yaw = super::expected_yaw(tick, smooth);
        let pins = live.single(app.world()).unwrap().2;
        for pin in &pins.0 {
            let point = local[pin.particle as usize];
            let err = (world.transform_point(point) / 10.)
                .distance(Quat::from_rotation_y(yaw) * pin.local_offset);
            assert!(err < 1e-6, "wrong publication {seq}: {err}");
            waist = waist.max(err);
        }
    }
    if let Some(file) = &mut dump {
        file.flush().unwrap();
    }
    assert!(motion > 0.01, "frozen frame");
    println!(
        "split rest + 121 frames: max [m, normal, tangent]={peak:?} waist_m={waist} normal_motion={motion}"
    );
}
