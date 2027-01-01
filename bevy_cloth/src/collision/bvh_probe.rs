//! R6: isolated query replay, not a timer. Keep instrumentation out of live pipelines.
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice, RenderQueue};
use std::{env, fs, path::PathBuf};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

use super::bvh::{BvhNode, build_triangle_bvh};

#[allow(dead_code, unused_imports)]
#[path = "../../tests/support/headless.rs"]
mod runner;

const ENTRY: &str = r#"
var<private> work: vec4<u32>;
struct Sample { p: vec3<f32>, hint: u32 }
struct Record { hit: QueryHit, counts: vec4<u32> }
@group(0) @binding(0) var<storage, read> samples: array<Sample>;
@group(0) @binding(1) var<storage, read_write> records: array<Record>;
// Replay only: never trust the previous face or retain its distance.
fn combined(p: vec3<f32>, face: u32) -> QueryHit {
    if face < arrayLength(&indices) / 3u {
        let seed = triangle_point(p, face);
        if seed.status == QUERY_OK {
            let hit = traverse_impl(p, seed.point.w, true);
            if hit.status != QUERY_OK || hit.triangle_id != INVALID_TRIANGLE { return hit; }
        }
    }
    return traverse_impl(p, UNBOUNDED, true);
}
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&samples) { return; }
    let q = samples[id.x];
    let hit = QUERY_CALL;
    records[id.x] = Record(hit, work);
}
"#;

fn instrument(call: &str) -> String {
    let mut shader = include_str!("bvh_query.wesl").to_owned();
    for (anchor, axis) in [
        ("node: BvhNode) -> f32 {", "x"),
        ("triangle_id: u32) -> QueryHit {", "y"),
        ("visited_nodes += 1u;", "z"),
        ("stack_size -= 1u;", "w"),
    ] {
        assert_eq!(shader.matches(anchor).count(), 1);
        shader = shader.replace(anchor, &format!("{anchor} work.{axis} += 1u;"));
    }
    shader + &ENTRY.replace("QUERY_CALL", call)
}

struct Replay<'a> {
    device: &'a wgpu::Device,
    queue: &'a RenderQueue,
    geometry: [wgpu::Buffer; 4],
}

impl<'a> Replay<'a> {
    fn new(
        device: &'a wgpu::Device,
        queue: &'a RenderQueue,
        xyz: &[[f32; 3]],
        nodes: &[BvhNode],
        refs: &[u32],
    ) -> Self {
        let points: Vec<_> = xyz.iter().map(|&[x, y, z]| [x, y, z, 1.]).collect();
        let indices: Vec<_> = (0..xyz.len() as u32).collect();
        let geometry = [
            bytemuck::cast_slice(&points),
            bytemuck::cast_slice(&indices),
            bytemuck::cast_slice(nodes),
            bytemuck::cast_slice(refs),
        ]
        .map(|contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: Usage::STORAGE,
            })
        });
        Self {
            device,
            queue,
            geometry,
        }
    }

    fn run(&self, queries: &[[u32; 4]], call: &str) -> Vec<[u32; 20]> {
        let device = self.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(call),
            source: wgpu::ShaderSource::Wgsl(instrument(call).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(call),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(queries),
            usage: Usage::STORAGE,
        });
        let size = 80 * queries.len() as u64;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = buffer(Usage::STORAGE | Usage::COPY_SRC);
        let staging = buffer(Usage::COPY_DST | Usage::MAP_READ);
        let bind = |index, buffers: &[&wgpu::Buffer]| {
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(index),
                entries: &entries,
            })
        };
        let io = bind(0, &[&input, &output]);
        let body = bind(1, &self.geometry.each_ref());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &io, &[]);
            pass.set_bind_group(1, &body, &[]);
            pass.dispatch_workgroups((queries.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let rows = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        rows
    }
}

const MODES: [(&str, &str); 5] = [
    ("full", "closest_hit(q.p)"),
    ("direct", "traverse_impl(q.p, UNBOUNDED, true)"),
    ("hint", "closest_hit_with_hint(q.p, q.hint)"),
    ("combined", "combined(q.p, q.hint)"),
    ("stale", "combined(q.p, (q.hint + 15152u) % 30304u)"),
];

#[test]
#[ignore = "requires GPU and R2 data; use verify_skirt_bvh.py"]
fn hs2_bvh_query_gpu() {
    let dir = PathBuf::from(env::var_os("HS2_BVH_DIR").unwrap());
    let app = runner::app(1. / 60.);
    let world = app.world();
    let device = world.resource::<RenderDevice>().wgpu_device();
    let queue = world.resource::<RenderQueue>();
    let info = world.resource::<RenderAdapterInfo>();
    println!(
        "adapter={} {:?} {}",
        info.name, info.backend, info.driver_info
    );
    // Both faces have z=0/0.25. At (1,1,0), the first box contains the
    // query but the second triangle wins. At (0,0,0.125) the left tie wins.
    let xyz = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 0.25],
        [1., 0., 0.25],
        [1., 1., 0.25],
    ];
    let tree = [(0., 0.25, 1, 0), (0., 0., 0, 1), (0.25, 0.25, 1, 1)].map(
        |(a, b, first_index, primitive_count)| BvhNode {
            min: [0., 0., a],
            max: [1., 1., b],
            first_index,
            primitive_count,
        },
    );
    let tiny = Replay::new(device, queue, &xyz, &tree, &[0, 1]);
    let cases = [
        [1f32.to_bits(), 1f32.to_bits(), 0, 0],
        [0, 0, 0.125f32.to_bits(), 1],
        [0, 0, 0, u32::MAX],
    ];
    for (_, call) in MODES {
        let hits = tiny.run(&cases, call);
        for (hit, expected) in hits.iter().zip([1, 0, 0]) {
            assert_eq!(&hit[12..14], &[expected, 0]);
        }
    }
    println!("far winner, tie and invalid hint passed");
    let data = fs::read(dir.join("torso.f32")).unwrap();
    let xyz: &[[f32; 3]] = bytemuck::cast_slice(&data);
    assert_eq!(xyz.len(), 30304 * 3);
    let indices: Vec<_> = (0..xyz.len() as u32).collect();
    let bvh = build_triangle_bvh(xyz, &indices).unwrap();
    println!("nodes={} depth={}", bvh.nodes.len(), bvh.max_depth);
    let replay = Replay::new(device, queue, xyz, &bvh.nodes, &bvh.triangle_refs);
    for motion in ["sample", "smooth"] {
        let input = fs::read(dir.join(format!("{motion}.f32"))).unwrap();
        let mut queries: Vec<[u32; 4]> = bytemuck::cast_slice(&input).to_vec();
        assert_eq!(queries.len(), 166 * 1071);
        for (mode, call) in MODES {
            let rows = replay.run(&queries, call);
            if mode == "full" {
                for (q, r) in queries.iter_mut().skip(1071).zip(&rows) {
                    q[3] = r[12];
                }
            }
            let path = dir.join(format!("{motion}-{mode}.u32"));
            assert!(!path.exists());
            fs::write(path, bytemuck::cast_slice(&rows)).unwrap();
        }
    }
}
