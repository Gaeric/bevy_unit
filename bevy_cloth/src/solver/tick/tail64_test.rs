//! Isolated replay of deformed R2 inputs through the production color recorder.

use bevy::render::renderer::{RenderAdapterInfo, RenderDevice, RenderQueue};
use std::{fs, path::Path};

use super::*;
use crate::{Cloth, ClothGsTail64, FixedAttachment};

#[allow(dead_code, unused_imports)]
#[path = "../../../tests/support/headless.rs"]
mod runner;

const N: usize = 1113;
const S: usize = 3235;
const B: usize = 3131;

#[test]
#[ignore = "needs Vulkan and R2 fixture/traces; see PHYSICS.md"]
fn tail64_sweep_gpu() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../output/hs2_physics/r2-b");
    let bytes = fs::read(dir.join("fixture.bin")).unwrap();
    assert_eq!(&bytes[..8], b"HS2SKIN1");
    let mut words = bytes[8..].chunks_exact(4);
    let mut word = || u32::from_le_bytes(words.next().unwrap().try_into().unwrap());
    let rest: Vec<_> = (0..N)
        .map(|_| Vec3::from_array(std::array::from_fn(|_| f32::from_bits(word()))))
        .collect();
    let faces: Vec<_> = (0..2122).map(|_| std::array::from_fn(|_| word())).collect();
    let attachments = (0..42)
        .map(|_| {
            let particle = word();
            FixedAttachment { particle, position: rest[particle as usize] }
        })
        .collect();
    let mut app = runner::app(1.0 / 60.0);
    let adapter = app.world().resource::<RenderAdapterInfo>();
    println!("adapter={} backend={:?}", adapter.name, adapter.backend);
    let mesh = runner::add_mesh(app.world_mut(), &rest, &faces);
    app.world_mut().spawn((
        Mesh3d(mesh),
        Cloth {
            particle_mass: 0.00007,
            stretch_compliance: 0.001,
            bend_compliance: 5000.0,
            attachments,
            collision_margin: 0.003,
            double_sided: false,
        },
        ClothStepSettings { gravity: Vec3::NEG_Y * 9.81, substeps: 24, iterations: 4 },
        ClothGsTail64,
    ));
    for _ in 0..8 {
        app.update();
    }
    let world = app.sub_app_mut(RenderApp).world_mut();
    let (buffers, prepared, groups) = world
        .query::<(&ClothBuffers, &PreparedCloth, &ConstraintBindGroups)>()
        .single(world).unwrap();
    let ConstraintSchedule::ColoredGs(schedule) = &prepared.schedule else { panic!() };
    let ConstraintBindGroups::ColoredGs(groups) = groups else { panic!() };
    let cache = world.resource::<PipelineCache>();
    let pipelines = world.resource::<ColoredGsPipelines>();
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let stride = constraint_range_param_stride(device);
    let pipe = |id| cache.get_compute_pipeline(id).expect("pipeline must be ready");
    let (s, sp) = groups.stretch_tail.unwrap();
    let (b, bp) = groups.bend_tail.unwrap();
    assert_eq!((s, b), (7, 15));
    assert_eq!((schedule.stretch_colors.len(), schedule.bend_colors.len()), (10, 21));
    let stretch = ColorPass {
        pipeline: pipe(pipelines.solve_stretch), binding: &groups.stretch, tail: Some((s, pipe(sp))),
    };
    let bend = ColorPass {
        pipeline: pipe(pipelines.solve_bending), binding: groups.bend.as_ref().unwrap(), tail: Some((b, pipe(bp))),
    };
    let size = ((4 * N + S + B) * 4) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tail64 snapshots"), size: size * 6,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let replay = |input: &[[f32; 4]], fused: bool, omit_last: bool| {
        queue.write_buffer(&buffers.particles, 0, bytemuck::cast_slice(input));
        let mut encoder = device.create_command_encoder(&default());
        let mut schedule = schedule.clone();
        if omit_last {
            schedule.bend_colors.pop();
        }
        for frame in 0..6 {
            if frame == 0 || frame == 5 {
                buffers.clear_lambdas(&mut encoder);
            } else {
                let mut pass = encoder.begin_compute_pass(&default());
                let (mut x, mut y) = (stretch, bend);
                if !fused {
                    x.tail = None;
                    y.tail = None;
                }
                record_colored_gs_sweep(&mut pass, &schedule, x, Some(y), None, stride);
            }
            let mut offset = size * frame;
            for src in [
                &buffers.particles,
                &buffers.stretch.as_ref().unwrap().lambdas,
                &buffers.bending.as_ref().unwrap().lambdas,
            ] {
                encoder.copy_buffer_to_buffer(src, 0, &staging, offset, src.size());
                offset += src.size();
            }
            assert_eq!(offset, size * (frame + 1));
        }
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let result = bytemuck::cast_slice::<_, f32>(&slice.get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        result
    };
    for motion in ["sample", "smooth"] {
        let trace = fs::read(dir.join(format!("{motion}-24x4.f32"))).unwrap();
        let trace: &[[f32; 3]] = bytemuck::cast_slice(&trace);
        assert_eq!(trace.len(), 166 * N);
        for tick in [31, 60, 64] {
            let start = (45 + tick) * N;
            let input: Vec<_> = trace[start..start + N].iter().zip(&prepared.particles)
                .map(|(&[x, y, z], p)| [x, y, z, p.inv_mass]).collect();
            let baseline = replay(&input, false, false);
            let candidate = replay(&input, true, false);
            let bad = replay(&input, false, true);
            let len = size as usize / 4;
            assert_ne!(baseline[2 * len - 1], bad[2 * len - 1], "B20 omission not detected");
            for (round, (a, c)) in baseline.chunks_exact(len).zip(candidate.chunks_exact(len)).enumerate() {
                let fields = [("xyzw", 0..4*N), ("S", 4*N..4*N+S), ("B", 4*N+S..len)];
                for (name, range) in fields {
                    let (x, y) = (&a[range.clone()], &c[range]);
                    if let Some(i) = x.iter().zip(y).position(|(u,v)| !u.is_finite() || u.to_bits() != v.to_bits()) {
                        panic!("{motion} tick={tick} round={round} {name}[{i}] {} != {}", x[i], y[i]);
                    }
                    if name != "xyzw" {
                        assert_eq!(x.iter().all(|&v| v == 0.0), round == 0 || round == 5);
                    }
                }
                if round == 5 {
                    assert_eq!(&a[..4*N], &baseline[4*len..4*len+4*N]);
                }
                println!("{motion} tick={tick} round={round} identical S_last={} B_last={}", a[4*N+S-1], a[len-1]);
            }
        }
    }
}
