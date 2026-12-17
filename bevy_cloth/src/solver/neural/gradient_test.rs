//! Check both physics boundaries: energy gradient in, accepted displacement out.

use bevy::{
    asset::RenderAssetUsages,
    ecs::system::RunSystemOnce,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::renderer::RenderDevice,
};

use super::NeuralCloth;
use crate::{
    components::{
        Cloth, ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdMaterial, FixedAttachment,
    },
    prepare::{ConstraintSchedule, PreparedCloth, prepare_added_cloths},
    solver::{gpu::ClothBuffers, layout::StepParams},
};

#[path = "../../../tests/support/tinynedo_potential.rs"]
mod potential;
use potential::{AREA, BEND, DT, MASS, REST, SHEAR, TRIANGLES};

// With a binary-exact timestep and acceleration, both the f32 upload and the
// f64 energy see exactly the same inertial targets, distinct from the history.
const GRAVITY: Vec3 = Vec3::new(1.0, -8.0, 2.0);

fn prepare_cloth() -> (PreparedCloth, StepParams) {
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        REST.map(|p| p.to_array()).to_vec(),
    )
    .with_inserted_indices(Indices::U32(TRIANGLES.into_iter().flatten().collect()));
    let mut world = World::new();
    let mut meshes = Assets::<Mesh>::default();
    let handle = meshes.add(mesh);
    world.insert_resource(meshes);
    world.insert_resource(Time::<Fixed>::from_seconds(DT));
    let entity = world
        .spawn((
            Mesh3d(handle),
            GlobalTransform::IDENTITY,
            Cloth {
                particle_mass: MASS,
                stretch_compliance: 0.0,
                bend_compliance: 0.0,
                attachments: [0, 1]
                    .map(|i| FixedAttachment {
                        particle: i,
                        position: REST[i as usize],
                    })
                    .to_vec(),
                collision_margin: 0.0,
                double_sided: false,
            },
            ClothUniformMass,
            ClothSolver::TinyNedoV3,
            ClothVbdMaterial {
                shear: SHEAR,
                area: AREA,
                bend: BEND,
                ..default()
            },
            ClothStepSettings {
                gravity: GRAVITY,
                substeps: 1,
                iterations: 1,
            },
        ))
        .id();
    world.run_system_once(prepare_added_cloths).unwrap();
    world
        .entity_mut(entity)
        .take::<(PreparedCloth, StepParams)>()
        .expect("prepared neural fixture")
}

fn read_rows(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tinyNeDO test: readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().expect("map gradient readback");
    bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec()
}

#[test]
#[ignore = "requires a compute-capable wgpu adapter (e.g. Vulkan/Lavapipe)"]
fn neural_gradient_matches_finite_difference() {
    let (mut prepared, step) = prepare_cloth();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = bevy::tasks::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) =
        bevy::tasks::block_on(adapter.request_device(&Default::default())).unwrap();
    let render_device = RenderDevice::from(device);
    let buffers = ClothBuffers::new(&render_device, &prepared, &step);
    let ConstraintSchedule::TinyNedoV3 {
        rest,
        material,
        graph,
        ..
    } = &prepared.schedule
    else {
        panic!("expected neural schedule");
    };
    assert_eq!((rest.membranes.len(), rest.hinges.len()), (2, 1));
    let neural = NeuralCloth::new(&render_device, &buffers, rest, *material, 0.0, graph).unwrap();

    // Prediction must not overwrite any of the optimizer state from the prior step.
    let history = [
        &neural.network.last_grad,
        &neural.network.last_update,
        &neural.network.log_scale,
    ];
    for buffer in history {
        let data = vec![0.125_f32; buffer.size() as usize / 4];
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data));
    }
    let mut encoder = render_device
        .wgpu_device()
        .create_command_encoder(&Default::default());
    neural.predict(&mut encoder.begin_compute_pass(&Default::default()));
    queue.submit([encoder.finish()]);
    for buffer in history {
        let rows = read_rows(render_device.wgpu_device(), &queue, buffer);
        assert!(rows.iter().all(|row| *row == [0.125; 4]));
    }

    // Stretch and fold the square at both free vertices, leaving both pins fixed.
    let x = [
        REST[0],
        REST[1],
        REST[2] + Vec3::new(0.008, -0.004, 0.018),
        REST[3] + Vec3::new(-0.003, -0.010, -0.007),
    ];
    for (particle, position) in prepared.particles.iter_mut().zip(x) {
        particle.position = position.to_array();
    }
    queue.write_buffer(
        &buffers.particles,
        0,
        bytemuck::cast_slice(&prepared.particles),
    );
    let mut targets = REST;
    for y in &mut targets[2..] {
        *y += (DT * DT) as f32 * GRAVITY;
    }
    let targets = targets.map(|p| p.extend(0.0).to_array());
    // Leave the first four (substep start) rows at REST. No predict or apply dispatch.
    queue.write_buffer(
        &buffers.previous_positions,
        size_of_val(&targets) as u64,
        bytemuck::cast_slice(&targets),
    );

    let device = render_device.wgpu_device();
    let mut encoder = device.create_command_encoder(&Default::default());
    neural.record_gradient(&mut encoder.begin_compute_pass(&Default::default()));
    queue.submit([encoder.finish()]);
    let rows = read_rows(device, &queue, neural.gradient_buffer());
    assert_eq!(rows.len(), x.len());
    assert_eq!(rows[..2], [[0.0, 0.0, 0.0, 1.0]; 2], "fixed rows");
    let expected = potential::gradient(x, GRAVITY);
    for (i, want) in [2, 3].into_iter().zip(expected) {
        assert_eq!(rows[i][3], 0.0, "free pin mask at vertex {i}");
        for axis in 0..3 {
            let got = f64::from(rows[i][axis]);
            let tolerance = 2e-5 + 3e-5 * want[axis].abs(); // N; GPU math is f32
            assert!(
                (got - want[axis]).abs() <= tolerance,
                "dE/dx[{i}][{axis}]: GPU {got}, finite difference {}, tolerance {tolerance} N",
                want[axis]
            );
        }
    }

    // Exercise the production accept kernel with known factors and an active gradient.
    // A tiny x component rounds away at one vertex: history must record the actual step.
    let direction = Vec3::new(1e-9, -0.5, 0.25);
    let scale = Vec3::new(0.125, 0.25, 0.0625);
    let next_log = scale.ln().extend(0.0).to_array();
    let net = &neural.network;
    queue.write_buffer(
        &net.direction,
        0,
        bytemuck::cast_slice(&[direction.extend(0.0).to_array(); 4]),
    );
    queue.write_buffer(
        &net.log_scale,
        16,
        bytemuck::cast_slice(&[next_log, scale.extend(0.0).to_array()]),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    neural
        .apply
        .record(&mut encoder.begin_compute_pass(&Default::default()), 1);
    queue.submit([encoder.finish()]);
    assert_eq!(read_rows(device, &queue, &net.last_grad), rows);
    assert_eq!(read_rows(device, &queue, &net.log_scale)[0], next_log);
    let accepted = read_rows(device, &queue, &net.last_update);
    assert_eq!(accepted[..2], [[0.0; 4]; 2]);
    for i in 2..4 {
        let delta = (x[i] + direction * scale) - x[i];
        assert_eq!(accepted[i], delta.extend(0.0).to_array());
    }
}

#[test]
#[ignore = "requires a compute adapter"]
fn neural_surface_bound_preserves_target_and_accepted_history() {
    let (prepared, mut step) = prepare_cloth();
    step.gravity = [0.0, 0.0, -8.0, 0.0];
    step.collision_margin = 0.01;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = bevy::tasks::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) =
        bevy::tasks::block_on(adapter.request_device(&Default::default())).unwrap();
    let render_device = RenderDevice::from(device);
    let buffers = ClothBuffers::new(&render_device, &prepared, &step);
    let ConstraintSchedule::TinyNedoV3 { rest, material, graph, .. } = &prepared.schedule else {
        panic!("expected neural schedule");
    };
    let neural = NeuralCloth::new(&render_device, &buffers, rest, *material, 20.0, graph).unwrap();
    let device = render_device.wgpu_device();
    // Static z=0 plane. Gravity predicts through it; the bounded iterate is at rest.
    let mut plane = [0.0_f32; 12];
    plane[6] = 1.0;
    queue.write_buffer(&neural.contacts, 0, bytemuck::cast_slice(&[plane; 4]));
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        neural.predict(&mut pass);
        neural.record_gradient(&mut pass);
    }
    queue.submit([encoder.finish()]);
    let g = read_rows(device, &queue, neural.gradient_buffer());
    assert_eq!(g[..2], [[0.0, 0.0, 0.0, 1.0]; 2]);
    for row in &g[2..] {
        let expected = MASS * 8.0 - 20.0 * step.collision_margin;
        assert!((row[2] - expected).abs() < 1e-6, "{row:?}");
    }
    // One vertex moves into the plane, the other stays inside the soft margin.
    let net = &neural.network;
    let mut directions = [[0.0_f32; 4]; 4];
    directions[2][2] = -0.5;
    directions[3][2] = 0.5;
    queue.write_buffer(&net.direction, 0, bytemuck::cast_slice(&directions));
    queue.write_buffer(&net.log_scale, 32, bytemuck::cast_slice(&[0.01_f32; 4]));
    let mut encoder = device.create_command_encoder(&Default::default());
    neural.apply.record(&mut encoder.begin_compute_pass(&Default::default()), 1);
    queue.submit([encoder.finish()]);
    let accepted = read_rows(device, &queue, &net.last_update);
    assert_eq!(accepted[2][2], 0.0);
    assert_eq!(accepted[3][2], 0.005);
}
