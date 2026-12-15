//! Headless production solver setup for isolated solves and continuous ticks.

use bevy::{
    app::PluginsState,
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        mesh::allocator::MeshAllocatorSettings,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{BufferUsages, CachedPipelineState, PipelineCache, PipelineDescriptor},
        settings::{WgpuSettings, WgpuSettingsPriority},
    },
    time::TimeUpdateStrategy,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use bevy_cloth::{
    Cloth, ClothPlugin, ClothSolver, ClothStepSettings, ClothUniformMass,
    debug::{
        ClothDebugPlugin,
        timing::{ClothGpuTimings, TimingStatus},
    },
};
use std::{
    thread,
    time::{Duration, Instant},
};

use super::fixture::Fixture;

#[path = "readback.rs"]
mod readback;

pub fn positions(app: &App, mesh: &Handle<Mesh>, count: usize) -> Vec<Vec3> {
    readback::positions(app, mesh, count).expect("missing solved output mesh")
}

pub(super) const TIMEOUT: Duration = Duration::from_secs(60);

pub fn app(dt: f64) -> App {
    let mut app = App::new();
    // Functionality enables the adapter's supported features, including optional
    // timestamps. Forcing timestamp feature bits would reject unsupported devices.
    let settings = WgpuSettings {
        priority: WgpuSettingsPriority::Functionality,
        ..default()
    };
    app.add_plugins(
        DefaultPlugins
            .set(bevy::log::LogPlugin {
                level: bevy::log::Level::WARN,
                ..default()
            })
            .disable::<bevy::audio::AudioPlugin>()
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                render_creation: settings.into(),
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins((ClothPlugin, ClothDebugPlugin))
    .insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    app.world_mut()
        .resource_mut::<Time<Fixed>>()
        .set_timestep(Duration::from_secs_f64(dt));
    app.world_mut()
        .resource_mut::<ClothGpuTimings>()
        .set_stage_detail(false);
    app.sub_app_mut(RenderApp)
        .world_mut()
        .resource_mut::<MeshAllocatorSettings>()
        .extra_buffer_usages |= BufferUsages::COPY_SRC;

    let deadline = Instant::now() + TIMEOUT;
    while app.plugins_state() == PluginsState::Adding {
        assert!(Instant::now() < deadline, "timed out waiting for GPU setup");
        thread::sleep(Duration::from_millis(1));
    }
    app.finish();
    app.cleanup();
    app
}

pub fn add_mesh(world: &mut World, rest: &[Vec3], triangles: &[[u32; 3]]) -> Handle<Mesh> {
    let positions: Vec<_> = rest.iter().map(|p| p.to_array()).collect();
    let normals = vec![[0.0, 0.0, 1.0]; positions.len()];
    let indices = triangles.iter().flatten().copied().collect();
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_indices(Indices::U32(indices));
    world.resource_mut::<Assets<Mesh>>().add(mesh)
}

fn spawn_case(
    world: &mut World,
    fixture: &Fixture,
    solver: ClothSolver,
    iterations: u32,
) -> (Entity, Handle<Mesh>) {
    let mesh = add_mesh(world, &fixture.rest, &fixture.triangles);
    let entity = world
        .spawn((
            Mesh3d(mesh.clone()),
            Cloth {
                particle_mass: fixture.particle_mass,
                stretch_compliance: 0.0,
                bend_compliance: 0.0,
                attachments: fixture.pins.clone(),
                collision_margin: 0.0,
                double_sided: false,
            },
            ClothUniformMass,
            solver,
            fixture.material,
            ClothStepSettings {
                gravity: Vec3::ZERO,
                substeps: 1,
                iterations,
            },
        ))
        .id();
    (entity, mesh)
}

fn pin_mask(fixture: &Fixture) -> Vec<bool> {
    assert_eq!(
        fixture.rest.len(),
        fixture.initial.len(),
        "fixture vertex count mismatch"
    );
    let mut pinned = vec![false; fixture.rest.len()];
    let mut displaced = false;
    for pin in &fixture.pins {
        let i = pin.particle as usize;
        assert!(i < pinned.len(), "pin index {i} outside fixture");
        assert_eq!(
            fixture.initial[i], pin.position,
            "pin {i}: incorrect initial target"
        );
        pinned[i] = true;
        displaced |= pin.position != fixture.rest[i];
    }
    assert!(displaced, "expected a displaced benchmark pin");
    for (i, &fixed) in pinned.iter().enumerate() {
        if !fixed {
            assert_eq!(
                fixture.initial[i], fixture.rest[i],
                "free particle {i} must start at rest"
            );
        }
    }
    pinned
}

fn wait_for_initial(app: &mut App, solver: ClothSolver, mesh: &Handle<Mesh>, fixture: &Fixture) {
    // A displaced pin proves mesh writeback ran. For elastic-only VBD, the
    // tick cursor also needs these three pipelines; writeback alone isn't enough.
    // tinyNeDO creates its solve pipelines directly during cloth upload.
    let required: &[&str] = match solver {
        ClothSolver::TinyNedoV3 => &[],
        ClothSolver::Vbd => &["predict_vbd", "solve_vbd_color", "xpbd update_velocity"],
        _ => panic!("unsupported benchmark solver: {solver:?}"),
    };
    let deadline = Instant::now() + TIMEOUT;
    loop {
        app.update();
        let cache = app.sub_app(RenderApp).world().resource::<PipelineCache>();
        let missing = required.iter().find(|&&label| {
            !cache.pipelines().any(|entry| {
                matches!(&entry.descriptor, PipelineDescriptor::ComputePipelineDescriptor(p) if p.label.as_deref() == Some(label))
                    && matches!(entry.state, CachedPipelineState::Ok(_))
            })
        });
        if missing.is_none()
            && let Some(points) = readback::positions(app, mesh, fixture.rest.len())
            && fixture
                .pins
                .iter()
                .all(|pin| points[pin.particle as usize] == pin.position)
        {
            for (i, (point, expected)) in points.iter().zip(&fixture.initial).enumerate() {
                assert_eq!(
                    point, expected,
                    "{solver:?}: incorrect initial GPU position at {i}"
                );
            }
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{solver:?}: timed out waiting for pin writeback or pipeline {missing:?}"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn tick_ms(app: &mut App, solver: ClothSolver) -> Option<f64> {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let stats = app.world().resource::<ClothGpuTimings>().snapshot();
        assert_eq!(
            stats.skipped, 0,
            "{solver:?}: dropped the only timing sample"
        );
        match stats.status {
            TimingStatus::Unsupported | TimingStatus::OutputOnly => return None,
            TimingStatus::TotalsOnly if stats.samples != 0 => {
                assert_eq!(stats.samples, 1, "{solver:?}: expected one timed tick");
                let ms = stats.mean_tick_ms.expect("missing whole-tick GPU time");
                assert!(
                    ms.is_finite() && ms > 0.0,
                    "{solver:?}: invalid GPU time {ms} ms"
                );
                return Some(ms);
            }
            TimingStatus::Pending | TimingStatus::TotalsOnly => (),
            status => panic!("{solver:?}: unexpected whole-tick timing status {status:?}"),
        }
        assert!(
            Instant::now() < deadline,
            "{solver:?}: timed out waiting for GPU tick time: {stats:?}"
        );
        app.update(); // Poll asynchronous timestamp readback without requesting another tick.
        thread::sleep(Duration::from_millis(1));
    }
}

/// Returns output positions and, if requested and supported, whole-tick GPU milliseconds.
pub fn solve(
    app: &mut App,
    fixture: &Fixture,
    solver: ClothSolver,
    iterations: u32,
    timed: bool,
) -> (Vec<Vec3>, Option<f64>) {
    assert!(iterations > 0, "a solve requires at least one iteration");
    let world = app.world_mut();
    assert!(
        world.query::<&Cloth>().iter(world).next().is_none(),
        "benchmark requires an isolated cloth"
    );
    let pinned = pin_mask(fixture);
    let (entity, mesh) = spawn_case(world, fixture, solver, iterations);
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    wait_for_initial(app, solver, &mesh, fixture);
    app.world_mut()
        .resource_mut::<ClothGpuTimings>()
        .set_target(timed.then_some(entity));
    // Give the solver a paused frame with all pipelines ready to initialize its
    // tick cursor, and extract the target before submitting the only fixed tick.
    app.update();
    let before = app.world().resource::<Time<Fixed>>().elapsed();
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.update();
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    let clock = app.world().resource::<Time<Fixed>>();
    assert_eq!(
        clock.elapsed() - before,
        clock.timestep(),
        "expected one fixed tick"
    );

    let points = positions(app, &mesh, pinned.len());
    let mut free_particle_moved = false;
    for (i, &point) in points.iter().enumerate() {
        assert!(
            point.is_finite(),
            "{solver:?}: nonfinite output at particle {i}: {point:?}"
        );
        let start = fixture.initial[i];
        if pinned[i] {
            assert_eq!(point, start, "{solver:?}: hard pin {i} moved");
        } else if point.distance(start) > 1e-7 {
            free_particle_moved = true;
        }
    }
    assert!(
        free_particle_moved,
        "{solver:?}: tick did not move a free particle"
    );
    let ms = if timed { tick_ms(app, solver) } else { None };

    let world = app.world_mut();
    world.resource_mut::<ClothGpuTimings>().set_target(None);
    assert!(world.despawn(entity));
    world.resource_mut::<Assets<Mesh>>().remove(mesh.id());
    app.update(); // Propagate despawn/removal before the next solve.
    (points, ms)
}
