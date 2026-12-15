//! Headless production solver setup shared by the GPU tests and benchmark.

use bevy::{
    app::PluginsState,
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        mesh::allocator::MeshAllocatorSettings,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::BufferUsages,
        settings::{WgpuSettings, WgpuSettingsPriority},
    },
    time::TimeUpdateStrategy,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use bevy_cloth::{
    ClothPlugin,
    debug::{ClothDebugPlugin, timing::ClothGpuTimings},
};
use std::{
    thread,
    time::{Duration, Instant},
};

#[path = "readback.rs"]
mod readback;
pub use readback::positions;

pub(super) const TIMEOUT: Duration = Duration::from_secs(60);

pub fn app(dt: f64) -> App {
    let mut app = App::new();
    // Functionality enables the adapter's supported features, including optional
    // timestamps. Forcing timestamp feature bits would reject unsupported devices.
    let settings = WgpuSettings {
        priority: WgpuSettingsPriority::Functionality,
        ..default()
    };
    #[cfg(test)]
    let plugins = DefaultPlugins.build().disable::<bevy::log::LogPlugin>();
    #[cfg(not(test))]
    let plugins = DefaultPlugins.set(bevy::log::LogPlugin {
        level: bevy::log::Level::WARN,
        ..default()
    });
    app.add_plugins(
        plugins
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
