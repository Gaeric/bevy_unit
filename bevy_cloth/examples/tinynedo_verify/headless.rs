//! Single-threaded render scheduling and readback of the actual output mesh.

use bevy::{
    app::PluginsState,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        mesh::{
            RenderMesh,
            allocator::{MeshAllocator, MeshAllocatorSettings},
        },
        pipelined_rendering::PipelinedRenderingPlugin,
        render_asset::RenderAssets,
        render_resource::{
            BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType,
            VertexFormat,
        },
        renderer::{RenderDevice, RenderQueue},
    },
    time::TimeUpdateStrategy,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use bevy_cloth::ClothPlugin;
use std::{
    thread,
    time::{Duration, Instant},
};

pub fn app(step: Duration) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(ClothPlugin)
    .insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    app.world_mut()
        .resource_mut::<Time<Fixed>>()
        .set_timestep(step);
    app.sub_app_mut(RenderApp)
        .world_mut()
        .resource_mut::<MeshAllocatorSettings>()
        .extra_buffer_usages |= BufferUsages::COPY_SRC;
    let deadline = Instant::now() + Duration::from_secs(30);
    while app.plugins_state() == PluginsState::Adding {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for the render device"
        );
        thread::sleep(Duration::from_millis(1));
    }
    app.finish();
    app.cleanup();
    app
}

pub fn positions(app: &App, mesh: &Handle<Mesh>) -> Option<[Vec3; 4]> {
    let world = app.sub_app(RenderApp).world();
    let render_mesh = world
        .resource::<RenderAssets<RenderMesh>>()
        .get(mesh.id())?;
    let allocation = world
        .resource::<MeshAllocator>()
        .mesh_vertex_slice(&mesh.id())?;
    let layout = render_mesh
        .layout
        .0
        .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])
        .expect("position layout");
    assert_eq!(layout.attributes[0].format, VertexFormat::Float32x3);
    let first =
        u64::from(allocation.range.start) * layout.array_stride + layout.attributes[0].offset;
    const XYZ_BYTES: u64 = 12;
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("tinyNeDO hang mesh readback"),
        size: 4 * XYZ_BYTES,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    for i in 0..4 {
        encoder.copy_buffer_to_buffer(
            allocation.buffer,
            first + i * layout.array_stride,
            &staging,
            i * XYZ_BYTES,
            XYZ_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |result| result.expect("map mesh output"));
    device
        .poll(PollType::wait_indefinitely())
        .expect("wait for mesh output");
    let bytes = slice.get_mapped_range().expect("mapped mesh output");
    let points = std::array::from_fn(|i| {
        Vec3::from_array(bytemuck::pod_read_unaligned(&bytes[12 * i..12 * (i + 1)]))
    });
    drop(bytes);
    staging.unmap();
    Some(points)
}
