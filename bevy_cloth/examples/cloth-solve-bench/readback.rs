//! Bulk readback of the production mesh, outside the measured solve.

use bevy::{
    prelude::*,
    render::{
        RenderApp,
        mesh::{RenderMesh, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_resource::{
            BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType,
            VertexFormat,
        },
        renderer::{RenderDevice, RenderQueue},
    },
};

pub(super) fn positions(
    app: &App,
    mesh: &Handle<Mesh>,
    expected_count: usize,
) -> Option<Vec<Vec3>> {
    let world = app.sub_app(RenderApp).world();
    let render_mesh = world
        .resource::<RenderAssets<RenderMesh>>()
        .get(mesh.id())?;
    let allocation = world
        .resource::<MeshAllocator>()
        .mesh_vertex_slice(&mesh.id())?;
    let count = render_mesh.vertex_count;
    assert_eq!(
        count as usize, expected_count,
        "GPU mesh vertex count mismatch"
    );
    assert!(
        count > 0 && count <= allocation.range.end - allocation.range.start,
        "invalid GPU mesh range"
    );
    let layout = render_mesh
        .layout
        .0
        .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])
        .expect("position layout");
    let position = &layout.attributes[0];
    assert_eq!(position.format, VertexFormat::Float32x3);

    // Copy complete interleaved records in one command. Allocation ranges use
    // vertex units, while the position attribute offset is relative to each record.
    let stride = layout.array_stride;
    let start = u64::from(allocation.range.start) * stride;
    let size = u64::from(count) * stride;
    let device = world.resource::<RenderDevice>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("cloth benchmark mesh readback"),
        size,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(allocation.buffer, start, &staging, 0, size);
    let submission = world.resource::<RenderQueue>().submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |result| result.expect("map mesh output"));
    device
        .poll(PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(super::TIMEOUT),
        })
        .expect("wait for mesh output");
    let bytes = slice.get_mapped_range().expect("mapped mesh output");
    let offset = position.offset as usize;
    let points = bytes
        .chunks_exact(stride as usize)
        .map(|vertex| Vec3::from_array(bytemuck::pod_read_unaligned(&vertex[offset..offset + 12])))
        .collect();
    drop(bytes);
    staging.unmap();
    Some(points)
}
