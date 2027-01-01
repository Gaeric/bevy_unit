//! Atlas-backed hair. Optional CPU ponytail replay for motion and capture tests.
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{AsBindGroup, Extent3d, TextureDimension, TextureFormat},
    shader::ShaderRef,
};
use std::path::Path;

#[cfg(feature = "bevy_cloth")]
pub(crate) mod live_skirt;
mod skirt;
mod tail;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
struct Bundle {
    #[texture(100)]
    #[sampler(101)]
    detail: Handle<Image>,
    #[texture(102)]
    #[sampler(103)]
    transfer: Handle<Image>,
}

impl MaterialExtension for Bundle {
    fn fragment_shader() -> ShaderRef {
        "materials/shaders/hs2_realtime.wesl".into()
    }
}

type Hair = ExtendedMaterial<StandardMaterial, Bundle>;

#[derive(Resource)]
pub struct Contact(pub Handle<Image>);

#[derive(Resource, Default)]
pub(crate) struct TurnTick(pub u32);

pub fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<Hair>::default())
        .add_systems(PostStartup, setup)
        .add_observer(skirt::bind)
        .add_systems(Last, skirt::dump.run_if(resource_exists::<skirt::Trace>))
        .add_systems(
            PostUpdate,
            skirt::apply
                .after(update_turn)
                .before(bevy::transform::TransformSystems::Propagate)
                .run_if(resource_exists::<skirt::Trace>),
        )
        .add_systems(
            PostUpdate,
            update_turn
                .before(bevy::transform::TransformSystems::Propagate)
                .run_if(resource_exists::<TurnTick>),
        );
}

fn update_turn(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    args: Res<crate::Args>,
    mut elapsed: Local<std::time::Duration>,
    pending: Query<(), With<crate::bake::InitialBake>>,
    children: Query<&Children, With<crate::CharacterRoot>>,
    target: Res<TurnTick>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut character: Single<&mut Transform, With<crate::CharacterRoot>>,
    mut hair: Single<
        (&Mesh3d, &mut Transform, &mut tail::dynamics::Turn),
        Without<crate::CharacterRoot>,
    >,
    mut exit: MessageWriter<AppExit>,
) {
    // Live playback owns TurnTick in Update. Never seek ahead of the skirt receipt.
    #[cfg(feature = "bevy_cloth")]
    let wall_clock = args.play_turn && !args.live_skirt;
    #[cfg(not(feature = "bevy_cloth"))]
    let wall_clock = args.play_turn;
    let tick = if wall_clock {
        if children.is_empty() || !pending.is_empty() {
            return;
        }
        if keys.just_pressed(KeyCode::Space) {
            *elapsed = std::time::Duration::ZERO;
        } else {
            *elapsed += time.delta();
        }
        let end = if args.skirt_trace.is_some() { 120 } else { 600 };
        (elapsed.as_nanos() * u128::from(crate::motion::TICK_HZ) / 1_000_000_000).min(end) as u32
    } else {
        target.0
    };
    let (handle, transform, turn) = &mut *hair;
    if tick == turn.tick {
        return;
    }
    let Some(yaw) = meshes
        .get_mut(&handle.0)
        .and_then(|mut mesh| turn.seek(&mut mesh, tick))
    else {
        error!("Cannot reconstruct ponytail at tick {tick}");
        exit.write(AppExit::error());
        return;
    };
    transform.rotation = Quat::from_rotation_y(yaw as f32);
    character.rotation = transform.rotation;
}

fn texture(
    data: &mut &[u8],
    size: UVec2,
    levels: u32,
    format: TextureFormat,
    repeat: bool,
) -> Option<Image> {
    let channels = match format {
        TextureFormat::R8Unorm => 1,
        TextureFormat::Rg8Unorm => 2,
        TextureFormat::Rgba8Unorm => 4,
        _ => return None,
    };
    let bytes = (0..levels)
        .map(|i| (size.x >> i) * (size.y >> i) * channels)
        .sum::<u32>();
    let pixels = data.split_off(..bytes as usize)?;
    let mut image = Image::new_uninit(
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.mip_level_count = levels;
    image.data = Some(pixels.to_vec());
    let mut sampler = ImageSamplerDescriptor::linear();
    if repeat {
        sampler.address_mode_u = ImageAddressMode::Repeat;
        sampler.address_mode_v = ImageAddressMode::Repeat;
    }
    image.sampler = ImageSampler::Descriptor(sampler);
    Some(image)
}

fn take<const N: usize>(bytes: &mut &[u8]) -> Option<[u8; N]> {
    bytes.split_off(..N)?.try_into().ok()
}

fn decode(data: &[u8]) -> Option<(Mesh, [Image; 4])> {
    if data.len() > 16 + 8 * 1024 * 1024 {
        return None;
    }
    let mut body = data.strip_prefix(b"HS2R0001")?;
    let vertices = u32::from_le_bytes(take(&mut body)?) as usize;
    let triangles = u32::from_le_bytes(take(&mut body)?) as usize;
    if !(1..=65535).contains(&vertices) || !(1..=27331).contains(&triangles) {
        return None;
    }
    let mut positions = Vec::with_capacity(vertices);
    let mut normals = Vec::with_capacity(vertices);
    let mut tangents = Vec::with_capacity(vertices);
    let mut uv = Vec::with_capacity(vertices);
    let mut detail_uv = Vec::with_capacity(vertices);
    for _ in 0..vertices {
        let mut v = [0.0; 14];
        for component in &mut v {
            *component = f32::from_le_bytes(take(&mut body)?);
        }
        if !v.iter().all(|x| x.is_finite()) {
            return None;
        }
        positions.push([v[0], v[1], v[2]]);
        normals.push([v[3], v[4], v[5]]);
        // Static identity transform, no tangent-space normal map. Reuse W for
        // root attenuation, tie flag and contour strips instead of a float4.
        tangents.push([v[6], v[7], v[8], v[13]]);
        uv.push([v[9], v[10]]);
        detail_uv.push([v[11], v[12]]);
    }
    let mut indices = Vec::with_capacity(triangles * 3);
    for _ in 0..triangles * 3 {
        let index = u16::from_le_bytes(take(&mut body)?);
        if index as usize >= vertices {
            return None;
        }
        indices.push(index);
    }
    let images = [
        texture(
            &mut body,
            UVec2::splat(1024),
            6,
            TextureFormat::Rgba8Unorm,
            false,
        )?,
        texture(
            &mut body,
            UVec2::new(512, 256),
            9,
            TextureFormat::Rg8Unorm,
            true,
        )?,
        texture(
            &mut body,
            UVec2::splat(64),
            1,
            TextureFormat::Rg8Unorm,
            false,
        )?,
        texture(
            &mut body,
            UVec2::splat(512),
            1,
            TextureFormat::R8Unorm,
            false,
        )?,
    ];
    if !body.is_empty() {
        return None;
    }
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, tangents)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_1, detail_uv)
    .with_inserted_indices(Indices::U16(indices));
    Some((mesh, images))
}

fn read_asset() -> Vec<u8> {
    let path = Path::new(&crate::shared_assets_path()).join("materials/hs2_realtime.bin");
    std::fs::read(path).expect("Missing hs2_realtime.bin. Run tools/build_realtime.py")
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<Hair>>,
    args: Res<crate::Args>,
    mut character: Single<&mut Transform, With<crate::CharacterRoot>>,
) {
    let data = read_asset();
    let (mut mesh, [atlas, detail, transfer, contact]) =
        decode(&data).expect("Invalid hs2_realtime.bin");
    let mut transform = Transform::IDENTITY;
    let mut playback = None;
    if args.turn_tick.is_some() || args.play_turn {
        let tick = args.turn_tick.unwrap_or(0);
        let mut turn = tail::dynamics::Turn::bind(&mesh, args.rigid_tail)
            .expect("Invalid HS2 ponytail binding");
        if args.smooth_turn {
            turn.smooth_start();
            info!("Turn: smooth 60 degrees");
        }
        if args.dynamic_curls {
            turn.enable_curls(&mesh).expect("Invalid HS2 curl binding");
            info!("Turn: dynamic curls enabled");
        }
        if args.dynamic_fringe {
            turn.enable_fringe(&mesh)
                .expect("Invalid HS2 fringe binding");
            info!("Turn: dynamic fringe enabled");
        }
        let yaw = turn.seek(&mut mesh, tick).expect("Invalid HS2 guide");
        transform.rotation = Quat::from_rotation_y(yaw as f32);
        character.rotation = transform.rotation;
        if args.turn_end.is_some() || args.play_turn {
            mesh.asset_usage |= RenderAssetUsages::MAIN_WORLD;
            commands.insert_resource(TurnTick(tick));
            playback = Some(turn);
        }
        info!(
            "Turn tick {tick}: yaw={yaw:.6}, rigid_tail={}, hair_shadow={}",
            args.rigid_tail, !args.no_hair_shadow
        );
    }
    let mut contact = contact;
    if let Some(path) = &args.contact_probe {
        let bytes = std::fs::read(path).expect("Cannot read contact probe");
        assert_eq!(bytes.len(), 512 * 512, "Expected 512x512 R8 probe");
        contact.data = Some(bytes);
        info!("Contact probe: {}", path.display());
    }
    #[cfg(debug_assertions)]
    let contact = if let Some(path) = std::env::var_os("HS2_PROBE_CONTACT_R8") {
        let bytes = std::fs::read(path).expect("contact probe");
        assert_eq!(bytes.len(), 512 * 512);
        let mut probe = contact;
        probe.data = Some(bytes);
        probe
    } else {
        contact
    };
    commands.insert_resource(Contact(images.add(contact)));
    info!(
        "Realtime hair: {} vertices, {} triangles, {} payload bytes",
        mesh.count_vertices(),
        mesh.indices().map_or(0, |i| i.len() / 3),
        data.len() - 16
    );
    let material = Hair {
        base: StandardMaterial {
            base_color_texture: Some(images.add(atlas)),
            alpha_mode: AlphaMode::AlphaToCoverage,
            double_sided: true,
            cull_mode: None,
            ..default()
        },
        extension: Bundle {
            detail: images.add(detail),
            transfer: images.add(transfer),
        },
    };
    let mut hair = commands.spawn((
        Name::new("HS2 realtime hair"),
        transform,
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(material)),
    ));
    if let Some(turn) = playback {
        hair.insert(turn);
    }
    if args.no_hair_shadow {
        hair.insert(bevy::light::NotShadowCaster);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_and_maps_match_the_budget() {
        let mut data = read_asset();
        assert_eq!(data.len() - 16, 7_227_020);
        let (mesh, maps) = decode(&data).unwrap();
        assert_eq!(mesh.indices().unwrap().len(), 23856 * 3);
        assert_eq!(mesh.count_vertices(), 15589);
        assert_eq!(
            maps.map(|t| t.texture_descriptor.mip_level_count),
            [6, 9, 1, 1]
        );
        assert!(decode(&data[1..]).is_none());
        let mut bad_header = data[..16].to_vec();
        bad_header[8..].fill(255);
        assert!(decode(&bad_header).is_none());
        assert!(decode(&data[..data.len() - 1]).is_none());
        let first = 16 + mesh.count_vertices() * 56;
        data[first..first + 2].fill(255);
        assert!(decode(&data).is_none());
    }
}
