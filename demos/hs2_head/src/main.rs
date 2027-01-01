use crate::bake::BakeMatPlugin;
use crate::ext_mat::ExtMatPlugin;
use crate::headless::HeadlessPlugin;
use crate::raytracing::DemoRTPlugin;
use crate::sphere::SphereBakePlugin;
use crate::{camera::OrbitCameraPlugin, mat_convert::MatConvertPlugin};
use bevy::camera::{Exposure, Hdr, ShadowLodOrigin};
use bevy::core_pipeline::Skybox;
use bevy::light::CascadeShadowConfigBuilder;
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};
use bevy::render::view::{ColorGrading, DebandDither, Tonemapping};
use clap::{Parser, ValueEnum};
use std::path::{Path, PathBuf};

mod bake;
mod camera;
mod ext_mat;
mod groom;
mod headless;
mod mat_convert;
mod motion;
mod portrait;
mod raytracing;
mod realtime;
mod sphere;

#[cfg(feature = "dlss")]
mod dlss;

#[cfg(feature = "dlss")]
use crate::dlss::DemoDlssPlugin;
#[cfg(feature = "dlss")]
use bevy::anti_alias::dlss::DlssProjectId;

/// The shared workspace `assets/` directory.
///
/// This crate lives in `demos/hs2_head`, but the GLB/ktx2/dds assets and the
/// WGSL shaders stay in the workspace root's `assets/`. Bevy resolves asset
/// paths relative to `CARGO_MANIFEST_DIR`, so we point `AssetPlugin` back at
/// the shared directory instead of relying on a default `assets/` folder here.
pub(crate) fn shared_assets_path() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets")
        .to_string_lossy()
        .into_owned()
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum View {
    Portrait,
    Front,
    Profile,
    Crown,
    Curl,
    CurlTurn,
    Eyes,
    Oblique,
    Ear,
    Bust,
    Tail,
    Skirt,
    Motion,
    Original,
}

#[derive(Parser, Debug, Resource)]
#[command(group(clap::ArgGroup::new("turn_motion").args(["play_turn", "turn_tick"])))]
struct Args {
    #[arg(short = 'o', long)]
    orbit: bool,
    /// Use the original outdoor sky and sun instead of the studio.
    #[arg(short = 'l', long, conflicts_with = "flat")]
    light: bool,
    /// Use the original ambient-only lighting for comparisons.
    #[arg(long)]
    flat: bool,
    /// Low fill and a grazing rear light for the transmission test.
    #[arg(long, conflicts_with_all = ["light", "flat"])]
    backlight: bool,
    /// Forward shading preset. Realtime uses the compact mesh, groom the full curves.
    #[arg(long, value_enum, default_value = "realtime", conflicts_with_all = ["extended", "raytracing"])]
    stage: portrait::Stage,
    #[arg(short = 'r', long, conflicts_with = "extended")]
    raytracing: bool,

    #[arg(short = 'd', long, requires = "raytracing")]
    dlss: bool,

    /// Explicitly select the default compute-baked materials.
    #[arg(short = 'b', long, conflicts_with = "extended")]
    bake: bool,
    /// Compare with the older extended materials.
    #[arg(long)]
    extended: bool,
    /// Enable nylon on the extended body material. Press N to toggle.
    #[arg(long, conflicts_with_all = ["bake", "raytracing"])]
    nylon: bool,
    /// Start with the smoke variant. Press H to switch variants.
    #[arg(long, requires = "nylon")]
    smoke: bool,
    /// Use the original lower-leg camera and lighting for nylon comparisons.
    #[arg(long, conflicts_with = "view")]
    leg_view: bool,
    /// Enable the independent checker sphere experiment.
    #[arg(long)]
    sphere: bool,
    #[arg(long, value_enum, default_value = "portrait")]
    view: View,
    #[arg(long, default_value_t = 1920, value_parser = clap::value_parser!(u32).range(1..=8192))]
    width: u32,
    #[arg(long, default_value_t = 1080, value_parser = clap::value_parser!(u32).range(1..=8192))]
    height: u32,
    /// Subpixel and key-light samples for a static headless raster image.
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=64),
          conflicts_with_all = ["orbit", "raytracing"])]
    samples: u32,
    /// Measure synchronized, warmed up headless frames before taking a screenshot.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=10000),
          conflicts_with_all = ["orbit", "raytracing"])]
    bench_frames: u32,
    /// Freeze the 60 Hz turn replay at this tick before rendering any samples.
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=600),
          conflicts_with_all = ["extended", "raytracing", "nylon", "leg_view", "bench_frames"])]
    turn_tick: Option<u32>,
    /// Save each tick from --turn-tick through this tick to the --output directory.
    #[arg(long, requires_all = ["turn_tick", "output"], conflicts_with = "orbit",
          value_parser = clap::value_parser!(u32).range(0..=600))]
    turn_end: Option<u32>,
    /// Play the turn once in the interactive view. Press Space to restart.
    #[arg(long, requires = "orbit", conflicts_with_all = ["turn_tick", "extended", "raytracing", "nylon", "leg_view"])]
    play_turn: bool,
    /// Ease the 60-degree turn in and out over the same half second (no trace playback).
    #[arg(long, requires = "turn_motion", conflicts_with = "skirt_trace")]
    smooth_turn: bool,
    /// Drive the skirt GPU solver without a trace. With --play-turn: P pauses/resumes,
    /// Space rebuilds the solver and restarts after 45 stationary warmup ticks.
    #[cfg(feature = "bevy_cloth")]
    #[arg(long, conflicts_with_all = ["skirt_trace", "skirt_dump", "rigid_tail"])]
    live_skirt: bool,
    /// Fuse single-workgroup GS suffixes without changing the 24x4 budget.
    #[cfg(feature = "bevy_cloth")]
    #[arg(long, requires = "live_skirt")]
    skirt_tail64: bool,
    /// Descend directly into the nearer BVH child for rigid skirt contacts.
    #[cfg(feature = "bevy_cloth")]
    #[arg(long, requires = "live_skirt")]
    skirt_direct_bvh: bool,
    /// Replay a 121-frame C2c world-space skirt trace with the turn.
    #[arg(long)]
    skirt_trace: Option<PathBuf>,
    /// Number of stationary pre-roll frames stored before the 121-frame turn.
    #[arg(long, requires = "skirt_trace", default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=120))]
    skirt_warmup: u32,
    /// Audit the posed render vertices (world metres) during a headless sequence.
    #[arg(long, requires_all = ["skirt_trace", "turn_end"])]
    skirt_dump: Option<PathBuf>,
    /// Rigid control at exactly the same turn pose, without ponytail simulation.
    #[arg(long, requires = "turn_tick")]
    rigid_tail: bool,
    /// Simulate the two temple curls during the realtime turn.
    #[arg(long, requires = "turn_motion")]
    dynamic_curls: bool,
    /// Add limited secondary motion to the fringe and both face-framing locks.
    #[arg(long, requires = "turn_motion")]
    dynamic_fringe: bool,
    /// Diagnostic control: remove hair from shadow maps only.
    #[arg(long, requires = "turn_tick")]
    no_hair_shadow: bool,
    /// Diagnostic only: substitute a 512x512 raw R8 head contact map on a frozen turn.
    #[arg(long, requires = "turn_tick", conflicts_with_all = ["orbit", "turn_end"])]
    contact_probe: Option<PathBuf>,
    /// Headless image path (default: demos/hs2_head/output/00000.png).
    #[arg(long)]
    output: Option<PathBuf>,
}

fn main() {
    let mut app = App::new();

    let mut args = Args::parse();
    if args.skirt_trace.is_some()
        && !args.play_turn
        && args.turn_end.or(args.turn_tick).is_none_or(|t| t > 120)
    {
        use clap::CommandFactory;
        Args::command()
            .error(
                clap::error::ErrorKind::ArgumentConflict,
                "--skirt-trace requires --play-turn or turn ticks in 0..=120",
            )
            .exit();
    }
    if let (Some(first), Some(end)) = (args.turn_tick, args.turn_end) {
        if end < first || args.samples != 1 {
            use clap::CommandFactory;
            Args::command()
                .error(
                    clap::error::ErrorKind::ArgumentConflict,
                    "--turn-end requires --samples 1 and end >= start",
                )
                .exit();
        }
    }
    if (args.turn_tick.is_some() || args.play_turn) && args.stage != portrait::Stage::Realtime {
        use clap::CommandFactory;
        Args::command()
            .error(
                clap::error::ErrorKind::ArgumentConflict,
                "turn replay requires --stage realtime",
            )
            .exit();
    }
    // Keep the original N/H controls available even when starting with bare legs.
    if args.leg_view {
        args.flat = !args.light;
        args.extended = !args.bake && !args.raytracing;
    }
    if args.nylon {
        args.extended = true;
    }

    #[cfg(feature = "dlss")]
    app.insert_resource(DlssProjectId(bevy::asset::uuid::uuid!(
        "33c8d314-856c-4fc3-9d36-6cfbd95dcde3"
    )));

    if args.dlss {
        #[cfg(feature = "dlss")]
        app.add_plugins(DemoDlssPlugin);

        #[cfg(not(feature = "dlss"))]
        warn!("dlss feature not support");
    }

    if args.orbit {
        app.add_plugins(OrbitCameraPlugin);
    } else {
        app.add_plugins(HeadlessPlugin {
            benchmark: args.bench_frames > 0,
        });
    }

    #[cfg(feature = "bevy_cloth")]
    if args.live_skirt {
        if !args.play_turn
            && (args.turn_tick != Some(0) || args.turn_end.is_none_or(|end| end > 120))
        {
            use clap::CommandFactory;
            Args::command()
                .error(
                    clap::error::ErrorKind::ArgumentConflict,
                    "--live-skirt requires --orbit --play-turn or --turn-tick 0 --turn-end 0..120",
                )
                .exit();
        }
        realtime::live_skirt::install(&mut app, args.play_turn);
    }
    if args.light {
        app.add_observer(added_lights);
    } else if !args.flat {
        app.add_observer(studio_lights);
    }

    if args.raytracing {
        app.add_plugins(DemoRTPlugin);
    }

    app.add_plugins(MatConvertPlugin);
    if args.extended {
        app.add_plugins(ExtMatPlugin);
    } else {
        app.add_plugins(BakeMatPlugin);
        if !args.raytracing {
            portrait::install(&mut app, args.stage);
        }
    }

    if args.sphere {
        app.add_plugins(SphereBakePlugin);
    }

    app.insert_resource(GlobalAmbientLight {
        brightness: if args.light || args.flat {
            1000.0
        } else if args.backlight {
            15.0
        } else {
            45.0
        },
        ..default()
    });

    app.insert_resource(args);
    app.add_systems(Startup, setup_camera);
    app.add_systems(Startup, setup);
    app.run();
}

#[derive(Component)]
struct CharacterRoot;

fn setup(mut commands: Commands, asset_server: Res<AssetServer>) {
    let hs2_head = asset_server
        .load(GltfAssetLabel::Scene(0).from_asset("materials/hs2_body_greybox_mini_2.glb"));

    commands.spawn((
        WorldAssetRoot(hs2_head),
        Transform::from_scale(Vec3::new(10.0, 10.0, 10.0)),
        CharacterRoot,
    ));
}

fn setup_camera(mut commands: Commands, args: Res<Args>, mut images: ResMut<Assets<Image>>) {
    if args.leg_view {
        commands.spawn((
            Hdr,
            Camera3d::default(),
            Transform::from_xyz(4.0, 6.0, 8.25).looking_at(Vec3::new(0.0, 6.0, -0.25), Dir3::Y),
        ));
        return;
    }
    // Eye line is at y=18.9 in the scaled GLB. Use a long lens for the
    // close-ups so distance changes do not exaggerate the nose.
    let (target, yaw, distance, rise, fov): (_, f32, _, _, f32) = match args.view {
        View::Portrait => (Vec3::new(0.0, 18.83, 0.2), 22.0, 9.0, 0.23, 20.5),
        View::Front => (Vec3::new(0.0, 18.83, 0.2), 0.0, 9.0, 0.10, 20.5),
        View::Profile => (Vec3::new(0.0, 19.04, 0.0), 71.0, 9.0, -1.20, 18.0),
        View::Crown => (Vec3::new(0.0, 19.89, -0.22), 27.0, 9.0, 1.55, 9.8),
        View::Curl => (Vec3::new(0.815, 18.39, -0.05), 65.0, 6.5, -0.60, 15.0),
        View::CurlTurn => (Vec3::new(0.61, 18.43, -0.35), 106.0, 7.0, -0.25, 15.5),
        View::Eyes => (Vec3::new(0.0, 18.90, 0.65), 0.0, 6.0, 0.0, 7.0),
        View::Oblique => (Vec3::new(0.12, 18.90, 0.68), 42.0, 6.0, 0.03, 6.5),
        View::Ear => (Vec3::new(0.05, 18.74, 0.10), 66.0, 9.0, -1.15, 11.5),
        View::Bust => (Vec3::new(0.0, 17.77, 0.0), -16.0, 13.0, 0.70, 24.0),
        View::Tail => (Vec3::new(-0.65, 18.35, -1.1), -144.0, 12.0, 0.25, 24.0),
        View::Skirt => (Vec3::new(0.0, 12.55, -0.2), 30.0, 13.0, 1.35, 23.0),
        View::Motion => (Vec3::new(0.0, 15.62, -0.45), -108.0, 22.0, 0.65, 29.0),
        View::Original => (Vec3::new(0.0, 15.0, 0.0), 0.0, 20.0, 3.0, 45.0),
    };
    let (sin, cos) = yaw.to_radians().sin_cos();
    let eye = target + Vec3::new(distance * sin, rise, distance * cos);
    let transform = Transform::from_translation(eye).looking_at(target, Dir3::Y);
    let mut camera = commands.spawn((
        Hdr,
        ShadowLodOrigin,
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: fov.to_radians(),
            ..default()
        }),
        transform,
    ));
    if !args.light && !args.flat {
        // Give AgX a gentle contrast curve without lifting blacks or
        // clipping the bright hair and corneal reflections.
        let mut grading = ColorGrading::default();
        grading.global.post_saturation = 1.08;
        for section in grading.all_sections_mut() {
            section.gamma = 0.86;
            section.gain = 1.04;
        }
        camera.insert((
            grading,
            Tonemapping::AgX,
            DebandDither::Enabled,
            Exposure { ev100: 9.05 },
        ));
        if !args.raytracing {
            camera.insert(Skybox {
                image: Some(images.add(backdrop())),
                brightness: 590.0,
                rotation: transform.rotation,
            });
        }
    }
}

/// A spot on a slate paper sweep, aligned with the initial camera.
/// The background does not change the reflection or diffuse probes.
fn backdrop() -> Image {
    const SIDE: usize = 256;
    let mut bytes = [17, 21, 31, 255].repeat(6 * SIDE * SIDE);
    // Bevy samples a left-handed cube, so the camera looks down +Z.
    for y in 0..SIDE {
        for x in 0..SIDE {
            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / SIDE as f32;
            let d = (uv - Vec2::new(0.47, 0.53)) / Vec2::new(0.145, 0.12);
            let weight = (-d.length_squared()).exp();
            let color = Vec3::new(17., 21., 31.) + weight * Vec3::new(69., 86., 92.);
            let index = 4 * (4 * SIDE * SIDE + y * SIDE + x);
            bytes[index..index + 3].copy_from_slice(&color.to_array().map(|c| c.round() as u8));
        }
    }
    let mut sky = Image::new(
        Extent3d {
            width: SIDE as u32,
            height: SIDE as u32,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    sky.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    sky
}

#[derive(Component)]
struct StudioKey;

fn key_transform(offset: Vec2) -> Transform {
    let center = Transform::from_xyz(-0.54, 0.43, 1.0).looking_at(Vec3::ZERO, Dir3::Y);
    let position = center.translation + center.rotation * (0.32 * offset).extend(0.0);
    Transform::from_translation(position).looking_at(Vec3::ZERO, Dir3::Y)
}

fn studio_lights(
    camera: On<Add<Camera3d>>,
    mut commands: Commands,
    server: Res<AssetServer>,
    args: Res<Args>,
) {
    commands.insert_resource(ClearColor(Color::srgb_u8(34, 42, 56)));
    commands.entity(camera.entity).insert(EnvironmentMapLight {
        diffuse_map: server.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2"),
        specular_map: server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2"),
        intensity: if args.backlight { 230.0 } else { 475.0 },
        ..default()
    });
    // Warm key with contact-hardening shadows. Concentrate the first
    // cascade on the face rather than splitting it across the eyes.
    commands.spawn((
        StudioKey,
        DirectionalLight {
            color: Color::srgb(1.0, 0.935, 0.86),
            illuminance: if args.backlight { 780.0 } else { 3150.0 },
            shadow_maps_enabled: true,
            soft_shadow_size: Some(0.09),
            shadow_depth_bias: 0.006,
            shadow_normal_bias: 1.2,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            first_cascade_far_bound: 15.0,
            maximum_distance: 36.0,
            ..default()
        }
        .build(),
        key_transform(Vec2::ZERO),
    ));
    // Broad frontal fill lifts the eyes under the fringe and supplies a
    // moving corneal reflection. Its radius controls the specular footprint.
    commands.spawn((
        PointLight {
            color: Color::srgb(1.0, 0.95, 0.92),
            intensity: if args.backlight { 52_000.0 } else { 160_000.0 },
            radius: 0.63,
            range: 14.0,
            ..default()
        },
        Transform::from_xyz(2.45, 20.55, 4.5),
    ));
    // A cool edge separates the unlit side of the hair from the backdrop.
    commands.spawn((
        DirectionalLight {
            color: if args.backlight {
                Color::WHITE
            } else {
                Color::srgb(0.72, 0.84, 1.0)
            },
            illuminance: if args.backlight { 7800.0 } else { 3250.0 },
            shadow_maps_enabled: true,
            shadow_depth_bias: 0.006,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 1,
            maximum_distance: 30.0,
            ..default()
        }
        .build(),
        if args.backlight {
            Transform::from_xyz(-0.38, -0.05, -1.0)
        } else {
            Transform::from_xyz(0.78, 0.55, -0.85)
        }
        .looking_at(Vec3::ZERO, Dir3::Y),
    ));
}

fn added_lights(camera: On<Add<Camera3d>>, mut commands: Commands, asset_server: Res<AssetServer>) {
    commands.spawn((
        DirectionalLight {
            illuminance: light_consts::lux::FULL_DAYLIGHT,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_rotation(Quat::from_xyzw(
            -0.13334629,
            -0.86597735,
            -0.3586996,
            0.3219264,
        )),
    ));

    let skybox_handler = asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2");

    commands.entity(camera.entity).insert((
        Skybox {
            brightness: 5000.0,
            image: Some(skybox_handler.clone()),
            ..default()
        },
        EnvironmentMapLight {
            diffuse_map: asset_server.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2"),
            specular_map: asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2"),
            intensity: 2500.0,
            ..default()
        },
    ));
}
