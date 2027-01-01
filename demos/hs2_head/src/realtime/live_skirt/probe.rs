//! Drive the real turn systems and GLB solver without a window or camera.

use bevy::{
    app::PluginsState,
    prelude::*,
    render::RenderPlugin,
    time::TimeUpdateStrategy,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use bevy_cloth::{ClothRigidBatch, ClothRigidSync};
use clap::Parser;
use std::time::{Duration, Instant};

use super::{WARMUP, install, playback};
use crate::{
    Args, CharacterRoot,
    realtime::{TurnTick, decode, read_asset, tail::dynamics::Turn, update_turn},
};

fn args() -> Args {
    Args::try_parse_from([
        "demo",
        "--orbit",
        "--view",
        "motion",
        "--play-turn",
        "--live-skirt",
    ])
    .unwrap()
}

#[test]
fn live_is_opt_in_and_excludes_trace() {
    assert!(args().play_turn && args().live_skirt && !args().skirt_tail64);
    assert!(Args::try_parse_from(["demo", "--skirt-tail64"]).is_err());
    assert!(
        Args::try_parse_from(["demo", "--live-skirt", "--skirt-tail64"])
            .unwrap()
            .skirt_tail64
    );
    assert!(!args().skirt_direct_bvh);
    assert!(Args::try_parse_from(["demo", "--skirt-direct-bvh"]).is_err());
    assert!(!args().smooth_turn);
    assert!(Args::try_parse_from(["demo", "--smooth-turn"]).is_err());
    let trace = ["--skirt-trace", "a"];
    let turn = ["demo", "--turn-tick", "0", "--smooth-turn"];
    assert!(Args::try_parse_from(turn.into_iter().chain(trace)).is_err());
    assert!(!Args::try_parse_from(["demo"]).unwrap().live_skirt);
    assert!(Args::try_parse_from(["demo", "--play-turn", "--live-skirt"]).is_err());
    assert!(Args::try_parse_from(["demo", "--live-skirt", "--skirt-trace", "a"]).is_err());
}

#[derive(Default, Resource)]
struct Inject(Option<KeyCode>);

fn inject(mut input: ResMut<ButtonInput<KeyCode>>, mut key: ResMut<Inject>) {
    if let Some(key) = key.0.take() {
        input.press(key);
        input.release(key);
    }
}

mod readback;

fn expected_yaw(tick: u32, smooth: bool) -> f32 {
    let s = f64::from(tick.saturating_sub(30).min(30)) / 60.;
    let degrees = if smooth {
        720. * s.powi(2) - 960. * s.powi(3)
    } else {
        120. * s
    };
    degrees.to_radians() as f32
}

fn setup(interactive: bool, smooth: bool) -> (App, Entity) {
    let mut app = App::new();
    let mut plugins = DefaultPlugins
        .set(AssetPlugin {
            file_path: crate::shared_assets_path(),
            ..default()
        })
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
        .disable::<bevy::audio::AudioPlugin>();
    if !interactive {
        plugins = plugins.disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>();
    }
    app.add_plugins(plugins);
    if !interactive {
        readback::enable(&mut app);
    }
    install(&mut app, interactive);
    let mut config = args();
    // Exercise the opt-in split mesh against an ordinary per-color direct mesh.
    config.skirt_tail64 = true;
    config.skirt_direct_bvh = std::env::var_os("HS2_DIRECT_BVH_PROBE").is_some();
    config.smooth_turn = smooth;
    app.insert_resource(config)
        .init_resource::<TurnTick>()
        .init_resource::<Inject>()
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            90,
        )))
        .add_systems(Startup, crate::setup)
        .add_systems(Update, inject.before(playback::drive))
        .add_systems(
            PostUpdate,
            update_turn.before(bevy::transform::TransformSystems::Propagate),
        );
    let deadline = Instant::now() + Duration::from_secs(150);
    while app.plugins_state() == PluginsState::Adding {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    app.finish();
    app.cleanup();
    let (mut mesh, _) = decode(&read_asset()).unwrap();
    mesh.asset_usage |= bevy::asset::RenderAssetUsages::MAIN_WORLD;
    let mut tail = Turn::bind(&mesh, false).unwrap();
    if smooth {
        tail.smooth_start();
        tail.enable_curls(&mesh).unwrap();
        tail.enable_fringe(&mesh).unwrap();
    }
    tail.seek(&mut mesh, 0).unwrap();
    let handle = app.world_mut().resource_mut::<Assets<Mesh>>().add(mesh);
    let hair = app.world_mut().spawn((Mesh3d(handle), tail)).id();
    (app, hair)
}

#[test]
#[ignore = "requires a compute-capable GPU adapter and HS2 assets"]
fn interactive_reset() {
    let smooth = std::env::var_os("HS2_SMOOTH_PROBE").is_some();
    let (mut app, hair) = setup(true, smooth);
    let deadline = Instant::now() + Duration::from_secs(150);
    let mut streams = app
        .world_mut()
        .query::<(Entity, &ClothRigidBatch, &ClothRigidSync)>();
    let mut root = app
        .world_mut()
        .query_filtered::<&Transform, With<CharacterRoot>>();
    let mut frame = |key| {
        assert!(Instant::now() < deadline);
        app.world_mut().resource_mut::<Inject>().0 = key;
        app.update();
        let world = app.world();
        let tick = world.resource::<TurnTick>().0;
        assert_eq!(world.get::<Turn>(hair).unwrap().tick, tick);
        let rotation = world.get::<Transform>(hair).unwrap().rotation;
        assert_eq!(root.single(world).unwrap().rotation, rotation);
        let yaw = expected_yaw(tick, smooth);
        assert!(rotation.abs_diff_eq(Quat::from_rotation_y(yaw), 2e-7));
        let (id, batch, sync) = streams.single(world).ok()?;
        assert!(world.get::<bevy_cloth::ClothGsTail64>(id).is_some());
        assert_eq!(
            world.get::<bevy_cloth::ClothRigidDirectBvh>(id).is_some(),
            world.resource::<Args>().skirt_direct_bvh
        );
        let recorded = sync.recorded();
        assert!(batch.sequence - recorded <= 1);
        if tick != 0 {
            assert!((WARMUP + u64::from(tick)..=WARMUP + u64::from(tick) + 1).contains(&recorded));
        }
        Some((id, batch.sequence, tick))
    };
    let mut last = 0;
    let first = loop {
        if let Some((id, _, tick)) = frame(None) {
            assert!((last..=last + 1).contains(&tick));
            last = tick;
            if tick == 42 {
                break id;
            }
        }
    };
    let paused = frame(Some(KeyCode::KeyP)).unwrap();
    for _ in 0..5 {
        assert_eq!(frame(None), Some(paused));
    }
    frame(Some(KeyCode::KeyP));
    while frame(None).unwrap().2 == last {}
    let (new, seq, tick) = frame(Some(KeyCode::Space)).unwrap();
    assert_ne!(new, first);
    assert_eq!((seq, tick), (0, 0));
    last = 0;
    while last < 120 {
        let (id, seq, tick) = frame(None).unwrap();
        assert_eq!(id, new);
        assert!((last..=last + 1).contains(&tick));
        if seq <= WARMUP {
            assert_eq!(tick, 0);
        }
        last = tick;
    }
    assert_eq!(frame(None), Some((new, WARMUP + 120, 120)));
}
