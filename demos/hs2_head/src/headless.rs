//! Capture one complete frame. Never read back the neutral textures during startup.

use bevy::{
    app::ScheduleRunnerPlugin,
    camera::RenderTarget,
    prelude::*,
    render::{
        ExtractSchedule, MainWorld, RenderApp,
        camera::TemporalJitter,
        render_resource::{CachedPipelineState, PipelineCache, PollType, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
    world_serialization::WorldInstanceReady,
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use crate::{Args, StudioKey, bake::InitialBake, key_transform};

pub struct HeadlessPlugin {
    pub benchmark: bool,
}

impl Plugin for HeadlessPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: crate::shared_assets_path(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>(),
        )
        .add_plugins(ScheduleRunnerPlugin::run_loop(if self.benchmark {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(1.0 / 60.0)
        }))
        .init_resource::<Capture>()
        .add_observer(setup_target)
        .add_observer(|_: On<WorldInstanceReady>, mut capture: ResMut<Capture>| {
            capture.scene_ready = true;
        })
        .add_systems(Update, capture_when_ready);
        app.sub_app_mut(RenderApp)
            .add_systems(ExtractSchedule, report_pipelines);
    }
}

// Readbacks can finish out of order. The request, not the callback, owns the tick.
#[derive(Component)]
struct FrameTick(u32);

#[derive(Resource, Default)]
struct Capture {
    scene_ready: bool,
    pipelines_ready: bool,
    ready_frames: u32,
    measured: u32,
    last_completion: Option<Instant>,
    requested: u32,
    received: u32,
    linear_sum: Vec<f32>,
}

fn setup_target(
    camera: On<Add<Camera3d>>,
    mut commands: Commands,
    args: Res<Args>,
    mut images: ResMut<Assets<Image>>,
) {
    let image =
        Image::new_target_texture(args.width, args.height, TextureFormat::Rgba8UnormSrgb, None);
    commands
        .entity(camera.entity)
        .insert(RenderTarget::Image(images.add(image).into()));
    // Has<TemporalJitter> changes the mesh pipeline key. Warm that exact
    // variant during startup, before requesting the first sample.
    if args.samples > 1 && !args.raytracing {
        commands
            .entity(camera.entity)
            .insert(TemporalJitter { offset: Vec2::ZERO });
    }
}

fn report_pipelines(
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut world: ResMut<MainWorld>,
) {
    let count = world.resource::<Args>().bench_frames;
    let mut capture = world.resource_mut::<Capture>();
    capture.pipelines_ready = cache
        .pipelines()
        .all(|p| matches!(p.state, CachedPipelineState::Ok(_)));
    // Extract runs after the preceding render submission. Synchronize only
    // for explicit benchmarks, and never include a screenshot or a pipeline stall.
    if capture.measured < count && capture.pipelines_ready && capture.ready_frames >= 6 {
        device
            .poll(PollType::wait_indefinitely())
            .expect("benchmark GPU sync");
        let now = Instant::now();
        if let Some(last) = capture.last_completion.replace(now) {
            capture.measured += 1;
            let ms = now.duration_since(last).as_secs_f64() * 1000.0;
            info!("Bench frame {}/{} wall_ms={ms:.3}", capture.measured, count);
        }
    } else {
        capture.last_completion = None;
    }
}

impl Capture {
    fn should_request(&mut self, assets_ready: bool, samples: u32) -> bool {
        // Let readbacks overlap the following draws. Keep large target
        // staging buffers bounded even when rendering 64 samples.
        if self.requested >= samples || self.requested - self.received >= 4 {
            return false;
        }
        if !(self.scene_ready && self.pipelines_ready && assets_ready) {
            self.ready_frames = 0;
            return false;
        }
        // Allow extraction, GPU asset preparation and late pipeline specialization.
        self.ready_frames += 1;
        self.ready_frames >= 3
    }
}

/// A stratified pixel footprint and a sunflower disk on the studio light.
fn sample_offsets(i: u32, samples: u32) -> (Vec2, Vec2) {
    if samples == 1 {
        return (Vec2::ZERO, Vec2::ZERO);
    }
    let t = (i as f32 + 0.5) / samples as f32;
    let y = (i.reverse_bits() as f32 / 4294967296.0 + 0.5 / samples as f32).fract();
    let pixel = Vec2::new(t, y) - Vec2::splat(0.5);
    let disk = Vec2::from_angle(i as f32 * 2.3999631) * t.sqrt();
    (pixel, disk)
}

fn capture_when_ready(
    mut commands: Commands,
    args: Res<Args>,
    mut capture: ResMut<Capture>,
    camera: Single<(Entity, &RenderTarget, Option<&EnvironmentMapLight>), With<Camera3d>>,
    mut key: Query<&mut Transform, With<StudioKey>>,
    pending: Query<Entity, With<InitialBake>>,
    turn: Option<ResMut<crate::realtime::TurnTick>>,
    #[cfg(feature = "bevy_cloth")] mut live: Query<(
        &mut bevy_cloth::ClothRigidBatch,
        &mut bevy_cloth::ClothRigidSync,
    )>,
    mut groom: Query<&mut Visibility, With<crate::groom::Groom>>,
    thickness: Option<Res<crate::portrait::Thickness>>,
    server: Res<AssetServer>,
    time: Res<Time<Real>>,
    mut exit: MessageWriter<AppExit>,
) {
    // The software Vulkan path can spend seconds drawing a million segments.
    let budget =
        if args.stage >= crate::portrait::Stage::Strands && !args.raytracing && !args.extended {
            480.0 + 70.0 * capture.received as f32
        } else {
            180.0 + 10.0 * capture.received as f32
        };
    if time.elapsed_secs() > budget + 60.0 * capture.measured as f32 {
        error!(
            "Capture timeout: scene={}, pending bakes={}, pipelines={}, requested={}, received={}",
            capture.scene_ready,
            pending.iter().count(),
            capture.pipelines_ready,
            capture.requested,
            capture.received
        );
        exit.write(AppExit::error());
        return;
    }
    let (entity, target, environment) = *camera;
    let maps_ready = environment.is_none_or(|env| {
        server.is_loaded(&env.diffuse_map) && server.is_loaded(&env.specular_map)
    });
    // DLSS and Solari maintain their own temporal histories.
    let samples = if args.raytracing { 1 } else { args.samples };
    let thickness_ready = thickness.is_none_or(|map| server.is_loaded(&map.0));
    let ready = pending.is_empty() && maps_ready && thickness_ready;
    // Avoid drawing a million segments during asynchronous texture bakes or
    // while draining the last readbacks. Reveal before counting warmup frames
    // so late material specialization still participates in the pipeline gate.
    if let Ok(mut visibility) = groom.single_mut() {
        if capture.requested >= samples {
            visibility.set_if_neq(Visibility::Hidden);
        } else if capture.scene_ready && ready && *visibility == Visibility::Hidden {
            *visibility = Visibility::Inherited;
            capture.ready_frames = 0;
            return;
        }
    }
    if let (Some(start), Some(end), Some(mut tick)) = (args.turn_tick, args.turn_end, turn) {
        if capture.should_request(ready, end - start + 1) {
            #[cfg(feature = "bevy_cloth")]
            if args.live_skirt {
                let Ok(stream) = live.single_mut() else {
                    return;
                };
                if !crate::realtime::live_skirt::capture_tick(
                    stream,
                    capture.requested,
                    end,
                    args.smooth_turn,
                ) {
                    return;
                }
            }
            tick.0 = start + capture.requested;
            capture.requested += 1;
            info!("Requesting turn tick {}", tick.0);
            commands
                .spawn((Screenshot(target.clone()), FrameTick(tick.0)))
                .observe(save_frame);
        }
        return;
    }
    if capture.should_request(ready, samples) && capture.measured >= args.bench_frames {
        if samples > 1 {
            let (offset, disk) = sample_offsets(capture.requested, samples);
            commands.entity(entity).insert(TemporalJitter { offset });
            for mut transform in &mut key {
                *transform = key_transform(disk);
            }
        }
        capture.requested += 1;
        info!("Requesting sample {}/{}", capture.requested, samples);
        commands
            .spawn(Screenshot(target.clone()))
            .observe(save_frame);
    }
}

fn save_frame(
    event: On<ScreenshotCaptured>,
    args: Res<Args>,
    mut capture: ResMut<Capture>,
    frames: Query<&FrameTick>,
    mut exit: MessageWriter<AppExit>,
) {
    let mut path = args
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("output/00000.png"));
    let mut total_frames = 1;
    if let (Some(start), Some(end)) = (args.turn_tick, args.turn_end) {
        let Ok(frame) = frames.get(event.entity) else {
            error!("Missing tick on turn readback");
            exit.write(AppExit::error());
            return;
        };
        path.push(format!("{:04}.png", frame.0));
        total_frames = end - start + 1;
    }
    let mut save = || -> Result<bool, Box<dyn std::error::Error>> {
        let mut rgb = event.image.clone().try_into_dynamic()?.to_rgb8();
        let samples = if args.raytracing { 1 } else { args.samples };
        capture.received += 1;
        // Log sparse frame statistics so regressions can detect even one
        // incomplete capture hidden by the average of many samples.
        let mut moments = (0.0_f64, 0.0_f64, 0.0_f64);
        for px in rgb.pixels().step_by(97) {
            let luma =
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            moments.0 += luma;
            moments.1 += luma * luma;
            moments.2 += 1.0;
        }
        let mean = moments.0 / moments.2;
        let stddev = (moments.1 / moments.2 - mean * mean).max(0.0).sqrt();
        info!(
            "Readback {} mean={mean:.2} std={stddev:.2}",
            capture.received
        );
        if samples > 1 {
            // ScreenshotCaptured is already tone mapped. Average in display-linear
            // space to avoid a dark fringe where hair overlaps the background.
            let decode: [f32; 256] =
                std::array::from_fn(|i| Srgba::gamma_function(i as f32 / 255.0));
            capture.linear_sum.resize(rgb.as_raw().len(), 0.0);
            for (sum, &value) in capture.linear_sum.iter_mut().zip(rgb.as_raw()) {
                *sum += decode[value as usize];
            }
            if capture.received < samples {
                return Ok(false);
            }
            for (value, &sum) in rgb.as_mut().iter_mut().zip(&capture.linear_sum) {
                *value =
                    (Srgba::gamma_function_inverse(sum / samples as f32) * 255.0).round() as u8;
            }
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        rgb.save(&path)?;
        Ok(true)
    };
    match save() {
        Ok(false) => (),
        Err(err) => {
            error!("Cannot save {}: {err}", path.display());
            exit.write(AppExit::error());
        }
        Ok(true) => {
            info!("Saved {}", path.display());
            if capture.received >= total_frames {
                exit.write(AppExit::Success);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_bakes_and_late_pipelines_then_captures_once() {
        let mut capture = Capture::default();
        assert!(!capture.should_request(true, 1));
        capture.scene_ready = true;
        capture.pipelines_ready = true;
        assert!(!capture.should_request(false, 1));
        assert!(!capture.should_request(true, 1));
        assert!(!capture.should_request(true, 1));
        capture.pipelines_ready = false;
        assert!(!capture.should_request(true, 1));
        capture.pipelines_ready = true;
        assert!(!capture.should_request(true, 1));
        assert!(!capture.should_request(true, 1));
        assert!(capture.should_request(true, 1));
        capture.requested = 1;
        assert!(!capture.should_request(true, 1));
    }

    #[test]
    fn sample_domains_and_single_exposure_center() {
        assert_eq!(sample_offsets(0, 1), (Vec2::ZERO, Vec2::ZERO));
        for n in 2..=64 {
            for i in 0..n {
                let (pixel, light) = sample_offsets(i, n);
                assert!(pixel.abs().max_element() <= 0.5);
                assert!(light.length() <= 1.0);
            }
        }
    }
}
