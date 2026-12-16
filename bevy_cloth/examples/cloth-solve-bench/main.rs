//! Fixed-budget tinyNeDO ticks. One cloth stays alive across warmup and measurement.

use bevy::{prelude::*, render::renderer::RenderAdapterInfo, time::TimeUpdateStrategy};
use bevy_cloth::{
    Cloth, ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdMaterial, FixedAttachment,
    debug::timing::{ClothGpuTimings, TimingSnapshot, TimingStage, TimingStatus},
};
use std::{
    thread,
    time::{Duration, Instant},
};

mod fixture;
#[path = "../../tests/support/headless.rs"]
mod runner;

const USAGE: &str = "usage: cloth-solve-bench --realtime [ticks: 1..600] [side: 25|33|41|64|128|201] [--stages]\nDefaults: 30 measured ticks after 5 warmup ticks, all grids, tick totals only.";
const WARMUP: u64 = 5;
// Vertices per side, sweeps per substep. The 41x41 case uses the Attach budget.
const CASES: [(u32, u32); 6] = [(25, 6), (33, 8), (41, 4), (64, 8), (128, 8), (201, 8)];
const SUBSTEPS: u32 = 2;

fn options(args: &[String]) -> Result<(u64, Option<u32>), String> {
    let ticks = args
        .first()
        .map_or("30", String::as_str)
        .parse()
        .map_err(|_| USAGE)?;
    let side = args
        .get(1)
        .map(|arg| arg.parse())
        .transpose()
        .map_err(|_| USAGE)?;
    if args.len() > 2
        || !(1..=600).contains(&ticks)
        || side.is_some_and(|n| !CASES.iter().any(|&(size, _)| size == n))
    {
        return Err(USAGE.into());
    }
    Ok((ticks, side))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args.last().map(String::as_str), Some("--help" | "-h")) {
        println!("{USAGE}");
        return Ok(());
    }
    let args = match args.as_slice() {
        [mode, rest @ ..] if mode == "--realtime" => rest,
        _ => return Err(USAGE.into()),
    };
    let (args, stages) = match args {
        [args @ .., flag] if flag == "--stages" => (args, true),
        _ => (args, false),
    };
    let (ticks, selected) = options(args)?;
    let mut app = runner::app(1.0 / 60.0);
    app.world_mut()
        .resource_mut::<ClothGpuTimings>()
        .set_stage_detail(stages);
    let adapter = app.world().resource::<RenderAdapterInfo>();
    println!(
        "adapter={} type={:?} backend={:?} driver={} {}",
        adapter.name, adapter.device_type, adapter.backend, adapter.driver, adapter.driver_info
    );
    println!(
        "tinyNeDO v3 FP32 streaming | 60 Hz | 1 m hanging grid | no contact | warmup={WARMUP} ticks={ticks}"
    );
    if stages {
        println!("Stage timestamps enabled where supported; compare against a totals-only run.");
    }
    let header = "Vertices  Substeps  Iters  Samples  Mean GPU (ms)  Peak GPU (ms)";
    if !stages {
        println!("{header}");
    }
    for (side, iterations) in CASES {
        if selected.is_some_and(|n| n != side) {
            continue;
        }
        let stats = measure(&mut app, side, iterations, ticks)?;
        if stages {
            println!("\n{header}");
        }
        print!(
            "{:>8}  {SUBSTEPS:>8}  {iterations:>5}  {:>7}",
            side * side,
            stats.samples
        );
        if unavailable(stats.status) {
            println!("  unavailable: {:?}", stats.status);
            break;
        }
        let mean = stats.mean_tick_ms.ok_or("missing tick mean")?;
        let peak = stats.peak.as_ref().ok_or("missing tick peak")?.milliseconds;
        if !mean.is_finite() || mean <= 0.0 || !peak.is_finite() || peak < mean {
            return Err(format!("invalid GPU timestamps: mean={mean}, peak={peak}"));
        }
        println!("  {mean:>13.4}  {peak:>13.4}");
        if stages {
            if stats.status == TimingStatus::Detailed {
                print_stages(&stats, iterations, mean)?;
            } else {
                println!("  Stage timing unavailable: need in-pass timestamps and query capacity.");
            }
        }
    }
    Ok(())
}

fn print_stages(stats: &TimingSnapshot, iterations: u32, mean: f64) -> Result<(), String> {
    // No contact in this fixture: predict, gradient, 13 kernels, apply, velocity.
    if stats.stage_totals.len() != 17 {
        return Err(format!(
            "incomplete stage timings: {:?}",
            stats.stage_totals
        ));
    }
    println!("  Stage               Calls/tick    ms/tick    us/call    % tick");
    for total in &stats.stage_totals {
        let calls = match total.stage {
            TimingStage::Predict | TimingStage::Velocity => SUBSTEPS,
            _ => SUBSTEPS * iterations,
        };
        if total.calls != u64::from(calls) * stats.samples {
            return Err(format!("expected {calls} calls/tick: {total:?}"));
        }
        let ms = total.milliseconds / stats.samples as f64;
        let us = 1000.0 * ms / f64::from(calls);
        let percent = 100.0 * ms / mean;
        println!(
            "  {:<18}  {calls:>10}  {ms:>9.4}  {us:>9.2}  {percent:>8.2}",
            total.stage.label()
        );
    }
    Ok(())
}

fn unavailable(status: TimingStatus) -> bool {
    matches!(status, TimingStatus::Unsupported | TimingStatus::OutputOnly)
}

fn measure(
    app: &mut App,
    side: u32,
    iterations: u32,
    ticks: u64,
) -> Result<TimingSnapshot, String> {
    let (rest, triangles) = fixture::square_grid(side);
    let mesh = runner::add_mesh(app.world_mut(), &rest, &triangles);
    let pins = [0, side - 1].map(|particle| FixedAttachment {
        particle,
        position: rest[particle as usize],
    });
    // Match native/vulkan/bench_vulkan.cpp's density, corner pins and membrane
    // coefficients. Bending uses our per-rest-edge-length convention instead.
    let entity = app
        .world_mut()
        .spawn((
            Mesh3d(mesh.clone()),
            Cloth {
                particle_mass: 0.28 / ((side - 1) as f32).powi(2),
                stretch_compliance: 0.0,
                bend_compliance: 0.0,
                attachments: pins.to_vec(),
                collision_margin: 0.0,
                double_sided: false,
            },
            ClothUniformMass,
            ClothSolver::TinyNedoV3,
            ClothVbdMaterial {
                shear: 30.0,
                area: 30.0,
                bend: 0.005,
                ..default()
            },
            ClothStepSettings {
                gravity: Vec3::NEG_Y * 9.81,
                substeps: SUBSTEPS,
                iterations,
            },
        ))
        .id();

    // Upload and initialize the tick cursor before the first fixed update.
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    app.update();
    app.update();
    let warmup = window(app, entity, WARMUP)?;
    if unavailable(warmup.status) {
        return Ok(warmup);
    }
    let stats = window(app, entity, ticks)?;
    let points = runner::positions(app, &mesh, rest.len()).ok_or("missing solved output mesh")?;
    if let Some(i) = points.iter().position(|p| !p.is_finite()) {
        return Err(format!("{side}x{side}: nonfinite position at vertex {i}"));
    }
    for pin in pins {
        if points[pin.particle as usize] != pin.position {
            return Err(format!("{side}x{side}: pin {} moved", pin.particle));
        }
    }
    if points == rest {
        return Err(format!("{side}x{side}: no free vertex moved"));
    }
    app.world_mut().despawn(entity);
    app.world_mut()
        .resource_mut::<Assets<Mesh>>()
        .remove(mesh.id());
    app.update();
    Ok(stats)
}

/// Reset statistics, not the optimizer or the cloth. Keep at most two queries
/// pending so the bounded readback pool never silently biases the mean.
fn window(app: &mut App, entity: Entity, ticks: u64) -> Result<TimingSnapshot, String> {
    app.world_mut()
        .resource_mut::<ClothGpuTimings>()
        .set_target(Some(entity));
    let mut sent = 0;
    let mut deadline = Instant::now() + runner::TIMEOUT;
    loop {
        let stats = app.world().resource::<ClothGpuTimings>().snapshot();
        if stats.skipped != 0 || stats.samples > sent {
            return Err(format!("invalid sample count: sent={sent}, {stats:?}"));
        }
        if stats.samples == ticks || unavailable(stats.status) {
            app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
            app.world_mut()
                .resource_mut::<ClothGpuTimings>()
                .set_target(None);
            return Ok(stats);
        }
        if Instant::now() >= deadline {
            return Err(format!("GPU timing stalled: sent={sent}, {stats:?}"));
        }
        let advance = sent < ticks && sent - stats.samples < 2;
        if advance {
            sent += 1;
            deadline = Instant::now() + runner::TIMEOUT;
        } else {
            thread::sleep(Duration::from_millis(1));
        }
        app.insert_resource(TimeUpdateStrategy::FixedTimesteps(u32::from(advance)));
        app.update();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realtime_accepts_only_known_grids_and_bounded_sample_counts() {
        assert_eq!(options(&[]), Ok((30, None)));
        assert_eq!(options(&["1".into(), "41".into()]), Ok((1, Some(41))));
        assert!(options(&["0".into()]).is_err());
        assert!(options(&["601".into()]).is_err());
        assert!(options(&["30".into(), "40".into()]).is_err());
        assert!(options(&["30".into(), "41".into(), "--curve".into()]).is_err());
    }

    #[test]
    #[ignore = "requires GPU encoder timestamps"]
    fn realtime_counts_only_measured_ticks_across_grid_changes() {
        let mut app = runner::app(1.0 / 60.0);
        for (side, iterations, ticks) in [(25, 6, 7), (41, 4, 1)] {
            let before = app.world().resource::<Time<Fixed>>().elapsed();
            let stats = measure(&mut app, side, iterations, ticks).expect("timed trajectory");
            assert_eq!(stats.status, TimingStatus::TotalsOnly);
            assert_eq!(stats.samples, ticks);
            assert_eq!(stats.skipped, 0);
            assert!(stats.stage_totals.is_empty());
            let clock = app.world().resource::<Time<Fixed>>();
            assert_eq!(
                clock.elapsed() - before,
                clock.timestep() * (WARMUP + ticks) as u32
            );
        }
        app.world_mut()
            .resource_mut::<ClothGpuTimings>()
            .set_stage_detail(true);
        let stats = measure(&mut app, 33, 8, 3).expect("profiled trajectory");
        assert_eq!(stats.samples, 3);
        if stats.status == TimingStatus::Detailed {
            assert_eq!(stats.stage_totals.len(), 17);
            for total in &stats.stage_totals {
                let per_tick = match total.stage {
                    TimingStage::Predict | TimingStage::Velocity => 2,
                    _ => 16,
                };
                assert_eq!(total.calls, 3 * per_tick, "{:?}", total.stage);
            }
        } else {
            assert_eq!(stats.status, TimingStatus::TotalsOnly);
            assert!(stats.stage_totals.is_empty());
        }
    }
}
