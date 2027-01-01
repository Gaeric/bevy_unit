//! Headless HS2 skirt capture. See demos/hs2_head/tools/verify_skirt_gpu.py.

use bevy::{prelude::*, render::renderer::RenderAdapterInfo, time::TimeUpdateStrategy};
use bevy_cloth::{
    Cloth, ClothDynamicAttachments, ClothSolver, ClothStepSettings, DynamicAttachment,
    FixedAttachment, MeshCollider,
    debug::timing::{ClothGpuTimings, TimingStatus},
};
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    time::Instant,
};

#[path = "../tests/support/headless.rs"]
mod runner;

const N: usize = 1113;

// Fixed-size, little-endian fixture. One solver particle per welded position,
// not per GLB vertex. Render attributes stay with the original asset.
struct Skirt {
    rest: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    waist: Vec<u32>,
    proxies: [[f32; 4]; 3],
}

impl Skirt {
    fn read(path: &str) -> std::io::Result<Self> {
        let data = std::fs::read(path)?;
        let mut bytes = data.as_slice();
        let mut magic = [0; 8];
        bytes.read_exact(&mut magic)?;
        assert_eq!(&magic, b"HS2SKIN1");
        assert_eq!(bytes.len(), (3 * N + 3 * 2122 + 42 + 12) * 4);
        let mut words = bytes.chunks_exact(4);
        let mut next = || words.next().expect("fixture word").try_into().unwrap();
        let rest = (0..N)
            .map(|_| Vec3::from_array(std::array::from_fn(|_| f32::from_le_bytes(next()))))
            .collect();
        let triangles = (0..2122)
            .map(|_| std::array::from_fn(|_| u32::from_le_bytes(next())))
            .collect();
        let waist = (0..42).map(|_| u32::from_le_bytes(next())).collect();
        let proxies = std::array::from_fn(|_| std::array::from_fn(|_| f32::from_le_bytes(next())));
        Ok(Self {
            rest,
            triangles,
            waist,
            proxies,
        })
    }
}

// Same f64 triangle soup as the independent X1 oracle. Keep face IDs and winding.
fn torso_mesh(world: &mut World, fixture: &str) -> std::io::Result<Handle<Mesh>> {
    let bytes = std::fs::read(std::path::Path::new(fixture).with_file_name("torso.bin"))?;
    assert_eq!(bytes.len(), 30304 * 3 * 3 * 8);
    let mut words = bytes.chunks_exact(8);
    let mut next = || f64::from_le_bytes(words.next().unwrap().try_into().unwrap()) as f32;
    let vertices: Vec<_> = (0..30304 * 3)
        .map(|_| Vec3::new(next(), next(), next()))
        .collect();
    let triangles: Vec<_> = (0..30304).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    Ok(runner::add_mesh(world, &vertices, &triangles))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [fixture, output, solver, motion, ticks, settings @ ..] = args.as_slice() else {
        return Err("hs2-skirt INPUT OUTPUT gs|gs-tail64|jacobi zero|still|turn|contact|torso TICKS [MARGIN_MM SUBSTEPS SWEEPS BEND_COMPLIANCE]".into());
    };
    // Holdout action: same displacement and interval, zero endpoint velocity.
    let batched = settings.get(5).is_some_and(|m| m.starts_with("batch"));
    let smooth = settings.get(5).is_some_and(|m| m.ends_with("smooth"));
    let (settings, drag, warmup) = match settings {
        [base @ .., d, w] if settings.len() == 8 && motion == "torso" => {
            (base, d.parse::<f32>()?, w.parse::<u32>()?)
        }
        _ => (settings, 0.0, 0),
    };
    assert!(drag.is_finite() && drag >= 0.0 && warmup <= 120);
    // Split one 60 Hz output interval into multiple solver ticks. The hold
    // control repeats the same endpoint with identical stabilization cadence.
    let (settings, rate, hold) = match settings {
        [base @ .., n, mode] if settings.len() == 6 && motion == "torso" => {
            assert!(matches!(
                mode.as_str(),
                "sample" | "hold" | "smooth" | "batch" | "batch-smooth"
            ));
            (base, n.parse::<u32>()?, mode == "hold")
        }
        _ => (settings, 1, false),
    };
    let (margin_mm, substeps, iterations, bend_compliance) = match settings {
        [] => (3.0_f32, 12, 4, 5000.0_f32),
        [m, n, k, b] if motion == "torso" => (m.parse()?, n.parse()?, k.parse()?, b.parse()?),
        _ => return Err("invalid settings".into()),
    };
    assert!(bend_compliance.is_finite() && bend_compliance >= 0.0);
    assert!((0.0..=10.0).contains(&margin_mm));
    assert!((1..=64).contains(&substeps) && (1..=32).contains(&iterations));
    let tail64 = solver == "gs-tail64";
    let direct = solver == "gs-direct";
    let solver = match solver.as_str() {
        "gs-direct" if batched => ClothSolver::ColoredGs,
        "gs" | "gs-tail64" => ClothSolver::ColoredGs,
        "jacobi" => ClothSolver::Jacobi,
        _ => return Err("invalid solver".into()),
    };
    let moving = match motion.as_str() {
        "still" | "zero" => false,
        "turn" | "contact" | "torso" => true,
        _ => return Err("invalid motion".into()),
    };
    let ticks: u32 = ticks.parse()?;
    assert!((1..=600).contains(&ticks));
    let skirt = Skirt::read(fixture)?;
    let mut out = BufWriter::new(File::create_new(output)?);
    assert!((1..=24).contains(&rate) && substeps % rate == 0);
    if batched {
        assert_eq!(substeps, rate);
    }
    let updates = if batched { 1 } else { rate };
    let mut app = runner::app(1.0 / f64::from(60 * updates));
    println!("pose_rate={rate} hold={hold}");
    let adapter = app.world().resource::<RenderAdapterInfo>();
    println!(
        "adapter={} type={:?} backend={:?} driver={} {}",
        adapter.name, adapter.device_type, adapter.backend, adapter.driver, adapter.driver_info
    );
    let world = app.world_mut();
    let joint = world
        .spawn((Transform::IDENTITY, Visibility::default()))
        .id();
    if motion == "torso" {
        let body = torso_mesh(world, fixture)?;
        world.spawn((Mesh3d(body), MeshCollider, ChildOf(joint)));
        println!("torso_faces=30304 margin_mm={margin_mm}");
    } else if motion == "contact" {
        for [x, y, z, radius] in skirt.proxies {
            let sphere = Sphere::new(radius).mesh().ico(3)?;
            let handle = world.resource_mut::<Assets<Mesh>>().add(sphere);
            world.spawn((
                Mesh3d(handle),
                MeshCollider,
                Transform::from_xyz(x, y, z),
                ChildOf(joint),
            ));
        }
    }
    let mut attachments = Vec::new();
    let mut pins = Vec::new();
    for particle in skirt.waist {
        let position = skirt.rest[particle as usize];
        if moving {
            pins.push(DynamicAttachment {
                particle,
                target: joint,
                local_offset: position,
            });
        } else {
            attachments.push(FixedAttachment { particle, position });
        }
    }
    let mesh = runner::add_mesh(world, &skirt.rest, &skirt.triangles);
    let mut cloth = world.spawn((
        Mesh3d(mesh.clone()),
        Cloth {
            particle_mass: 0.00007,
            stretch_compliance: 0.001,
            bend_compliance,
            attachments,
            collision_margin: margin_mm / 1000.0,
            double_sided: false,
        },
        solver,
        ClothStepSettings {
            gravity: if motion == "zero" {
                Vec3::ZERO
            } else {
                Vec3::NEG_Y * 9.81
            },
            substeps: substeps / updates,
            iterations,
        },
    ));
    if tail64 {
        cloth.insert(bevy_cloth::ClothGsTail64);
    }
    if direct {
        cloth.insert(bevy_cloth::ClothRigidDirectBvh);
    }
    if moving {
        cloth.insert(ClothDynamicAttachments(pins));
    }
    if batched {
        cloth.insert(bevy_cloth::ClothRigidBatch {
            sequence: 0,
            poses: vec![Isometry3d::IDENTITY; rate as usize],
        });
    }
    if drag > 0.0 {
        cloth.insert(bevy_cloth::ClothAirDrag { rate: drag });
    }
    println!("drag={drag} warmup={warmup}");
    let entity = cloth.id();
    world
        .resource_mut::<ClothGpuTimings>()
        .set_target(Some(entity));
    // Synchronous pipeline setup with the fixed clock paused. No hidden settling.
    for _ in 0..4 {
        app.update();
    }
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    let start = Instant::now();
    for tick in 0..=(ticks + warmup) * rate {
        if tick != 0 {
            if moving {
                let elapsed = tick.saturating_sub(warmup * rate);
                let sample = if hold {
                    elapsed.div_ceil(rate) * rate
                } else {
                    elapsed
                };
                let span = 30 * rate;
                let phase = sample.saturating_sub(span).min(span) as f32 / span as f32;
                let fraction = if smooth {
                    phase * phase * (3.0 - 2.0 * phase)
                } else {
                    phase
                };
                let yaw = fraction * std::f32::consts::FRAC_PI_3;
                if batched {
                    let mut batch = app.world_mut().get_mut::<bevy_cloth::ClothRigidBatch>(entity).unwrap();
                    batch.poses[((tick - 1) % rate) as usize] = Isometry3d::from(Quat::from_rotation_y(yaw));
                    if tick % rate != 0 {
                        continue;
                    }
                    batch.sequence += 1;
                } else {
                    app.world_mut()
                        .get_mut::<Transform>(joint)
                        .expect("waist")
                        .rotation = Quat::from_rotation_y(yaw);
                }
            }
            app.update();
        }
        let clock = app.world().resource::<Time<Fixed>>();
        let completed = if batched { tick / rate } else { tick };
        assert_eq!(clock.elapsed(), clock.timestep() * completed);
        if tick % rate != 0 {
            continue;
        }
        let points = runner::positions(&app, &mesh, N).ok_or("missing GPU mesh")?;
        for p in points {
            for x in p.to_array() {
                out.write_all(&x.to_le_bytes())?;
            }
        }
    }
    out.flush()?;
    println!(
        "ticks={ticks} readback_wall_s={}",
        start.elapsed().as_secs_f64()
    );
    // Count actual GPU samples, not just FixedUpdate requests, when supported.
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    let deadline = Instant::now() + runner::TIMEOUT;
    loop {
        let stats = app.world().resource::<ClothGpuTimings>().snapshot();
        if matches!(
            stats.status,
            TimingStatus::Unsupported | TimingStatus::OutputOnly
        ) {
            println!("timing={:?}", stats.status);
            break;
        }
        assert_eq!(stats.skipped, 0, "lost GPU tick sample");
        if stats.samples == u64::from((ticks + warmup) * updates) {
            println!(
                "samples={} mean_tick_ms={} peak={:?}",
                stats.samples,
                stats.mean_tick_ms.ok_or("missing tick time")?,
                stats.peak
            );
            break;
        }
        assert!(Instant::now() < deadline, "incomplete GPU ticks: {stats:?}");
        app.update();
    }
    Ok(())
}
