//! Headless validation of the production tinyNeDO v3 solver, without contacts.
//! Run: `cargo run -j 2 -p bevy_cloth --example tinynedo_verify`

mod headless;
#[path = "../../tests/support/tinynedo_potential.rs"]
mod potential;

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    time::TimeUpdateStrategy,
};
use bevy_cloth::{
    Cloth, ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdMaterial, FixedAttachment,
};
use std::{
    thread,
    time::{Duration, Instant},
};

use potential::{AREA, BEND, DT, MASS, REST, SHEAR, TRIANGLES};

const GRAVITY: Vec3 = Vec3::new(0.0, -9.8125, 0.0);
const PIN_OFFSET: Vec3 = Vec3::new(0.004, 0.0, 0.008);

struct Case {
    mesh: Handle<Mesh>,
    pin: Vec3,
}

impl Case {
    fn spawn(world: &mut World, gravity: Vec3, pin_offset: Vec3, iterations: u32) -> Self {
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            REST.map(|p| p.to_array()).to_vec(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4])
        .with_inserted_indices(Indices::U32(TRIANGLES.into_iter().flatten().collect()));
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let pin = REST[0] + pin_offset;
        world.spawn((
            Mesh3d(mesh.clone()),
            Cloth {
                particle_mass: MASS,
                stretch_compliance: 0.0,
                bend_compliance: 0.0,
                attachments: vec![
                    FixedAttachment {
                        particle: 0,
                        position: pin,
                    },
                    FixedAttachment {
                        particle: 1,
                        position: REST[1],
                    },
                ],
                collision_margin: 0.0,
                double_sided: false,
            },
            ClothUniformMass,
            ClothSolver::TinyNedoV3,
            ClothVbdMaterial {
                shear: SHEAR,
                area: AREA,
                bend: BEND,
                ..default()
            },
            ClothStepSettings {
                gravity,
                substeps: 1,
                iterations,
            },
        ));
        Self { mesh, pin }
    }

    fn sample(&self, app: &App) -> [Vec3; 4] {
        let x = headless::positions(app, &self.mesh).expect("uploaded output mesh");
        assert_eq!(x[..2], [self.pin, REST[1]], "hard pin moved");
        assert!(x.iter().all(|p| p.is_finite()), "nonfinite output: {x:?}");
        x
    }
}

fn mean_sag(x: [Vec3; 4]) -> f32 {
    ((REST[2].y - x[2].y) + (REST[3].y - x[3].y)) * 0.5
}

fn main() {
    let mut app = headless::app(Duration::from_secs_f64(DT));
    let world = app.world_mut();
    let rest = Case::spawn(world, Vec3::ZERO, Vec3::ZERO, 10);
    let one = Case::spawn(world, Vec3::ZERO, PIN_OFFSET, 1);
    let ten = Case::spawn(world, Vec3::ZERO, PIN_OFFSET, 10);
    let hang = Case::spawn(world, GRAVITY, Vec3::ZERO, 10);

    // A displaced pin cannot come from the original uploaded mesh. Wait with time
    // frozen so different solver budgets start at exactly the same physical state.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        app.update();
        if headless::positions(&app, &one.mesh).is_some_and(|x| x[0] == one.pin)
            && headless::positions(&app, &ten.mesh).is_some_and(|x| x[0] == ten.pin)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "no tinyNeDO pin writeback; check device limits, shader logs and cloth preparation"
        );
        thread::sleep(Duration::from_millis(1));
    }
    let initial = one.sample(&app);
    assert_eq!(initial, ten.sample(&app));
    assert_eq!(initial[2..], REST[2..]);
    assert_eq!(hang.sample(&app), REST);

    // At the undeformed start, internal forces vanish. This verifies the gravity
    // sign, inertia target and units of the independent finite difference.
    for g in potential::gradient(REST, GRAVITY) {
        assert!((g + f64::from(MASS) * GRAVITY.as_dvec3()).length() < 1e-8);
    }
    let initial_residual = potential::residual(initial, Vec3::ZERO);
    assert!(
        initial_residual > 1e-2,
        "pin perturbation did not load the free vertices"
    );
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.update();
    let short = one.sample(&app);
    let long = ten.sample(&app);
    let short_residual = potential::residual(short, Vec3::ZERO);
    let long_residual = potential::residual(long, Vec3::ZERO);
    println!(
        "Displaced fixed pin, same substep: RMS |dE/dx| [N] initial={initial_residual:.6e} one={short_residual:.6e} ten={long_residual:.6e}"
    );
    assert!(
        short_residual.is_finite()
            && long_residual < 0.85 * initial_residual
            && long_residual < 0.90 * short_residual,
        "10 iterations should reduce the nonzero initial residual and improve on one iteration"
    );
    let first_move = (2..4)
        .map(|i| short[i].distance(initial[i]))
        .fold(0.0, f32::max);
    assert!(
        first_move > 1e-7,
        "one iteration did not move the free vertices"
    );

    let first_sag = mean_sag(hang.sample(&app));
    let mut peak_drift = 0.0_f32;
    let mut sag = first_sag;
    for tick in 1..=6 {
        if tick > 1 {
            app.update();
            sag = mean_sag(hang.sample(&app));
            ten.sample(&app); // Same off-rest pin stays exact as motion evolves.
        }
        for (x, r) in rest.sample(&app).into_iter().zip(REST) {
            peak_drift = peak_drift.max(x.distance(r));
        }
    }
    println!(
        "Zero-gravity peak drift={peak_drift:.6e} m; gravity mean sag tick 1={first_sag:.6e}, tick 6={sag:.6e} m"
    );
    assert!(peak_drift < 1e-6, "unloaded rest drifted");
    assert!(
        first_sag > 1e-5 && sag > first_sag + 1e-4 && sag < potential::SIDE,
        "expected a bounded downward response over six ticks"
    );
    println!("tinyNeDO v3 headless hang passed");
}
