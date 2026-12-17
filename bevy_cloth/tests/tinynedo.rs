//! End-to-end tinyNeDO checks using the production solver and GPU mesh output.

#[path = "support/headless.rs"]
mod headless;
#[path = "support/tinynedo_potential.rs"]
mod potential;

use bevy::{prelude::*, time::TimeUpdateStrategy};
use bevy_cloth::{
    Cloth, ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdMaterial, FixedAttachment,
};

use std::{
    thread,
    time::{Duration, Instant},
};

use potential::{AREA, BEND, DT, MASS, REST, SHEAR, SIDE, TRIANGLES};

struct Patch {
    entity: Entity,
    mesh: Handle<Mesh>,
    pin: Vec3,
}

impl Patch {
    fn spawn(world: &mut World, gravity: Vec3, pin: Vec3) -> Self {
        let mesh = headless::add_mesh(world, &REST, &TRIANGLES);
        let entity = world
            .spawn((
                Mesh3d(mesh.clone()),
                Cloth {
                    particle_mass: MASS,
                    stretch_compliance: 0.0,
                    bend_compliance: 0.0,
                    attachments: [pin, REST[1]]
                        .into_iter()
                        .enumerate()
                        .map(|(i, position)| FixedAttachment {
                            particle: i as u32,
                            position,
                        })
                        .collect(),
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
                    iterations: 10,
                },
            ))
            .id();
        Self { entity, mesh, pin }
    }

    fn wait_for_displaced_pin(&self, app: &mut App) {
        // A displaced pin distinguishes solver output from the uploaded rest mesh.
        assert_ne!(self.pin, REST[0]);
        let deadline = Instant::now() + headless::TIMEOUT;
        loop {
            app.update();
            if headless::positions(app, &self.mesh, REST.len()).is_some_and(|x| x[0] == self.pin) {
                return;
            }
            assert!(Instant::now() < deadline, "no displaced pin writeback");
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn sample(&self, app: &App) -> [Vec3; 4] {
        let points = headless::positions(app, &self.mesh, REST.len()).expect("uploaded mesh");
        assert_eq!(points[..2], [self.pin, REST[1]], "hard pin moved");
        assert!(
            points.iter().all(|p| p.is_finite()),
            "nonfinite: {points:?}"
        );
        points.try_into().expect("four vertices")
    }
}

#[test]
#[ignore = "requires a compute adapter"]
fn falling_patch_contacts_static_plane() {
    let mut app = headless::app(DT);
    let world = app.world_mut();
    let floor = headless::add_mesh(
        world,
        &[
            Vec3::new(-1.0, -1.0, -0.006),
            Vec3::new(1.0, -1.0, -0.006),
            Vec3::new(0.0, 1.0, -0.006),
        ],
        &[[0, 1, 2]],
    );
    let collider = world.spawn((Mesh3d(floor), bevy_cloth::VbdStaticCollider)).id();
    let patch = Patch::spawn(world, Vec3::NEG_Z * 9.8, REST[0]);
    world.get_mut::<Cloth>(patch.entity).unwrap().collision_margin = 0.002;
    for _ in 0..10 {
        app.update();
    }
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    let mut entered_margin = false;
    for _ in 0..12 {
        app.update();
        for p in &patch.sample(&app)[2..] {
            assert!(p.z >= -0.006001, "crossed surface: {p}");
            entered_margin |= p.z < -0.00401;
        }
    }
    assert!(entered_margin, "margin must not act as a hard plane");
    app.world_mut().despawn(collider);
    for _ in 0..8 {
        app.update();
    }
    assert!(patch.sample(&app)[2].z < -0.007, "stale contact after despawn");
}

fn first_step_residual(x: [Vec3; 4]) -> f64 {
    let [a, b] = potential::gradient(x, Vec3::ZERO);
    (0.5 * (a.length_squared() + b.length_squared())).sqrt()
}

#[test]
#[ignore = "requires a compute adapter"]
fn tiny_nedo_mesh_writeback_and_rebuild() {
    let mut app = headless::app(DT);
    let rest = Patch::spawn(app.world_mut(), Vec3::ZERO, REST[0]);
    let hang = Patch::spawn(app.world_mut(), Vec3::NEG_Y * 9.8125, REST[0]);
    let pin = REST[0] + Vec3::new(0.004, 0.0, 0.008);
    let loaded = Patch::spawn(app.world_mut(), Vec3::ZERO, pin);
    loaded.wait_for_displaced_pin(&mut app);
    assert_eq!(hang.sample(&app), REST);
    let initial = loaded.sample(&app);
    assert_eq!(initial[2..], REST[2..]);

    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    let mut sag = [0.0; 6];
    let mut original = Vec::new();
    for value in &mut sag {
        app.update();
        original.push(loaded.sample(&app));
        for (x, r) in rest.sample(&app).into_iter().zip(REST) {
            assert!(x.distance(r) < 1e-6, "unloaded rest drifted: {x} vs {r}");
        }
        let x = hang.sample(&app);
        *value = ((REST[2].y - x[2].y) + (REST[3].y - x[3].y)) * 0.5;
    }
    assert!(
        sag[0] > 1e-5 && sag[5] > sag[0] + 1e-4 && sag[5] < SIDE,
        "expected bounded downward motion: {sag:?}"
    );
    let before = first_step_residual(initial);
    let after = first_step_residual(original[0]);
    assert!(
        before > 1e-2 && after < 0.85 * before,
        "loaded patch did not relax: {before} -> {after} N"
    );
    assert_ne!(original[0], original[1], "second tick did not advance");

    // Rebuild in the same app. The previous six ticks must not seed the new cloth.
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    app.world_mut().despawn(loaded.entity);
    app.world_mut()
        .resource_mut::<Assets<Mesh>>()
        .remove(loaded.mesh.id());
    app.update();
    let rebuilt = Patch::spawn(app.world_mut(), Vec3::ZERO, pin);
    rebuilt.wait_for_displaced_pin(&mut app);
    assert_eq!(rebuilt.sample(&app), initial);
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    for expected in &original[..2] {
        app.update();
        for (x, y) in rebuilt.sample(&app).into_iter().zip(expected) {
            assert!(x.distance(*y) < 1e-6, "rebuild changed motion: {x} vs {y}");
        }
    }
}
