//! Exercise the production render schedule and read the actual Mesh allocation.

use bevy::prelude::*;
use bevy_cloth::{Cloth, ClothRigidBatch, ClothRigidSync, ClothStepSettings, MeshCollider};

#[path = "support/headless.rs"]
mod runner;

#[test]
#[ignore = "requires a compute-capable GPU adapter"]
fn delayed_collider_and_delayed_publication() {
    let mut app = runner::app(1.0 / 60.0);
    let rest = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mesh = runner::add_mesh(app.world_mut(), &rest, &[[0, 1, 2]]);
    let id = app
        .world_mut()
        .spawn((
            Mesh3d(mesh.clone()),
            Cloth {
                particle_mass: 1.,
                stretch_compliance: 0.,
                bend_compliance: 0.,
                attachments: vec![],
                collision_margin: 0.001,
                double_sided: false,
            },
            ClothStepSettings {
                gravity: Vec3::NEG_Y * 9.,
                substeps: 1,
                iterations: 1,
            },
            ClothRigidBatch {
                sequence: 1,
                poses: vec![Isometry3d::IDENTITY],
            },
            ClothRigidSync::default(),
        ))
        .id();
    let receipt = |app: &App| app.world().get::<ClothRigidSync>(id).unwrap().recorded();
    for _ in 0..6 {
        app.update();
        assert_eq!(receipt(&app), 0);
    }
    let collider = runner::add_mesh(app.world_mut(), &rest, &[[0, 1, 2]]);
    app.world_mut().spawn((
        Mesh3d(collider),
        Transform::from_xyz(0., 0., -10.),
        MeshCollider,
    ));
    for _ in 0..6 {
        app.update();
    }
    assert_eq!(receipt(&app), 1);
    assert_eq!(runner::positions(&app, &mesh, 3).unwrap(), rest);
    let publish = |app: &mut App, n| {
        assert!(
            app.world_mut()
                .get_mut::<ClothRigidSync>(id)
                .unwrap()
                .present(n)
        );
    };
    publish(&mut app, 1);
    let submit = |app: &mut App, n| {
        app.world_mut()
            .get_mut::<ClothRigidBatch>(id)
            .unwrap()
            .sequence = n;
        app.update();
    };
    submit(&mut app, 3); // A gap must not move the solver or its receipt.
    assert_eq!(receipt(&app), 1);
    submit(&mut app, 2);
    assert_eq!(receipt(&app), 2);
    let check = |app: &App, fall: f32| {
        let points = runner::positions(app, &mesh, 3).unwrap();
        for (p, initial) in points.iter().zip(rest) {
            assert!(p.distance(initial - Vec3::Y * fall) < 1e-5, "{points:?}");
        }
    };
    check(&app, 0.0025); // semi-implicit gravity: 9 / 60²
    publish(&mut app, 2);
    for _ in 0..3 {
        app.update();
        check(&app, 0.0075);
    }
}
