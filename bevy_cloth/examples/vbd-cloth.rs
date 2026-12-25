//! Headless GPU probe for VBD inertia, elasticity, contact and material damping.

use bevy::{
    app::PluginsState,
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        mesh::{
            RenderMesh,
            allocator::{MeshAllocator, MeshAllocatorSettings},
        },
        pipelined_rendering::PipelinedRenderingPlugin,
        render_asset::RenderAssets,
        render_resource::{
            BufferDescriptor, BufferUsages, CachedPipelineState, CommandEncoderDescriptor, MapMode,
            PipelineCache, PipelineDescriptor, PollType, VertexFormat,
        },
        renderer::{RenderDevice, RenderQueue},
    },
    time::TimeUpdateStrategy,
    window::{ExitCondition, WindowPlugin},
    winit::WinitPlugin,
};
use bevy_cloth::{
    Cloth, ClothDynamicAttachments, ClothExternalFriction, ClothPlugin, ClothSelfCollision,
    ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdContact, ClothVbdFibers,
    ClothVbdMaterial, ClothVbdOrthotropic, ClothVbdSprings, CollisionGroup, DynamicAttachment,
    FiberDirection, FixedAttachment, VbdFiber, VbdSpring, VbdStaticCollider,
};
use std::{
    thread,
    time::{Duration, Instant},
};

const STEP: Duration = Duration::from_micros(62_500); // h = 1/16 s, m/h² = 256
const EPSILON: f32 = 2e-5;
const POSITION_BYTES: u64 = 12;

fn main() {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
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
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(ClothPlugin)
    .insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    app.world_mut()
        .resource_mut::<Time<Fixed>>()
        .set_timestep(STEP);
    app.sub_app_mut(RenderApp)
        .world_mut()
        .resource_mut::<MeshAllocatorSettings>()
        .extra_buffer_usages |= BufferUsages::COPY_SRC;

    let deadline = Instant::now() + Duration::from_secs(10);
    while app.plugins_state() == PluginsState::Adding {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for render device"
        );
        thread::sleep(Duration::from_millis(1));
    }
    app.finish();
    app.cleanup();

    let supports_springs = app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderDevice>()
        .limits()
        .max_storage_buffers_per_shader_stage >= 8;
    let world = app.world_mut();
    let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let soft_target = world.spawn(Transform::from_translation(Vec3::X)).id();
    let (soft_entity, soft_mesh) = spawn_case(
        world, &triangle, &[0, 1, 2], &[(2, Vec3::Y)], Vec3::ZERO,
        ClothVbdMaterial::default(), 2,
    );
    world.entity_mut(soft_entity).insert(bevy_cloth::ClothSoftAttachments(vec![
        bevy_cloth::SoftAttachment {
            particle: 1, target: None, position: Vec3::X * 3.0, stiffness: 256.0,
        },
        bevy_cloth::SoftAttachment {
            particle: 0, target: Some(soft_target), position: Vec3::X, stiffness: 256.0,
        },
    ]));
    let (_, inertia) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(0, -Vec3::X)],
        Vec3::X * 64.0,
        ClothVbdMaterial::default(),
        2,
    );
    let (_, membrane) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        Vec3::X * 64.0,
        ClothVbdMaterial {
            shear: 128.0,
            area: 128.0,
            ..default()
        },
        2,
    );
    let orthotropic_cases = spawn_orthotropic_cases(world, supports_springs);
    let fiber_cases = spawn_fiber_cases(world, supports_springs);
    // Two triangles of one square. Only the upper horizontal edge is reinforced.
    let (patch, fiber_patch) = spawn_case(
        world,
        &[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y],
        &[0, 1, 2, 2, 1, 3],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        64.0 * Vec3::X,
        default(),
        1,
    );
    world.entity_mut(patch).insert(ClothVbdFibers(vec![VbdFiber {
        direction: FiberDirection::PerTriangle(vec![Vec3::Y, Vec3::X]),
        stiffness: 512.0,
    }]));
    let spring_cases = if supports_springs {
        spawn_spring_cases(world)
    } else {
        eprintln!("Skipping spring probes: need eight compute storage bindings");
        Vec::new()
    };
    // The second triangle supplies a fixed contact vertex without changing
    // the first triangle's membrane block.
    let (self_contact_entity, self_contact) = spawn_case(
        world,
        &[
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            -Vec3::X,
            -Vec3::X + 2.0 * Vec3::Y,
            -Vec3::X + 2.0 * Vec3::Z,
        ],
        &[0, 1, 2, 3, 4, 5],
        &[
            (0, Vec3::ZERO),
            (2, Vec3::Y),
            (3, 0.75 * Vec3::X),
            (4, -Vec3::X + 2.0 * Vec3::Y),
            (5, -Vec3::X + 2.0 * Vec3::Z),
        ],
        Vec3::X * 64.0,
        ClothVbdMaterial {
            shear: 128.0,
            area: 128.0,
            ..default()
        },
        2,
    );
    world
        .entity_mut(self_contact_entity)
        .insert(ClothSelfCollision {
            diameter: 0.4375,
            friction: 0.0,
            neighbor_capacity: 8,
        });
    // A complete slack row has no active contact on tick 1. On tick 2 the
    // free vertex enters the diameter without crossing the cache's drift limit.
    let slack_pin = Vec3::X * (63.0 / 128.0);
    let (slack_entity, slack) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(0, slack_pin), (2, Vec3::Y)],
        -Vec3::X,
        ClothVbdMaterial::default(),
        1,
    );
    world.entity_mut(slack_entity).insert(ClothSelfCollision {
        diameter: 0.5, friction: 0.0, neighbor_capacity: 2,
    });
    let (_, hinge) = spawn_case(
        world,
        &[Vec3::ZERO, Vec3::X, Vec3::Y, -Vec3::Y],
        &[2, 0, 1, 3, 1, 0],
        &[(0, Vec3::ZERO), (1, Vec3::X)],
        -Vec3::Z * 64.0,
        ClothVbdMaterial {
            bend: 256.0,
            ..default()
        },
        1,
    );

    // A single triangle spanning both test vertices, with outward normal -X.
    let plane = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0.875, -2.0, -2.0], [0.875, -2.0, 3.0], [0.875, 3.0, -2.0]],
    );
    let plane = world.resource_mut::<Assets<Mesh>>().add(plane);
    world.spawn((Mesh3d(plane), VbdStaticCollider));

    // Same collider, two facing triangles. Tick 1 starts near x=0 and ends
    // near x=1. The cached x=0 triangle must not win the second query.
    let walls = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![
            [0.0, -2.0, -2.0], [0.0, 3.0, -2.0], [0.0, -2.0, 3.0],
            [1.0, -2.0, -2.0], [1.0, -2.0, 3.0], [1.0, 3.0, -2.0],
        ]);
    let walls = world.resource_mut::<Assets<Mesh>>().add(walls);
    world.spawn((Mesh3d(walls), VbdStaticCollider, CollisionGroup(1)));
    let (moving_entity, moving_vertex) = spawn_case(
        world, &[Vec3::ZERO, 0.25 * Vec3::X, Vec3::Y], &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)], 128.0 * Vec3::X, ClothVbdMaterial::default(), 1,
    );
    world.entity_mut(moving_entity).insert((CollisionGroup(1), ClothVbdContact { stiffness: 256.0 }));

    let (contact_entity, contact) = spawn_case(
        world,
        &[Vec3::ZERO, 0.75 * Vec3::X, Vec3::Y],
        &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        64.0 * Vec3::X,
        ClothVbdMaterial::default(),
        2,
    );
    // Prediction crosses the two-sided plane. Both sweeps must keep the side
    // selected at substep entry, even though the first correction ends past it.
    let (crossing_entity, crossing) = spawn_case(
        world,
        &[Vec3::ZERO, 0.75 * Vec3::X, Vec3::Y],
        &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        64.0 * Vec3::X,
        ClothVbdMaterial::default(),
        2,
    );
    world
        .get_mut::<Cloth>(crossing_entity)
        .unwrap()
        .double_sided = true;
    let (coupled_entity, coupled) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        -64.0 * Vec3::X,
        ClothVbdMaterial {
            shear: 128.0,
            area: 128.0,
            ..default()
        },
        2,
    );
    for entity in [contact_entity, crossing_entity, coupled_entity] {
        let mut entity = world.entity_mut(entity);
        entity.get_mut::<Cloth>().unwrap().collision_margin = 0.0625;
        entity.insert(ClothVbdContact { stiffness: 256.0 });
    }

    let slide = |world: &mut World, x, coefficient| {
        let (entity, mesh) = spawn_case(
            world,
            &[Vec3::ZERO, x * Vec3::X, Vec3::Y],
            &[0, 1, 2],
            &[(0, Vec3::ZERO), (2, Vec3::Y)],
            64.0 * (Vec3::X + Vec3::Y),
            ClothVbdMaterial::default(),
            1,
        );
        let mut entity = world.entity_mut(entity);
        entity.get_mut::<Cloth>().unwrap().collision_margin = 0.0625;
        entity.insert((
            ClothVbdContact { stiffness: 256.0 },
            ClothExternalFriction { coefficient },
        ));
        mesh
    };
    let frictionless_slide = slide(world, 0.75, 0.0);
    let frictional_slide = slide(world, 0.75, 0.5);
    let friction_without_contact = slide(world, 0.5, 0.5);

    // Pure damping must not resist a rigid translation or a finite rotation.
    let shell = [Vec3::ZERO, Vec3::X, Vec3::Y, -Vec3::Y];
    let shell_indices = [2, 0, 1, 3, 1, 0];
    let damping = ClothVbdMaterial {
        membrane_damping: 4.0,
        bend_damping: 16.0,
        ..default()
    };
    let (_, translation) = spawn_case(
        world,
        &shell,
        &shell_indices,
        &[],
        64.0 * Vec3::Z,
        damping,
        2,
    );
    let (rotation_entity, rotation) = spawn_case(
        world,
        &shell,
        &shell_indices,
        &[],
        256.0 * (Vec3::Z - Vec3::Y),
        damping,
        2,
    );
    let mut targets = Vec::new();
    for particle in [0, 1, 3] {
        let target = world
            .spawn(Transform::from_translation(shell[particle]))
            .id();
        targets.push((particle, target));
    }
    world
        .entity_mut(rotation_entity)
        .insert(ClothDynamicAttachments(
            targets
                .iter()
                .map(|&(particle, target)| DynamicAttachment {
                    particle: particle as u32,
                    target,
                    local_offset: Vec3::ZERO,
                })
                .collect(),
        ));

    let (_, bending_rate) = spawn_case(
        world,
        &shell,
        &shell_indices,
        &[(0, Vec3::ZERO), (1, Vec3::X), (3, -Vec3::Y)],
        -64.0 * Vec3::Z,
        ClothVbdMaterial {
            bend_damping: 16.0,
            ..default()
        },
        1,
    );

    // Both pins shift to x = 1/8, so equilibrium is at x = 9/8. The free
    // vertex starts compressed at x = 1, with zero velocity and no external load.
    let release = |world: &mut World, membrane_damping| {
        spawn_case(
            world,
            &triangle,
            &[0, 1, 2],
            &[(0, 0.125 * Vec3::X), (2, Vec3::new(0.125, 1.0, 0.0))],
            Vec3::ZERO,
            ClothVbdMaterial {
                shear: 128.0,
                area: 128.0,
                membrane_damping,
                ..default()
            },
            6,
        )
        .1
    };
    let undamped = release(world, 0.0);
    let damped = release(world, 4.0);

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        app.update();
        // Use the moved hard pin to distinguish actual Mesh writeback from upload.
        if pipelines_ready(&app)
            && read_positions(&app, &inertia, 3).is_some_and(|p| p[0] == -Vec3::X)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for VBD pipelines and Mesh output"
        );
        thread::sleep(Duration::from_millis(1));
    }

    let rotate = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    for (particle, target) in targets {
        app.world_mut()
            .get_mut::<Transform>(target)
            .unwrap()
            .translation = rotate * shell[particle];
    }
    // Move the target after upload: world point becomes 4, not the initial 2.
    app.world_mut().get_mut::<Transform>(soft_target).unwrap().translation = 3.0 * Vec3::X;
    // The pin samples are taken in PostUpdate. Submit them before the first tick.
    app.update();
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.update();
    check(
        &app,
        "inertia, tick 1",
        &inertia,
        &[-Vec3::X, 1.25 * Vec3::X, Vec3::Y + 0.25 * Vec3::X],
    );
    check(&app, "wide but inactive", &slack, &[slack_pin, Vec3::X * (255.0 / 256.0), Vec3::Y]);
    // At the predictor x = 1.25 the force is -48 and Hxx = 256 + 192.
    // The second sweep stays at the minimizer only if y stays at 1.25.
    check(
        &app,
        "membrane",
        &membrane,
        &[Vec3::ZERO, (8.0 / 7.0) * Vec3::X, Vec3::Y],
    );
    // k = m/h²: each free point moves halfway from its predictor to the target.
    check(&app, "soft targets", &soft_mesh, &[2.0 * Vec3::X, 2.0 * Vec3::X, Vec3::Y]);
    check(
        &app,
        "per-triangle fibers",
        &fiber_patch,
        &[Vec3::ZERO, 1.25 * Vec3::X, Vec3::Y, 1.125 * Vec3::X + Vec3::Y],
    );
    for (label, mesh, expected) in orthotropic_cases
        .iter()
        .chain(&fiber_cases)
        .chain(&spring_cases)
    {
        check(&app, label, mesh, expected);
    }
    // The predictor at x=1.25 is outside the 7/16 clearance of the pin at x=3/4.
    // The membrane brings it to 8/7, then self-contact pushes it to x=19/16.
    check(
        &app,
        "self-contact after VBD sweeps",
        &self_contact,
        &[
            Vec3::ZERO,
            1.1875 * Vec3::X,
            Vec3::Y,
            0.75 * Vec3::X,
            -Vec3::X + 2.0 * Vec3::Y,
            -Vec3::X + 2.0 * Vec3::Z,
        ],
    );
    // Both free corners predict z = -0.25. The second corner's block uses
    // the angle after the first corner moved, not the original 2*atan(0.25).
    check(
        &app,
        "hinge",
        &hinge,
        &[
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 1.0593888, -0.0124449),
            Vec3::new(0.0, -1.0311182, -0.1255271),
        ],
    );

    // h = 1/16, m/h² = k = 256. The target center is x = 0.875 - 0.0625.
    // Starting at predicted x = 1, half the compression remains after solving.
    check(
        &app,
        "contact",
        &contact,
        &[Vec3::ZERO, 0.90625 * Vec3::X, Vec3::Y],
    );
    check(
        &app,
        "two-sided contact keeps the substep input side across sweeps",
        &crossing,
        &[Vec3::ZERO, 0.90625 * Vec3::X, Vec3::Y],
    );
    // Predicted x = 0.75 is outside the thickness. The first membrane block
    // moves to x = 6/7, then the next sweep adds contact to the 448 N/m block.
    check(
        &app,
        "contact and membrane",
        &coupled,
        &[Vec3::ZERO, (37.0 / 44.0) * Vec3::X, Vec3::Y],
    );

    check(
        &app,
        "contact with zero friction",
        &frictionless_slide,
        &[Vec3::ZERO, Vec3::new(0.90625, 0.25, 0.0), Vec3::Y],
    );
    // First sweep: normal load is 256 * 0.1875 = 48 N. The force cap is
    // 24 N and 0.25 m of predicted slip gives 96 N/m of tangent curvature.
    check(
        &app,
        "static contact friction",
        &frictional_slide,
        &[Vec3::ZERO, Vec3::new(0.90625, 2.0 / 11.0, 0.0), Vec3::Y],
    );
    check(
        &app,
        "friction without active contact",
        &friction_without_contact,
        &[Vec3::ZERO, Vec3::new(0.75, 0.25, 0.0), Vec3::Y],
    );

    check(
        &app,
        "rigid translation",
        &translation,
        &shell.map(|x| x + 0.25 * Vec3::Z),
    );
    check(
        &app,
        "rigid rotation",
        &rotation,
        &shell.map(|x| rotate * x),
    );
    // With only hinge damping, c/h = 256. One Gauss–Newton block at
    // (0, 1, -1/4) corrects along the current dihedral gradient.
    check(
        &app,
        "dihedral rate",
        &bending_rate,
        &[
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 1.0296944, -0.1312225),
            -Vec3::Y,
        ],
    );

    app.update();
    check(
        &app,
        "inertia, tick 2",
        &inertia,
        &[-Vec3::X, 1.75 * Vec3::X, Vec3::Y + 0.75 * Vec3::X],
    );
    check(&app, "cached slack pair now active", &slack, &[slack_pin, slack_pin + 0.5 * Vec3::X, Vec3::Y]);
    // Predictor x=1.75. The x=1 wall contributes k=m/h², leaving x=1.375;
    // using the obsolete x=0 plane as the final answer would give x=1.75.
    check(&app, "nearer face replaces the BVH hint", &moving_vertex,
          &[Vec3::ZERO, 1.375 * Vec3::X, Vec3::Y]);
    for _ in 0..3 {
        app.update();
    }
    let undamped_fifth = free_x(&app, &undamped);
    let damped_fifth = free_x(&app, &damped);
    app.update();
    let undamped_energy = oscillation_energy(undamped_fifth, free_x(&app, &undamped));
    let damped_energy = oscillation_energy(damped_fifth, free_x(&app, &damped));
    assert!(
        (0.05..0.055).contains(&undamped_energy) && damped_energy < 0.5 * undamped_energy,
        "expected faster decay with damping, energies: {undamped_energy} and {damped_energy}"
    );
    println!("VBD cloth GPU probe passed");
}

// One sweep at the predictor: area = 1/2, inertia = 256, only one corner free.
fn spawn_orthotropic_cases(
    world: &mut World,
    supports_springs: bool,
) -> Vec<(&'static str, Handle<Mesh>, [Vec3; 3])> {
    let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let model = ClothVbdOrthotropic {
        direction: FiberDirection::Uniform(Vec3::X),
        warp: 256.0,
        weft: 128.0,
        shear: 64.0,
        coupling: 64.0,
    };
    let mut cases = Vec::new();
    let mut stretch = |label, axis, damping, expected: f32| {
        let (entity, mesh) = spawn_case(
            world,
            &triangle,
            &[0, 1, 2],
            &[(0, Vec3::ZERO), (2, Vec3::Y)],
            64.0 * Vec3::X,
            ClothVbdMaterial {
                membrane_damping: damping,
                ..default()
            },
            1,
        );
        world.entity_mut(entity).insert(ClothVbdOrthotropic {
            direction: FiberDirection::Uniform(axis),
            ..model.clone()
        });
        cases.push((label, mesh, [Vec3::ZERO, expected * Vec3::X, Vec3::Y]));
        entity
    };
    // At stretch 5/4 the Green strain is 9/32. Warp force = -45, Hxx = 256+236.
    stretch("warp", Vec3::X, 0.0, 1.25 - 45.0 / 492.0);
    stretch("weft", Vec3::Y, 0.0, 1.25 - 22.5 / 374.0);
    stretch("warp damping", Vec3::X, 1.0, 1.25 - 56.25 / 542.0);
    let reinforced = stretch("warp + fiber", Vec3::X, 0.0, 1.25 - 61.0 / 556.0);
    let combined = supports_springs
        .then(|| stretch("warp + spring + fiber", Vec3::X, 0.0, 1.25 - 77.0 / 620.0));
    for entity in [Some(reinforced), combined].into_iter().flatten() {
        world
            .entity_mut(entity)
            .insert(ClothVbdFibers(vec![VbdFiber {
                direction: FiberDirection::Uniform(Vec3::X),
                stiffness: 128.0,
            }]));
    }
    if let Some(entity) = combined {
        world.entity_mut(entity).insert(ClothVbdSprings {
            extra: vec![VbdSpring {
                particles: [0, 1],
                stiffness: 64.0,
                rest_length: None,
            }],
            ..default()
        });
    }

    // Unit edges with dot product 0.6: no normal strains, only shear stress.
    let predictor = Vec3::new(0.8, 0.6, 0.0);
    let (entity, mesh) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        256.0 * (predictor - Vec3::X),
        default(),
        1,
    );
    world.entity_mut(entity).insert(model.clone());
    // [[337.92,61.44],[61.44,334.08]] dx = [0,-19.2].
    let dx = Vec3::new(61.44, -337.92, 0.0) * (19.2 / 109117.44);
    cases.push(("shear", mesh, [Vec3::ZERO, predictor + dx, Vec3::Y]));

    // Free origin: grad(gamma) = (-1.25,-1,0), so [[551,80],[80,397]] dx = [45,9].
    let (entity, mesh) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(1, 1.25 * Vec3::X), (2, Vec3::Y)],
        Vec3::ZERO,
        default(),
        1,
    );
    world.entity_mut(entity).insert(model);
    let dx = Vec3::new(17145.0, 1359.0, 0.0) / 212347.0;
    cases.push(("warp-weft coupling", mesh, [dx, 1.25 * Vec3::X, Vec3::Y]));
    cases
}

// One sweep tests the local blocks at the prediction, not final equilibrium.
fn spawn_fiber_cases(
    world: &mut World,
    supports_springs: bool,
) -> Vec<(&'static str, Handle<Mesh>, [Vec3; 3])> {
    let mut cases = Vec::new();
    let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let along = |direction, stiffness| VbdFiber {
        direction: FiberDirection::Uniform(direction),
        stiffness,
    };
    // Along X the membrane contributes 192. The active fiber adds A0*k = 64.
    for (label, direction, gravity, expected) in [
        ("fiber tension", Vec3::X, 64.0, 1.125),
        ("fiber compression", Vec3::X, -64.0, 6.0 / 7.0),
        ("fiber perpendicular", Vec3::Y, 64.0, 8.0 / 7.0),
    ] {
        let (entity, mesh) = spawn_case(
            world,
            &triangle,
            &[0, 1, 2],
            &[(0, Vec3::ZERO), (2, Vec3::Y)],
            Vec3::X * gravity,
            ClothVbdMaterial {
                shear: 128.0,
                area: 128.0,
                ..default()
            },
            1,
        );
        world
            .entity_mut(entity)
            .insert(ClothVbdFibers(vec![along(direction, 128.0)]));
        cases.push((label, mesh, [Vec3::ZERO, expected * Vec3::X, Vec3::Y]));
    }

    // Move both pins after measuring rest. Both stretches are 2, so each
    // transverse stiffness is half its axial value. F=(256,128), Hxy=0,
    // Hxx=256+256+64, Hyy=256+128+128. Check one Newton update, not equilibrium.
    let (entity, mesh) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(1, 2.0 * Vec3::X), (2, 2.0 * Vec3::Y)],
        Vec3::ZERO,
        default(),
        1,
    );
    world.entity_mut(entity).insert(ClothVbdFibers(vec![
        along(Vec3::X, 512.0),
        VbdFiber {
            direction: FiberDirection::PerTriangle(vec![-Vec3::Y]),
            stiffness: 256.0,
        },
    ]));
    let expected = [
        Vec3::new(4.0 / 9.0, 0.25, 0.0),
        2.0 * Vec3::X,
        2.0 * Vec3::Y,
    ];
    cases.push(("crossed fibers", mesh, expected));

    if supports_springs {
        let (entity, mesh) = spawn_case(
            world,
            &triangle,
            &[0, 1, 2],
            &[(0, Vec3::ZERO), (2, Vec3::Y)],
            64.0 * Vec3::X,
            default(),
            1,
        );
        world.entity_mut(entity).insert((
            ClothVbdFibers(vec![along(Vec3::X, 256.0)]),
            ClothVbdSprings {
                extra: vec![VbdSpring {
                    particles: [0, 1],
                    stiffness: 128.0,
                    rest_length: None,
                }],
                ..default()
            },
        ));
        let expected = [Vec3::ZERO, 1.125 * Vec3::X, Vec3::Y];
        cases.push(("spring and fiber", mesh, expected));
    }
    cases
}

fn spawn_spring_cases(world: &mut World) -> Vec<(&'static str, Handle<Mesh>, [Vec3; 3])> {
    let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut cases = Vec::new();
    for pin_x in [1.25, 0.25] {
        let (entity, mesh) = spawn_case(
            world,
            &triangle,
            &[0, 1, 2],
            &[(1, pin_x * Vec3::X), (2, Vec3::Y)],
            Vec3::ZERO,
            ClothVbdMaterial::default(),
            1,
        );
        world.entity_mut(entity).insert(ClothVbdSprings {
            mesh_edge_stiffness: Some(256.0),
            ..default()
        });
        // The vertical spring is at rest. The horizontal spring and inertia
        // both have stiffness 256, so x moves halfway toward pin_x - 1.
        let expected = [0.5 * (pin_x - 1.0) * Vec3::X, pin_x * Vec3::X, Vec3::Y];
        cases.push(("mesh springs", mesh, expected));
    }

    let (entity, mesh) = spawn_case(
        world,
        &triangle,
        &[0, 1, 2],
        &[(0, Vec3::ZERO), (2, Vec3::Y)],
        Vec3::X * 64.0,
        ClothVbdMaterial {
            shear: 128.0,
            area: 128.0,
            ..default()
        },
        1,
    );
    world.entity_mut(entity).insert(ClothVbdSprings {
        extra: vec![VbdSpring {
            particles: [1, 0],
            stiffness: 64.0,
            rest_length: None,
        }],
        ..default()
    });
    // Membrane (192) + spring (64) match inertia, halving the extension.
    let expected = [Vec3::ZERO, 1.125 * Vec3::X, Vec3::Y];
    cases.push(("membrane with extra spring", mesh, expected));

    let axis = Vec3::new(0.6, 0.8, 0.0);
    for rest_length in [0.5, 0.0] {
        let (entity, mesh) = spawn_case(
            world,
            &[Vec3::ZERO, axis, Vec3::Z],
            &[0, 1, 2],
            &[],
            Vec3::ZERO,
            ClothVbdMaterial::default(),
            1,
        );
        world.entity_mut(entity).insert(ClothVbdSprings {
            extra: vec![VbdSpring {
                particles: [0, 1],
                stiffness: 256.0,
                rest_length: Some(rest_length),
            }],
            ..default()
        });
        // Vertex 0 halves the extension; vertex 1 sees that updated position.
        let extension = (1.0 - rest_length) * axis;
        let expected = [0.5 * extension, axis - 0.25 * extension, Vec3::Z];
        cases.push(("two free spring endpoints", mesh, expected));
    }
    cases
}

fn free_x(app: &App, mesh: &Handle<Mesh>) -> f32 {
    read_positions(app, mesh, 3).expect("oscillation output mesh")[1].x
}

fn oscillation_energy(previous_x: f32, x: f32) -> f32 {
    let velocity = (x - previous_x) / STEP.as_secs_f32();
    // Along this axis the membrane is a spring with stiffness 192 N/m.
    0.5 * velocity * velocity + 96.0 * (x - 1.125).powi(2)
}

fn pipelines_ready(app: &App) -> bool {
    let world = app.sub_app(RenderApp).world();
    let cache = world.resource::<PipelineCache>();
    let available = |label: &str| {
        cache.pipelines().any(|entry| {
            let PipelineDescriptor::ComputePipelineDescriptor(descriptor) = &entry.descriptor else { return false };
            descriptor.label.as_deref() == Some(label) && matches!(entry.state, CachedPipelineState::Ok(_))
        })
    };
    let supports_springs = world.resource::<RenderDevice>().limits().max_storage_buffers_per_shader_stage >= 8;
    if supports_springs
        && ![
            "solve_vbd_color_springs",
            "solve_vbd_color_springs_fibers",
            "solve_vbd_color_orthotropic_springs",
            "solve_vbd_color_orthotropic_springs_fibers",
        ]
        .into_iter()
        .all(available)
    {
        return false;
    }
    let supports_wide_cache = supports_springs
        && world.resource::<bevy::render::renderer::RenderAdapter>().get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION);
    let wide_ready = !supports_wide_cache || [
        "cloth self-contact check_wide_rows",
        "cloth self-contact set_build_dispatches",
        "cloth self-contact find_wide_rows",
        "cloth self-contact build_active_rows",
    ].into_iter().all(available);
    wide_ready && [
        "predict_vbd",
        "solve_vbd_color",
        "solve_vbd_color_fibers",
        "solve_vbd_color_orthotropic",
        "solve_vbd_color_orthotropic_fibers",
        "reset_vbd_contacts",
        "gather_vbd_contacts",
        "gather_vbd_skinned_contacts",
        "xpbd collider transform_vertices",
        "xpbd collider refit_leaves",
        "xpbd collider refit_internal",
        "xpbd update_velocity",
        "xpbd output_mesh",
        "cloth self-contact clear_hash",
        "cloth self-contact count_hash",
        "cloth self-contact scan_blocks",
        "cloth self-contact add_block_offsets",
        "cloth self-contact scatter_hash",
        "cloth self-contact find_candidates",
        "cloth self-contact gather_self_contact",
        "cloth self-contact apply_self_contact",
    ].into_iter().all(available)
}

fn spawn_case(
    world: &mut World,
    points: &[Vec3],
    indices: &[u32],
    pins: &[(u32, Vec3)],
    gravity: Vec3,
    material: ClothVbdMaterial,
    iterations: u32,
) -> (Entity, Handle<Mesh>) {
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        points.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; points.len()])
    .with_inserted_indices(Indices::U32(indices.to_vec()));
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let entity = world
        .spawn((
            Mesh3d(mesh.clone()),
            Cloth {
                particle_mass: 1.0,
                stretch_compliance: 0.0,
                bend_compliance: 0.0,
                attachments: pins
                    .iter()
                    .map(|&(particle, position)| FixedAttachment { particle, position })
                    .collect(),
                collision_margin: 0.0,
                double_sided: false,
            },
            ClothUniformMass, // The hand-calculated probes use 1 kg per free vertex.
            ClothSolver::Vbd,
            material,
            ClothStepSettings {
                gravity,
                substeps: 1,
                iterations,
            },
        ))
        .id();
    (entity, mesh)
}

fn check(app: &App, label: &str, mesh: &Handle<Mesh>, expected: &[Vec3]) {
    let actual = read_positions(app, mesh, expected.len()).expect("cloth output mesh");
    for (vertex, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.distance(expected) < EPSILON,
            "{label}, vertex {vertex}: expected {expected:?}, got {actual:?}"
        );
    }
}

fn read_positions(app: &App, mesh: &Handle<Mesh>, count: usize) -> Option<Vec<Vec3>> {
    let world = app.sub_app(RenderApp).world();
    let render_mesh = world
        .resource::<RenderAssets<RenderMesh>>()
        .get(mesh.id())?;
    let allocation = world
        .resource::<MeshAllocator>()
        .mesh_vertex_slice(&mesh.id())?;
    let layout = render_mesh
        .layout
        .0
        .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])
        .expect("probe position layout");
    assert_eq!(layout.attributes[0].format, VertexFormat::Float32x3);
    let first =
        u64::from(allocation.range.start) * layout.array_stride + layout.attributes[0].offset;

    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("VBD probe readback"),
        size: count as u64 * POSITION_BYTES,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    for vertex in 0..count as u64 {
        encoder.copy_buffer_to_buffer(
            allocation.buffer,
            first + vertex * layout.array_stride,
            &staging,
            vertex * POSITION_BYTES,
            POSITION_BYTES,
        );
    }
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |result| result.expect("map cloth vertices"));
    device
        .poll(PollType::wait_indefinitely())
        .expect("wait for cloth vertices");
    let bytes = slice.get_mapped_range().expect("mapped cloth vertices");
    let positions = bytes
        .chunks_exact(POSITION_BYTES as usize)
        .map(|bytes| Vec3::from_array(bytemuck::pod_read_unaligned(bytes)))
        .collect();
    drop(bytes);
    staging.unmap();
    Some(positions)
}
