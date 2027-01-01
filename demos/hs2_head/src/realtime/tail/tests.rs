use super::*;
use crate::realtime::{decode, read_asset};

fn vertex(mesh: &Mesh, i: usize) -> Vertex {
    let xyz = |a| {
        let v = mesh.attribute(a).unwrap().as_float3().unwrap()[i];
        DVec3::from_array(v.map(f64::from))
    };
    let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
        panic!("expected packed tangents");
    };
    Vertex {
        position: xyz(Mesh::ATTRIBUTE_POSITION) * 0.1,
        normal: xyz(Mesh::ATTRIBUTE_NORMAL),
        tangent: DVec3::from_array([t[i][0], t[i][1], t[i][2]].map(f64::from)),
    }
}

fn unchanged_payload(before: &Mesh, after: &Mesh) {
    assert_eq!(before.indices(), after.indices());
    for attr in [Mesh::ATTRIBUTE_UV_0, Mesh::ATTRIBUTE_UV_1] {
        assert_eq!(before.attribute(attr), after.attribute(attr));
    }
    let flags = |mesh: &Mesh| {
        let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
            panic!("missing tangent");
        };
        t.iter().map(|v| v[3].to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(flags(before), flags(after));
}

fn unchanged(before: &Mesh, after: &Mesh) {
    unchanged_payload(before, after);
    for attr in [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_NORMAL,
        Mesh::ATTRIBUTE_TANGENT,
    ] {
        assert_eq!(before.attribute(attr), after.attribute(attr));
    }
}

#[derive(Default)]
struct Errors {
    position_m: f64,
    direction: f64,
}

impl Errors {
    fn check(&mut self, id: usize, actual: Vertex, p: DVec3, n: DVec3, t: DVec3) {
        let dp = actual.position.distance(p);
        let dn = actual.normal.distance(n);
        let dt = actual.tangent.distance(t);
        // f32 writeback near 20 render units: one position ULP is ~0.19 micrometres.
        assert!(dp <= 3e-7, "vertex {id}: position error {dp} m");
        assert!(dn <= 2e-7 && dt <= 2e-7, "vertex {id}: n={dn}, t={dt}");
        self.position_m = self.position_m.max(dp);
        self.direction = self.direction.max(dn.max(dt));
    }
}

fn exercise<const N: usize>() {
    let (source, _) = decode(&read_asset()).unwrap();
    let tail = Tail::<N>::bind(&source).unwrap();
    assert_eq!(tail.first, 9053);
    assert_eq!(tail.bindings.len(), 3081);
    assert_eq!(tail.rest.len(), 13);
    let mut mesh = source.clone();
    let mut errors = Errors::default();
    tail.deform(&mut mesh, &tail.rest, DQuat::IDENTITY).unwrap();
    unchanged(&source, &mesh);

    // Direct coordinate permutation is independent of the guide frame propagation.
    let rotation = DQuat::from_xyzw(0.5, 0.5, 0.5, 0.5);
    let offset = DVec3::new(0.1, -0.2, 0.3);
    let rotate = |p: DVec3| DVec3::new(p.z, p.x, p.y);
    let rigid: Vec<_> = tail
        .rest
        .iter()
        .map(|g| g.map(|p| rotate(p) + offset))
        .collect();
    tail.deform(&mut mesh, &rigid, rotation).unwrap();
    unchanged_payload(&source, &mesh);
    for id in tail.first..tail.first + tail.bindings.len() {
        let v = vertex(&source, id);
        errors.check(
            id,
            vertex(&mesh, id),
            rotate(v.position) + offset,
            rotate(v.normal),
            rotate(v.tangent),
        );
    }

    let mut min_tip_m = f64::INFINITY;
    for lock in 0..13 {
        let mut bent = tail.rest.clone();
        // Hinge spans a sample of the corresponding half-length wisp. Specify the
        // original ring numbers independently from the binding's knot selection.
        let (k, lo, hi) = match (N, lock % 2) {
            (29, 0) => (20, 20, 21),
            (29, _) => (5, 5, 6),
            (16, 0) => (10, 19, 21),
            (16, _) => (3, 6, 7),
            _ => unreachable!(),
        };
        let pivot = bent[lock][k];
        let next = bent[lock][k + 1];
        let axis = (next - pivot).cross(bent[lock][N - 1] - pivot).normalize();
        let angle = 0.35_f64;
        let swing = |v: DVec3, a: f64| {
            v * a.cos() + axis.cross(v) * a.sin() + axis * axis.dot(v) * (1.0 - a.cos())
        };
        for p in &mut bent[lock][k + 1..] {
            *p = pivot + swing(*p - pivot, angle);
        }
        tail.deform(&mut mesh, &bent, DQuat::IDENTITY).unwrap();
        unchanged_payload(&source, &mesh);
        let start = tail.first + lock * STRIDE;
        let ring_time = |ring: usize| {
            let u = ring as f64 / 28.0;
            u * (0.48 + 0.52 * u)
        };
        for id in 0..source.count_vertices() {
            let v = vertex(&source, id);
            let actual = vertex(&mesh, id);
            if !(start..start + STRIDE).contains(&id) {
                // Includes the tie and all untouched locks.
                errors.check(id, actual, v.position, v.normal, v.tangent);
                continue;
            }
            let j = id - start;
            let time = if j < 203 {
                ring_time(j / 7)
            } else {
                let sample = (j - 203) / 2 + [12, 0][lock % 2];
                sample as f64 / 28.0
            };
            let w = ((time - ring_time(lo)) / (ring_time(hi) - ring_time(lo))).clamp(0.0, 1.0);
            // Analytic hinge: translate the centre linearly, turn its offsets and
            // directions by the fractional angle. At w=1 the whole tip rotates.
            let lever = (next - pivot) * w;
            let p = pivot + swing(lever, angle) + swing(v.position - pivot - lever, angle * w);
            errors.check(
                id,
                actual,
                p,
                swing(v.normal, angle * w),
                swing(v.tangent, angle * w),
            );
        }
        for row in (start..start + TUBE).step_by(WIDTH) {
            assert_eq!(
                vertex(&mesh, row).position,
                vertex(&mesh, row + WIDTH - 1).position
            );
        }
        let tip = start + TUBE - 1;
        let moved = vertex(&mesh, tip)
            .position
            .distance(vertex(&source, tip).position);
        assert!(moved > 0.01, "lock {lock}: frozen tip");
        min_tip_m = min_tip_m.min(moved);
    }
    tail.deform(&mut mesh, &tail.rest, DQuat::IDENTITY).unwrap();
    unchanged(&source, &mesh);
    println!(
        "H1 nodes={N} position_m={} direction={} min_tip_m={min_tip_m}",
        errors.position_m, errors.direction
    );
}

#[test]
fn continuous_replay_matches_seek_and_reset() {
    use bevy::camera::primitives::MeshAabb;
    let (source, _) = decode(&read_asset()).unwrap();
    let mut mesh = source.clone();
    let mut player = dynamics::Turn::bind(&mesh, false).unwrap();
    let mut changed = false;
    let initial = source.get_aabb().unwrap();
    for tick in 0..=120 {
        let yaw = player.seek(&mut mesh, tick).unwrap();
        let bounds = mesh.get_aabb().unwrap();
        changed |= bounds != initial;
        let Float32x3(points) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else {
            panic!("missing positions");
        };
        for &point in points {
            let delta = (bevy::math::Vec3A::from(point) - bounds.center).abs();
            assert!((delta - bounds.half_extents).max_element() < 4e-6);
        }
        if matches!(tick, 30 | 43 | 60 | 64 | 120) {
            let mut reference = source.clone();
            let mut single = dynamics::Turn::bind(&source, false).unwrap();
            assert_eq!(single.seek(&mut reference, tick), Some(yaw));
            unchanged(&reference, &mesh);
        }
    }
    assert!(changed, "bounds stayed frozen");
    assert_eq!(player.seek(&mut mesh, 0), Some(0.0));
    unchanged(&source, &mesh);
}

#[test]
fn curl_replay_preserves_tail_and_resets() {
    use clap::Parser;
    assert!(crate::Args::try_parse_from(["demo", "--dynamic-curls"]).is_err());
    let (source, _) = decode(&read_asset()).unwrap();
    let mut mesh = source.clone();
    let mut player = dynamics::Turn::bind(&source, false).unwrap();
    player.enable_curls(&source).unwrap();
    let mut control = dynamics::Turn::bind(&source, false).unwrap();
    let mut reference = source.clone();
    let curl = 12134..15276;
    for tick in 0..=120 {
        let yaw = player.seek(&mut mesh, tick).unwrap();
        if tick <= 30 {
            unchanged(&source, &mesh);
        }
        if matches!(tick, 33 | 60 | 64 | 120) {
            assert_eq!(control.seek(&mut reference, tick), Some(yaw));
            unchanged_payload(&source, &mesh);
            for id in (0..curl.start).chain(curl.end..source.count_vertices()) {
                let a = vertex(&mesh, id);
                let b = vertex(&reference, id);
                assert_eq!(
                    (a.position, a.normal, a.tangent),
                    (b.position, b.normal, b.tangent)
                );
            }
            let mut single = dynamics::Turn::bind(&source, false).unwrap();
            single.enable_curls(&source).unwrap();
            let mut other = source.clone();
            assert_eq!(single.seek(&mut other, tick), Some(yaw));
            unchanged(&mesh, &other);
        }
    }
    player.seek(&mut mesh, 0).unwrap();
    unchanged(&source, &mesh);
    player.seek(&mut mesh, 120).unwrap();
    control.seek(&mut reference, 0).unwrap();
    control.enable_curls(&reference).unwrap();
    control.seek(&mut reference, 120).unwrap();
    unchanged(&mesh, &reference);
}

#[test]
fn curl_smooth_combined_seek_reset() {
    let (source, _) = decode(&read_asset()).unwrap();
    let start = || {
        let mut turn = dynamics::Turn::bind(&source, false).unwrap();
        turn.smooth_start();
        turn.enable_curls(&source).unwrap();
        turn.enable_fringe(&source).unwrap();
        turn
    };
    let mut player = start();
    let mut mesh = source.clone();
    for tick in [0, 30, 33, 40, 45, 60, 64, 120, 0, 40, 64, 120] {
        let yaw = player.seek(&mut mesh, tick).unwrap();
        let mut direct = source.clone();
        assert_eq!(start().seek(&mut direct, tick), Some(yaw));
        unchanged(&mesh, &direct);
        unchanged_payload(&source, &mesh);
        if tick <= 30 {
            unchanged(&mesh, &source);
        }
        if tick == 40 {
            assert!((yaw.to_degrees() - 60. * 7. / 27.).abs() < 1e-12);
        }
    }
}

#[test]
fn curl_ribbons_follow_groom_parameter() {
    let (mut mesh, _) = decode(&read_asset()).unwrap();
    let binding = curls::bind::<7>(&mesh).unwrap();
    for side in 0..2 {
        let start = side * 1571;
        for (j, t) in [
            (819, 0.0),
            (1123, 16.0 / 75.0),
            (1363, 50.0 / 75.0),
            (1570, 1.0),
        ] {
            let b = binding.bindings[start + j];
            assert!(((b.segment as f64 + b.weight) / 6.0 - t).abs() < 1e-12);
        }
    }
    let Float32x3(p) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION).unwrap() else {
        panic!()
    };
    p[12134 + 8][0] += 0.001;
    assert!(curls::bind::<7>(&mesh).is_none());
}

#[test]
fn original_rings() {
    exercise::<29>();
}

#[test]
fn reduced_guides() {
    exercise::<16>();
}

#[test]
fn invalid_guide_does_not_write() {
    let (source, _) = decode(&read_asset()).unwrap();
    let tail = Tail::<16>::bind(&source).unwrap();
    let mut mesh = source.clone();
    let mut guides = tail.rest.clone();
    guides[0][15].x += 0.1;
    let last = guides.last_mut().unwrap();
    last[15] = last[14];
    assert!(tail.deform(&mut mesh, &guides, DQuat::IDENTITY).is_none());
    unchanged(&source, &mesh);
}
