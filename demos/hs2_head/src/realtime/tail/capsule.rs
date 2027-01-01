//! X1b test fixture. Upper back only, not a fitted whole-body collider.
use super::*;
use std::io::Write;

pub(in crate::realtime::tail) fn shift(tick: f64) -> DVec3 {
    let phase = ((tick - 30.0).min(105.0 - tick) / 30.0).clamp(0.0, 1.0);
    -DVec3::Z * (0.055 * phase)
}

// Model metres: horizontal shoulder axis; approximate 117 mm back extent.
// Shallow curvature follows the patch to the neck rim (y=1.838, z=-0.075).
const CENTER: DVec3 = DVec3::new(0.0, 1.650, 0.283);
const HALF: f64 = 0.065;
const RADIUS: f64 = 0.400 + 0.026; // back plus guide allowance

fn radial(local: DVec3) -> DVec3 {
    local - CENTER - DVec3::X * local.x.clamp(-HALF, HALF)
}

// Closest point on the edge-length sphere in the exterior tangent half-space.
// If the plane is unreachable, point outwards and let the residual check flag it.
fn project(parent: DVec3, free: DVec3, normal: DVec3, depth: f64) -> DVec3 {
    let edge = free - parent;
    let along = edge.dot(normal);
    let h = along + depth;
    let tangent = (edge - along * normal)
        .try_normalize()
        .unwrap_or_else(|| normal.any_orthonormal_vector());
    let length = edge.length();
    let side = (length * length - h * h).max(0.0).sqrt();
    parent + normal * h.min(length) + tangent * side
}

#[test]
fn analytic_capsule() {
    let n = -DVec3::Z;
    let surface = CENTER + RADIUS * n;
    assert!((radial(surface).length() - RADIUS).abs() < 1e-14);
    let cap = CENTER + DVec3::X * (HALF + RADIUS - 0.002);
    assert!((RADIUS - radial(cap).length() - 0.002).abs() < 1e-14);
    let parent = surface + DVec3::Y * 0.004;
    let free = surface - n * 0.003;
    let p = project(parent, free, n, RADIUS - radial(free).length());
    assert!(p.distance(surface - DVec3::Y * 0.001) < 1e-14);
    assert!((p.distance(parent) - 0.005).abs() < 1e-14);
}

pub(in crate::realtime::tail) const HEADER: &str = "case,step,shift_m,intrusions,corrections,max_push_m,lock,node,residual_m,strain,velocity_error_mps,speed_mps,slip_m,inward_mps";

impl Turn {
    pub(in crate::realtime::tail) fn probe(
        &mut self,
        mesh: &mut Mesh,
        tick: u32,
        case: &str,
        log: &mut impl Write,
    ) {
        let offset = |time| {
            if case == "clear" {
                DVec3::ZERO
            } else {
                shift(time)
            }
        };
        self.seek_with(mesh, tick, |sim, rest, step, gravity| {
            let id = (step.tick - 1) * u64::from(SUBSTEPS) + u64::from(step.substep);
            let time = id as f64 / f64::from(SUBSTEPS);
            let delta = offset(time);
            let prev_delta = offset(time - 1.0 / f64::from(SUBSTEPS));
            let rotation = DQuat::from_rotation_y(step.current.yaw_rad);
            let previous = DQuat::from_rotation_y(-step.previous.yaw_rad);
            let local = |p: DVec3| rotation.inverse() * p - delta;
            let old = sim.positions.clone();
            let mut active = [[false; NODES]; LOCKS];
            let mut intrusions = 0;
            let mut corrections = 0;
            let mut worst = (0.0, 0, 0);
            sim.step_with(rest, step.current, gravity, |lock, i, parent, free| {
                let r = radial(local(free));
                let depth = RADIUS - r.length();
                if depth <= 0.0 {
                    return free;
                }
                intrusions += 1;
                active[lock][i] = true;
                if case == "off" {
                    return free;
                }
                corrections += 1;
                let p = project(parent, free, rotation * r.normalize(), depth);
                let push = p.distance(free);
                if push > worst.0 {
                    worst = (push, lock, i);
                }
                p
            });
            let mut residual = 0.0_f64;
            let mut strain = 0.0_f64;
            let mut error = 0.0_f64;
            let mut speed = 0.0_f64;
            let mut slip = 0.0;
            let mut inward = 0.0_f64;
            for (lock, g) in sim.positions.iter().enumerate() {
                for (i, &p) in g.iter().enumerate() {
                    let v = sim.velocities[lock][i];
                    assert!(p.is_finite() && v.is_finite(), "{case} {id} {lock}/{i}");
                    let r = radial(local(p));
                    residual = residual.max(RADIUS - r.length());
                    if i > 0 {
                        let length = rest[lock][i].distance(rest[lock][i - 1]);
                        strain = strain.max((p.distance(g[i - 1]) / length - 1.0).abs());
                    }
                    if i < 2 {
                        assert_eq!(p, target(step.current, rest[lock][i]));
                        continue;
                    }
                    let before = old[lock][i];
                    error = error.max((before + DT * v).distance(p) / DT);
                    speed = speed.max(v.length());
                    if active[lock][i] {
                        // Material displacement in the translating, rotating back frame.
                        let travel = local(p) - (previous * before - prev_delta);
                        let n = r.normalize();
                        let normal = n.dot(travel);
                        slip += (travel - normal * n).length();
                        inward = inward.max(-normal / DT);
                    }
                }
            }
            let (push, lock, node) = worst;
            let shift = -delta.z;
            writeln!(log, "{case},{id},{shift},{intrusions},{corrections},{push},{lock},{node},{residual},{strain},{error},{speed},{slip},{inward}").unwrap();
        })
        .unwrap();
    }

    pub(in crate::realtime::tail) fn assert_same_guides(&self, reference: &Turn) {
        assert_eq!(self.sim.positions, reference.sim.positions);
        assert_eq!(self.sim.velocities, reference.sim.velocities);
    }
}
