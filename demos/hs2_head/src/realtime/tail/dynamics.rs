//! H2a: free-space guide baseline. Not a contact or twist solver.

use super::*;
use crate::motion::{Pose, TICK_HZ};

const NODES: usize = 16;
const SUBSTEPS: u32 = 4;
const DT: f64 = 1.0 / (TICK_HZ * SUBSTEPS) as f64;
type Chain = [DVec3; NODES];

const GRAVITY: DVec3 = DVec3::new(0.0, -9.81, 0.0);

// Approximate the authored style as already equilibrated under upright gravity.
// Only the preload rotates with the head, not world gravity.
fn loaded_gravity(head: DQuat) -> DVec3 {
    GRAVITY - head * GRAVITY
}

struct Dynamics<const N: usize = NODES> {
    positions: Vec<[DVec3; N]>,
    velocities: Vec<[DVec3; N]>,
    lengths: Vec<[f64; N]>,
    pinned: usize,
    drag_rate: f64,
    tip_stiffness: f64,
    root_extra: f64,
}

fn target(pose: Pose, p: DVec3) -> DVec3 {
    DVec3::from_array(pose.point(p.to_array()))
}

impl<const N: usize> Dynamics<N> {
    fn new(rest: &[[DVec3; N]], pose: Pose) -> Self {
        let lengths = rest
            .iter()
            .map(|g| std::array::from_fn(|i| g[i].distance(g[i.saturating_sub(1)])))
            .collect();
        Self {
            positions: rest.iter().map(|g| g.map(|p| target(pose, p))).collect(),
            velocities: vec![[DVec3::ZERO; N]; rest.len()],
            lengths,
            pinned: 2,
            drag_rate: 6.0,
            tip_stiffness: 320.0,
            root_extra: 1800.0,
        }
    }

    fn step(&mut self, rest: &[[DVec3; N]], pose: Pose, gravity: DVec3) {
        self.step_with(rest, pose, gravity, |_, _, _, p| p);
    }

    fn step_with(
        &mut self,
        rest: &[[DVec3; N]],
        pose: Pose,
        gravity: DVec3,
        mut project: impl FnMut(usize, usize, DVec3, DVec3) -> DVec3,
    ) {
        // Character-space shape drive in s^-2; not calibrated material constants.
        let drag = (-self.drag_rate * DT).exp();
        for (lock, bind) in rest.iter().enumerate() {
            let x = &mut self.positions[lock];
            let v = &mut self.velocities[lock];
            let old = *x;
            let goal = bind.map(|p| target(pose, p));
            x[..self.pinned].copy_from_slice(&goal[..self.pinned]);
            for i in self.pinned..N {
                let root_weight = 1.0 - i as f64 / (N - 1) as f64;
                let stiffness = self.tip_stiffness + self.root_extra * root_weight.powi(2);
                let acceleration = gravity + stiffness * (goal[i] - old[i]);
                let predicted = old[i] + DT * (drag * v[i] + DT * acceleration);
                // Follow-the-leader length projection. No global iterations.
                let edge = (predicted - x[i - 1])
                    .try_normalize()
                    .unwrap_or_else(|| (goal[i] - goal[i - 1]).normalize());
                let free = x[i - 1] + edge * self.lengths[lock][i];
                x[i] = project(lock, i, x[i - 1], free);
                v[i] = (x[i] - old[i]) / DT;
            }
        }
    }
}

pub(super) struct Curls<const N: usize> {
    pub(super) binding: Tail<N>,
    sim: Dynamics<N>,
}

impl<const N: usize> Curls<N> {
    pub(super) fn bind(mesh: &Mesh) -> Option<Self> {
        let binding = curls::bind(mesh)?;
        let sim = Self::initial(&binding);
        Some(Self { binding, sim })
    }

    fn initial(binding: &Tail<N>) -> Dynamics<N> {
        Dynamics {
            // Match the pinned parameter interval [0,1/6] on both representations.
            pinned: 1 + (N - 1) / 6,
            drag_rate: 11.0,
            tip_stiffness: 720.0,
            root_extra: 4200.0,
            ..Dynamics::new(&binding.rest, Turn::START)
        }
    }

    pub(super) fn step(&mut self, pose: Pose) {
        let gravity = loaded_gravity(DQuat::from_rotation_y(pose.yaw_rad));
        self.sim.step(&self.binding.rest, pose, gravity);
        if N == curls::NODES {
            // Project the backbone onto one smooth bending mode. The free
            // tip predicts the transverse amplitude. Linear slope gives a
            // quadratic displacement, clamped at the last pinned knot.
            let pin = self.sim.pinned - 1;
            for (lock, rest) in self.binding.rest.iter().enumerate() {
                let x = &mut self.sim.positions[lock];
                let v = &mut self.sim.velocities[lock];
                let axis = target(pose, rest[N - 1]) - x[pin];
                let offset = (x[N - 1] - x[pin]).reject_from(axis);
                for i in pin + 1..N {
                    let old = x[i] - v[i] * DT;
                    let midpoint = (i - pin) as f64 - 0.5;
                    let slope = 2.0 * midpoint / (N - 1 - pin) as f64;
                    let direction = (axis + slope * offset).normalize();
                    x[i] = x[i - 1] + direction * self.sim.lengths[lock][i];
                    v[i] = (x[i] - old) / DT;
                }
            }
        }
    }

    pub(super) fn deform(&self, mesh: &mut Mesh, pose: Pose) -> Option<()> {
        let inverse = DQuat::from_rotation_y(-pose.yaw_rad);
        let origin = DVec3::from_array(pose.translation_m);
        let local = [0, 1].map(|i| self.sim.positions[i].map(|p| inverse * (p - origin)));
        self.binding.deform(mesh, &local, DQuat::IDENTITY)
    }
}

/// Keep the solver in world metres. Convert only a scratch copy to mesh space.
#[derive(bevy::prelude::Component)]
pub(in crate::realtime) struct Turn {
    tail: Tail<NODES>,
    sim: Dynamics,
    curls: Option<Curls<{ curls::NODES }>>,
    fringe: Option<fringe::Fringe>,
    local: Vec<Chain>,
    clock: crate::motion::Replay,
    pose: Pose,
    rigid: bool,
    pub(in crate::realtime) tick: u32,
}

impl Turn {
    const START: Pose = Pose {
        yaw_rad: 0.0,
        translation_m: [0.0; 3],
    };

    pub(in crate::realtime) fn bind(mesh: &Mesh, rigid: bool) -> Option<Self> {
        use crate::motion::{Motion, Replay};
        let tail = Tail::<NODES>::bind(mesh)?;
        let clock = Replay::new(Motion::Turn, std::num::NonZeroU32::new(SUBSTEPS)?, [0.0; 3]);
        Some(Self {
            sim: Dynamics::new(&tail.rest, Self::START),
            curls: None,
            fringe: None,
            local: tail.rest.clone(),
            tail,
            clock,
            pose: Self::START,
            rigid,
            tick: 0,
        })
    }

    pub(in crate::realtime) fn smooth_start(&mut self) {
        assert_eq!(self.tick, 0);
        self.clock = crate::motion::Replay::new(
            crate::motion::Motion::SmoothTurn,
            std::num::NonZeroU32::new(SUBSTEPS).expect("nonzero hair rate"),
            [0.0; 3],
        );
    }

    pub(in crate::realtime) fn enable_curls(&mut self, mesh: &Mesh) -> Option<()> {
        if self.tick != 0 {
            return None;
        }
        self.curls = Some(Curls::bind(mesh)?);
        Some(())
    }

    pub(in crate::realtime) fn enable_fringe(&mut self, mesh: &Mesh) -> Option<()> {
        if self.tick != 0 {
            return None;
        }
        self.fringe = Some(fringe::Fringe::bind(mesh)?);
        Some(())
    }

    pub(in crate::realtime) fn seek(&mut self, mesh: &mut Mesh, tick: u32) -> Option<f64> {
        self.seek_with(mesh, tick, |sim, rest, step, gravity| {
            sim.step(rest, step.current, gravity);
        })
    }

    fn seek_with(
        &mut self,
        mesh: &mut Mesh,
        tick: u32,
        mut advance: impl FnMut(&mut Dynamics, &[Chain], crate::motion::Step, DVec3),
    ) -> Option<f64> {
        if tick < self.tick {
            self.sim = Dynamics::new(&self.tail.rest, Self::START);
            if let Some(c) = &mut self.curls {
                c.sim = Curls::initial(&c.binding);
            }
            if let Some(f) = &mut self.fringe {
                f.reset();
            }
            self.clock.reset([0.0; 3]);
            self.pose = Self::START;
            self.tick = 0;
        }
        let ns = |i: u32| (u64::from(i) * 1_000_000_000).div_ceil(u64::from(TICK_HZ));
        let delta = std::time::Duration::from_nanos(ns(tick) - ns(self.tick));
        self.clock.advance(delta, |step| {
            self.pose = step.current;
            if let Some(f) = &mut self.fringe {
                f.step(step, DT);
            }
            if let Some(c) = &mut self.curls {
                c.step(self.pose);
            }
            if !self.rigid {
                let gravity = loaded_gravity(DQuat::from_rotation_y(self.pose.yaw_rad));
                advance(&mut self.sim, &self.tail.rest, step, gravity);
            }
        });
        self.tick = tick;
        if let Some(f) = &mut self.fringe {
            f.deform(mesh)?;
        }
        if let Some(c) = &self.curls {
            c.deform(mesh, self.pose)?;
        }
        if !self.rigid {
            let inverse = DQuat::from_rotation_y(-self.pose.yaw_rad);
            for (dst, src) in self.local.iter_mut().zip(&self.sim.positions) {
                *dst = src.map(|p| inverse * p);
            }
            self.tail.deform(mesh, &self.local, DQuat::IDENTITY)?;
        }
        Some(self.pose.yaw_rad)
    }
}

#[cfg(test)]
#[path = "capsule.rs"]
pub(super) mod capsule;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{Motion, Replay};
    use crate::realtime::{decode, read_asset};
    use std::{num::NonZeroU32, time::Duration};

    const ZERO: Pose = Pose {
        yaw_rad: 0.0,
        translation_m: [0.0; 3],
    };
    const TIP: usize = NODES - 1;

    fn fixture() -> Tail<NODES> {
        let (mesh, _) = decode(&read_asset()).unwrap();
        Tail::bind(&mesh).unwrap()
    }

    #[test]
    fn neutral_and_gravity() {
        let tail = fixture();
        let mut sim = Dynamics::new(&tail.rest, ZERO);
        for _ in 0..240 {
            sim.step(&tail.rest, ZERO, DVec3::ZERO);
        }
        for (g, rest) in sim.positions.iter().zip(&tail.rest) {
            for (p, r) in g.iter().zip(rest) {
                assert!(p.distance(*r) < 1e-10);
            }
        }
        // First free node: gravity may change only the direction of the fixed-length edge.
        sim.step(&tail.rest, ZERO, GRAVITY);
        for (g, rest) in sim.positions.iter().zip(&tail.rest) {
            let predicted = rest[2] + GRAVITY / (240.0 * 240.0);
            let edge = g[2] - rest[1];
            assert!(edge.cross(predicted - rest[1]).length() < 1e-12);
            assert!(g[2].y < rest[2].y);
        }
    }

    #[test]
    fn authored_equilibrium_and_tilt() {
        let tail = fixture();
        let mut sim = Dynamics::new(&tail.rest, ZERO);
        // Express world gravity in the character's frame. An upright preload is
        // fixed in that frame: it must not cancel a change in the gravity direction.
        let tilt = DQuat::from_rotation_z(0.6);
        let local_gravity = tilt.inverse() * loaded_gravity(tilt);
        for _ in 0..240 {
            sim.step(&tail.rest, ZERO, local_gravity);
        }
        let lateral = sim
            .positions
            .iter()
            .zip(&tail.rest)
            .map(|(g, r)| (g[TIP] - r[TIP]).x)
            .sum::<f64>()
            / LOCKS as f64;
        assert!(lateral < -0.001, "missing tilt response: {lateral}");
    }

    #[test]
    fn turn_and_stop() {
        turn_case(false);
        turn_case(true);
    }

    fn turn_case(preload: bool) {
        let tail = fixture();
        let mut sim = Dynamics::new(&tail.rest, ZERO);
        let gravity = |pose: Pose| {
            if preload {
                loaded_gravity(DQuat::from_rotation_y(pose.yaw_rad))
            } else {
                GRAVITY
            }
        };
        // Separate gravity equilibrium from the motion relative to a rigid character.
        for _ in 0..2400 {
            sim.step(&tail.rest, ZERO, gravity(ZERO));
        }
        let settled = sim.positions.clone();
        let mut sag = 0.0_f64;
        for (g, rest) in settled.iter().zip(&tail.rest) {
            sag = sag.max(g[TIP].distance(rest[TIP]));
        }
        let mut replay = Replay::new(Motion::Turn, NonZeroU32::new(SUBSTEPS).unwrap(), [0.0; 3]);
        let mut strain = 0.0_f64;
        let mut lag = 0.0_f64;
        let mut overshoot = 0.0_f64;
        let mut residual = 0.0_f64;
        let mut steps = 0;
        replay.advance(Duration::from_secs(10), |step| {
            steps += 1;
            let pose = step.current;
            sim.step(&tail.rest, pose, gravity(pose));
            let mut signed = 0.0;
            for (lock, g) in sim.positions.iter().enumerate() {
                let rest = &tail.rest[lock];
                for i in 0..NODES {
                    assert!(g[i].is_finite(), "step {steps}, lock {lock}, node {i}");
                    if i < 2 {
                        assert_eq!(g[i], target(pose, rest[i]));
                    }
                    if i > 0 {
                        let ratio = g[i].distance(g[i - 1]) / rest[i].distance(rest[i - 1]);
                        strain = strain.max((ratio - 1.0).abs());
                    }
                }
                let rigid = target(pose, settled[lock][TIP]);
                let relative = g[TIP] - rigid;
                signed += relative.dot(DVec3::Y.cross(rigid).normalize()) / LOCKS as f64;
                if step.tick > 540 {
                    residual = residual.max(relative.length());
                }
            }
            if (31..=60).contains(&step.tick) {
                lag = lag.max(-signed);
            } else if (61..=120).contains(&step.tick) {
                overshoot = overshoot.max(signed);
            }
            if step.substep == SUBSTEPS && step.tick <= 120 {
                let root = DQuat::from_rotation_y(pose.yaw_rad);
                let out = tail.evaluate(&sim.positions, root).expect("guide flip");
                assert!(out.iter().all(|v| v.position.is_finite()
                    && v.normal.is_finite()
                    && v.tangent.is_finite()));
            }
        });
        println!(
            "H2a preload={preload} steps={steps} strain={strain:e} sag_m={sag:e} lag_m={lag:e} overshoot_m={overshoot:e} residual_m={residual:e}"
        );
        assert_eq!(steps, 2400);
        if preload {
            assert!(sag < 1e-10, "upright equilibrium changed");
        } else {
            assert!(sag > 0.001, "missing gravity response");
        }
        assert!(strain < 1e-10);
        assert!(lag > 0.001 && overshoot > 0.001, "no relative swing");
        assert!(residual < 0.0001, "drift from settled pose");
    }
}
