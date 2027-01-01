//! Analytic character motion v1. SI positions, +Y up. Independent of rendering.

use std::{num::NonZeroU32, time::Duration};

pub const TICK_HZ: u32 = 60;

#[derive(Clone, Copy, Debug)]
pub enum Motion {
    #[cfg(test)]
    Still,
    Turn,
    SmoothTurn,
    #[cfg(test)]
    Lift,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub translation_m: [f64; 3],
    pub yaw_rad: f64,
}

impl Pose {
    /// Rotate around the vertical axis through the model origin, then translate.
    pub fn point(self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        let [tx, ty, tz] = self.translation_m;
        let (s, c) = self.yaw_rad.sin_cos();
        [tx + c * x + s * z, ty + y, tz - s * x + c * z]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub tick: u64,
    pub substep: u32,
    pub previous: Pose,
    pub current: Pose,
}

pub struct Replay {
    motion: Motion,
    subdivisions: NonZeroU32,
    origin_m: [f64; 3],
    elapsed: Duration,
    completed: u64,
}

impl Replay {
    pub fn new(motion: Motion, subdivisions: NonZeroU32, origin_m: [f64; 3]) -> Self {
        Self {
            motion,
            subdivisions,
            origin_m,
            elapsed: Duration::ZERO,
            completed: 0,
        }
    }

    /// Teleport is a discontinuity: discard pending time and restart at the new origin.
    pub fn reset(&mut self, origin_m: [f64; 3]) {
        *self = Self::new(self.motion, self.subdivisions, origin_m);
    }

    fn pose(&self, tick: f64) -> Pose {
        let mut pose = Pose {
            translation_m: self.origin_m,
            yaw_rad: 0.0,
        };
        // Hold for 0.5 s, move at constant speed for 0.5 s, then stop abruptly.
        let phase = ((tick - 30.0) / 30.0).clamp(0.0, 1.0);
        match self.motion {
            #[cfg(test)]
            Motion::Still => (),
            Motion::Turn => pose.yaw_rad = phase * std::f64::consts::FRAC_PI_3,
            Motion::SmoothTurn => {
                pose.yaw_rad = phase * phase * (3.0 - 2.0 * phase) * std::f64::consts::FRAC_PI_3;
            }
            #[cfg(test)]
            Motion::Lift => pose.translation_m[1] += phase * 0.05,
        }
        pose
    }

    /// Emit only complete ticks. Never round 1/60 s to a fixed number of nanoseconds.
    pub fn advance(&mut self, delta: Duration, mut emit: impl FnMut(Step)) {
        self.elapsed += delta;
        let due = self.elapsed.as_nanos() * u128::from(TICK_HZ) / 1_000_000_000;
        let n = self.subdivisions.get();
        while u128::from(self.completed) < due {
            let start = self.completed as f64;
            let mut previous = self.pose(start);
            for substep in 1..=n {
                let current = self.pose(start + f64::from(substep) / f64::from(n));
                emit(Step {
                    tick: self.completed + 1,
                    substep,
                    previous,
                    current,
                });
                previous = current;
            }
            self.completed += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGIN: [f64; 3] = [0.3, 0.2, -0.5];
    const PIN: [f64; 3] = [0.0, 1.98, -0.1];
    const PROXY: [f64; 3] = [0.2, 1.65, 0.0];
    const N: usize = 4;

    fn replay(motion: Motion) -> Replay {
        Replay::new(motion, NonZeroU32::new(N as u32).unwrap(), ORIGIN)
    }

    // Frame lengths in 1/120 s units. Round timestamps, not individual deltas.
    fn run(motion: Motion, cadence: &[u64], reuse_end: bool) -> Vec<Step> {
        let mut player = replay(motion);
        let mut steps = Vec::new();
        let mut time = 0;
        let mut last = Duration::ZERO;
        for stride in cadence.iter().cycle() {
            time = (time + stride).min(1200);
            let now = Duration::from_nanos(time * 1_000_000_000 / 120);
            let first = steps.len();
            player.advance(now - last, |step| steps.push(step));
            let ticks = now.as_nanos() * 60 / 1_000_000_000;
            assert_eq!(steps.len(), ticks as usize * N, "frame time {now:?}");
            if reuse_end && steps.len() > first {
                let end = steps.last().unwrap().current;
                for step in &mut steps[first..] {
                    step.current = end;
                }
            }
            if time == 1200 {
                break;
            }
            last = now;
        }
        assert_eq!(steps.len(), 600 * N);
        steps
    }

    // Independent reference: seconds, degrees and lab-space probe coordinates.
    fn check(motion: Motion, steps: &[Step]) -> Result<(), String> {
        for (i, step) in steps.iter().enumerate() {
            assert_eq!(step.tick, (1 + i / N) as u64);
            assert_eq!(step.substep, (1 + i % N) as u32);
            for (k, pose) in [(i, step.previous), (i + 1, step.current)] {
                let seconds = (k as f64 / 240.0 - 0.5).clamp(0.0, 0.5);
                let (degrees, lift) = match motion {
                    Motion::Still => (0.0, 0.0),
                    Motion::Lift => (0.0, seconds * 0.1),
                    Motion::Turn => (seconds * 120.0, 0.0),
                    Motion::SmoothTurn => (720.0 * seconds.powi(2) - 960.0 * seconds.powi(3), 0.0),
                };
                let (s, c) = degrees.to_radians().sin_cos();
                let pin = [0.3 - 0.1 * s, 2.18 + lift, -0.5 - 0.1 * c];
                let proxy = [0.3 + 0.2 * c, 1.85 + lift, -0.5 - 0.2 * s];
                for (point, expected) in [(PIN, pin), (PROXY, proxy)] {
                    let actual = pose.point(point);
                    if !(0..3).all(|j| (actual[j] - expected[j]).abs() <= 1e-12) {
                        return Err(format!(
                            "sample {k} point {point:?}: expected {expected:?}, got {actual:?}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn frame_end_reuse_is_detected() {
        let faulty = run(Motion::Turn, &[4], true);
        let error = check(Motion::Turn, &faulty).unwrap_err();
        assert!(error.starts_with("sample 121 "), "{error}");
    }

    #[test]
    fn cadence_and_geometry() {
        for motion in [
            Motion::Still,
            Motion::Turn,
            Motion::Lift,
            Motion::SmoothTurn,
        ] {
            let reference = run(motion, &[2], false);
            for cadence in [&[1][..], &[2], &[4], &[1, 2, 11, 1, 5]] {
                let steps = run(motion, cadence, false);
                check(motion, &steps).unwrap();
                for (step, expected) in steps.iter().zip(&reference) {
                    assert_eq!(step, expected, "{motion:?} {cadence:?}");
                }
                println!("verified {motion:?} {cadence:?} steps={}", steps.len());
            }
        }
    }

    #[test]
    fn teleport_discards_history_and_fractional_time() {
        let mut old = replay(Motion::Turn);
        old.advance(Duration::from_millis(713), |_| {});
        let origin = [3.0, -1.0, 2.0];
        old.reset(origin);
        let mut fresh = Replay::new(Motion::Turn, old.subdivisions, origin);
        let mut a = Vec::new();
        let mut b = Vec::new();
        for ms in [8, 9, 600] {
            old.advance(Duration::from_millis(ms), |s| a.push(s));
            fresh.advance(Duration::from_millis(ms), |s| b.push(s));
            assert!(a == b);
        }
        assert_eq!(a[0].previous.point([0.0; 3]), origin);
        assert_eq!(a[0].previous, a[0].current);
    }
}
