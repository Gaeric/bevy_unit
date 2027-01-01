//! Wall time only grants permission to request ticks. It never determines a pose.

use bevy::prelude::*;
use bevy_cloth::{ClothDynamicAttachments, ClothRigidBatch, ClothRigidSync};
use std::time::Duration;

use super::{WARMUP, request, spawn_solver};
use crate::{bake::InitialBake, motion::TICK_HZ, realtime::TurnTick};

const END: u32 = 120;
const TICK: u128 = 1_000_000_000;

#[derive(Default)]
pub(super) struct Clock {
    paused: bool,
    // Nanoseconds times Hz. Discard excess wall time, never a simulation step.
    debt: u128,
    shown: u64,
}

impl Clock {
    fn due(&mut self, elapsed: Duration, requested: u64, recorded: u64) -> bool {
        if self.paused || self.shown == WARMUP + u64::from(END) {
            return false;
        }
        if self.shown >= WARMUP {
            self.debt = (self.debt + elapsed.as_nanos() * u128::from(TICK_HZ)).min(4 * TICK);
        }
        if recorded != requested {
            return false;
        }
        self.shown = recorded;
        if self.shown < WARMUP {
            return true;
        }
        if self.debt < TICK || self.shown == WARMUP + u64::from(END) {
            return false;
        }
        self.debt -= TICK;
        true
    }
}

pub(super) fn drive(
    mut commands: Commands,
    args: Res<crate::Args>,
    mut clock: Local<Clock>,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    pending: Query<(), With<InitialBake>>,
    mut target: ResMut<TurnTick>,
    mut live: Query<(
        Entity,
        &Mesh3d,
        &ClothDynamicAttachments,
        &bevy_cloth::ClothRenderMap,
        &mut ClothRigidBatch,
        &mut ClothRigidSync,
    )>,
) {
    let Ok((entity, mesh, pins, map, mut batch, mut sync)) = live.single_mut() else {
        return;
    };
    if keys.just_pressed(KeyCode::Space) {
        // Do not recycle a cursor or mailbox: an old render may still be recording.
        commands.entity(entity).despawn();
        spawn_solver(
            &mut commands,
            mesh.clone(),
            pins.0.clone(),
            map.clone(),
            &args,
        );
        *clock = Clock::default();
        target.0 = 0;
        info!("Live skirt restart: new solver, {WARMUP} warmup ticks");
        return;
    }
    if keys.just_pressed(KeyCode::KeyP) {
        clock.paused = !clock.paused;
        clock.debt = 0;
        info!("Live skirt paused={} tick={}", clock.paused, target.0);
        return;
    }
    if !pending.is_empty() {
        return;
    }
    let previous = clock.shown;
    let advance = clock.due(time.delta(), batch.sequence, sync.recorded());
    if clock.shown != previous {
        if !sync.present(clock.shown) {
            clock.shown = previous;
            return;
        }
        target.0 = clock.shown.saturating_sub(WARMUP) as u32;
        if clock.shown == WARMUP || target.0 == END {
            info!("Live skirt tick {} sequence={}", target.0, clock.shown);
        }
    }
    if advance {
        request(&mut batch, args.smooth_turn);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime::live_skirt::STEPS;

    #[test]
    fn stalled_render_slow_frames_and_pause_never_skip_or_replace_poses() {
        let mut clock = Clock::default();
        let slow = Duration::from_secs(2);
        let mut batch = ClothRigidBatch {
            sequence: 0,
            poses: vec![Isometry3d::IDENTITY; STEPS],
        };
        for n in 0..WARMUP + u64::from(END) {
            if n == WARMUP {
                assert!(!clock.due(slow, n, n));
                assert_eq!(clock.debt, 0);
            }
            assert!(clock.due(slow, batch.sequence, n));
            assert_eq!(clock.shown, n);
            request(&mut batch, false);
            assert_eq!(batch.sequence, n + 1);
            let poses = batch.poses.clone();
            for _ in 0..4 {
                assert!(!clock.due(slow, batch.sequence, n));
                assert_eq!(clock.shown, n);
                assert!(clock.debt <= 4 * TICK);
            }
            clock.paused = true;
            assert!(!clock.due(slow, batch.sequence, n + 1));
            assert_eq!(clock.shown, n);
            assert_eq!(batch.poses, poses);
            clock.paused = false;
        }
        for _ in 0..3 {
            assert!(!clock.due(slow, batch.sequence, batch.sequence));
            assert_eq!(clock.shown, WARMUP + 120);
        }
    }

    #[test]
    fn fractional_time_and_substep_endpoints_match_turn() {
        check_endpoints(false);
        check_endpoints(true);
    }

    fn check_endpoints(smooth: bool) {
        let mut clock = Clock {
            shown: WARMUP,
            ..default()
        };
        let mut batch = ClothRigidBatch {
            sequence: WARMUP,
            poses: vec![Isometry3d::IDENTITY; STEPS],
        };
        for _ in 0..2000 {
            if clock.due(Duration::from_millis(1), batch.sequence, batch.sequence) {
                request(&mut batch, smooth);
                let tick = batch.sequence - WARMUP;
                for (i, pose) in batch.poses.iter().enumerate() {
                    let t = (tick - 1) as f64 + (i + 1) as f64 / STEPS as f64;
                    let u = ((t - 30.) / 30.).clamp(0., 1.);
                    let fraction = if smooth {
                        3. * u * u - 2. * u.powi(3)
                    } else {
                        u
                    };
                    let yaw = fraction * std::f64::consts::FRAC_PI_3;
                    let expected = Quat::from_rotation_y(yaw as f32);
                    assert!(pose.rotation.abs_diff_eq(expected, 2e-7));
                }
            }
        }
        assert_eq!(batch.sequence, WARMUP + 120);
    }
}
