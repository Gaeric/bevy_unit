//! Opt-in GPU timestamp measurements for one cloth. Tick and mesh output are measured separately.

mod gpu;

use bevy::prelude::*;
use std::sync::{Arc, Mutex, MutexGuard};

pub(crate) use gpu::{OutputTiming, RenderTimings, TickProfile, TickTiming};

/// Main-world control and statistics for the GPU timing session installed by `ClothDebugPlugin`.
#[derive(Resource)]
pub struct ClothGpuTimings {
    target: Option<Entity>,
    stage_detail: bool,
    shared: Arc<Mutex<Session>>,
}

impl Default for ClothGpuTimings {
    fn default() -> Self {
        Self {
            target: None,
            stage_detail: true,
            shared: Default::default(),
        }
    }
}

impl ClothGpuTimings {
    /// Select a main-world cloth entity. Changing the target resets all statistics.
    pub fn set_target(&mut self, target: Option<Entity>) {
        if self.target == target {
            return;
        }
        self.target = target;
        self.session().select(target.is_some());
    }

    pub fn target(&self) -> Option<Entity> {
        self.target
    }

    /// Enable VBD and tinyNeDO stage timestamps when supported (default: true). Disable for whole-tick
    /// comparisons. Changing this setting starts a fresh session for the selected cloth.
    pub fn set_stage_detail(&mut self, enabled: bool) {
        if self.stage_detail == enabled {
            return;
        }
        self.stage_detail = enabled;
        if self.target.is_some() {
            self.session().select(true);
        }
    }

    /// Clear the peak without resetting the mean. Already captured ticks cannot become the new peak.
    pub fn reset_peak(&mut self) {
        self.session().reset_peak();
    }

    pub fn snapshot(&self) -> TimingSnapshot {
        self.session().snapshot.clone()
    }

    fn session(&self) -> MutexGuard<'_, Session> {
        lock(&self.shared)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TimingStatus {
    #[default]
    Off,
    /// The selected cloth has not yet recorded a timing-capable tick.
    Pending,
    Unsupported,
    TotalsOnly,
    Detailed,
    /// Compute pass boundary timestamps are available, but encoder timestamps are not.
    OutputOnly,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimingSnapshot {
    pub status: TimingStatus,
    pub samples: u64,
    /// Attempted tick samples lost to backpressure or unusable readbacks (not missed output frames).
    pub skipped: u64,
    pub mean_tick_ms: Option<f64>,
    /// Accumulated over all sampled ticks, independent of peak resets.
    pub stage_totals: Vec<StageTotal>,
    pub peak: Option<PeakTick>,
    /// Most recent sampled render frame's mesh output, never included in the tick totals.
    pub output_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PeakTick {
    pub tick: u64,
    pub milliseconds: f64,
    pub stages: Vec<StageTime>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StageTime {
    pub stage: TimingStage,
    pub milliseconds: f64,
    pub calls: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StageTotal {
    pub stage: TimingStage,
    pub milliseconds: f64,
    pub calls: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimingStage {
    VbdContactRefresh,
    VbdVertexSolve,
    ParticleSelfContact,
    Predict,
    Gradient,
    Reduce,
    Encode,
    Restrict,
    Coarse1,
    SuperClear,
    SuperRestrict,
    SuperHop1,
    SuperHop2,
    SuperProlong,
    Coarse2,
    Prolong,
    Update,
    Finish,
    Apply,
    StaticContact,
    Velocity,
}

impl TimingStage {
    const ALL: [Self; 21] = [
        Self::VbdContactRefresh,
        Self::VbdVertexSolve,
        Self::ParticleSelfContact,
        Self::Predict,
        Self::Gradient,
        Self::Reduce,
        Self::Encode,
        Self::Restrict,
        Self::Coarse1,
        Self::SuperClear,
        Self::SuperRestrict,
        Self::SuperHop1,
        Self::SuperHop2,
        Self::SuperProlong,
        Self::Coarse2,
        Self::Prolong,
        Self::Update,
        Self::Finish,
        Self::Apply,
        Self::StaticContact,
        Self::Velocity,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::VbdContactRefresh => "VBD contact refresh",
            Self::VbdVertexSolve => "VBD vertex solve",
            Self::ParticleSelfContact => "Particle self-contact",
            Self::Predict => "predict + pins",
            Self::Gradient => "clear + gradient",
            Self::Reduce => "nedo_reduce",
            Self::Encode => "nedo_encode",
            Self::Restrict => "nedo_restrict",
            Self::Coarse1 => "nedo_coarse1",
            Self::SuperClear => "super_clear",
            Self::SuperRestrict => "super_restrict",
            Self::SuperHop1 => "super_hop1",
            Self::SuperHop2 => "super_hop2",
            Self::SuperProlong => "super_prolong",
            Self::Coarse2 => "nedo_coarse2",
            Self::Prolong => "nedo_prolong",
            Self::Update => "nedo_update",
            Self::Finish => "nedo_finish",
            Self::Apply => "apply + accept",
            Self::StaticContact => "static contact",
            Self::Velocity => "velocity",
        }
    }
}

#[derive(Default)]
struct Session {
    id: u64,
    peak_generation: u64,
    last_output_frame: Option<u64>,
    snapshot: TimingSnapshot,
}

#[derive(Clone, Copy)]
struct CaptureStamp {
    session: u64,
    peak_generation: u64,
}

impl Session {
    fn select(&mut self, enabled: bool) {
        let id = self.id + 1;
        *self = Self {
            id,
            ..Default::default()
        };
        if enabled {
            self.snapshot.status = TimingStatus::Pending;
        }
    }

    fn reset_peak(&mut self) {
        self.peak_generation += 1;
        self.snapshot.peak = None;
    }

    fn capture(&self, session: u64) -> Option<CaptureStamp> {
        (self.id == session).then_some(CaptureStamp {
            session,
            peak_generation: self.peak_generation,
        })
    }

    fn skip_tick(&mut self, session: u64) {
        if session == self.id {
            self.snapshot.skipped += 1;
        }
    }

    fn add_tick(&mut self, stamp: CaptureStamp, sample: PeakTick) {
        if stamp.session != self.id {
            return;
        }
        self.snapshot.samples += 1;
        let mean = self
            .snapshot
            .mean_tick_ms
            .get_or_insert(sample.milliseconds);
        *mean += (sample.milliseconds - *mean) / self.snapshot.samples as f64;

        for stage in &sample.stages {
            let totals = &mut self.snapshot.stage_totals;
            if let Some(total) = totals.iter_mut().find(|t| t.stage == stage.stage) {
                total.calls += u64::from(stage.calls);
                total.milliseconds += stage.milliseconds;
            } else {
                totals.push(StageTotal {
                    stage: stage.stage,
                    milliseconds: stage.milliseconds,
                    calls: u64::from(stage.calls),
                });
            }
        }

        if stamp.peak_generation == self.peak_generation
            && self.snapshot.peak.as_ref().is_none_or(|peak| {
                sample.milliseconds > peak.milliseconds
                    || (sample.milliseconds == peak.milliseconds && sample.tick < peak.tick)
            })
        {
            self.snapshot.peak = Some(sample);
        }
    }

    fn add_output(&mut self, session: u64, frame: u64, milliseconds: f64) {
        if session == self.id
            && self
                .last_output_frame
                .is_none_or(|previous| frame > previous)
        {
            self.last_output_frame = Some(frame);
            self.snapshot.output_ms = Some(milliseconds);
        }
    }
}

fn lock(shared: &Mutex<Session>) -> MutexGuard<'_, Session> {
    shared.lock().unwrap_or_else(|error| error.into_inner())
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<ClothGpuTimings>();
    gpu::install(app);
}

#[cfg(test)]
mod tests;
