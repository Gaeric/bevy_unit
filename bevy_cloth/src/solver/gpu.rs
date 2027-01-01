//! GPU data buffers for one cloth instance; no binding or dispatch management.

use bevy::{
    prelude::Component,
    render::{
        render_resource::{Buffer, BufferInitDescriptor, BufferUsages},
        renderer::RenderDevice,
    },
};
use std::mem::size_of;

use crate::prepare::{ColoredGsSchedule, ConstraintColorRange, ConstraintSchedule, PreparedCloth};

use super::layout::{ConstraintRangeParams, StepParams};

/// XPBD stretch state. VBD has no constraint multipliers.
pub(crate) struct StretchBuffers {
    pub constraints: Buffer,
    pub lambdas: Buffer,
}

/// Present only when the prepared cloth has dihedral constraints.
/// Lambda indices follow the uploaded bend array, not the source edges.
/// Cleared at each substep start, accumulated across constraint iterations.
pub(crate) struct BendConstraintBuffers {
    pub constraints: Buffer,
    pub lambdas: Buffer,
}

/// Present only when at least one free particle has a reachable anchor.
pub(crate) struct TetherBuffers {
    pub constraints: Buffer,
    pub lambdas: Buffer,
}

/// Opt in at spawn to single-workgroup Colored GS suffixes (stretch and bend).
/// Other solvers ignore this marker. Rebuild the cloth to change it.
#[derive(Component, Clone, bevy::render::extract_component::ExtractComponent)]
#[extract_app(bevy::render::RenderApp)]
#[extract_component_filter(bevy::prelude::Added<ClothGsTail64>)]
pub struct ClothGsTail64;

/// Return the first fused slot. Each subsequent count occupies one byte of
/// the first slot's spare words, least significant byte first. No reordering.
fn pack_tail64(colors: &[ConstraintColorRange], stride: usize, bytes: &mut [u8]) -> Option<usize> {
    let prefix = colors.iter().rposition(|r| r.count > 64).map_or(0, |i| i + 1);
    let tail = &colors[prefix..];
    if !(2..=9).contains(&tail.len()) || super::pipeline::WORKGROUP_SIZE != 64 {
        return None;
    }
    let mut counts = [0u32; 2];
    let mut next = tail[0].start;
    for (i, range) in tail.iter().enumerate() {
        if range.start != next || !(1..=64).contains(&range.count) {
            return None;
        }
        next = next.checked_add(range.count)?;
        if i > 0 {
            counts[(i - 1) / 4] |= range.count << (8 * ((i - 1) % 4));
        }
    }
    let offset = prefix * stride + 8;
    bytes[offset..offset + 8].copy_from_slice(bytemuck::bytes_of(&counts));
    Some(prefix)
}

#[test]
fn tail64_boundaries_and_fallback() {
    let pack = |counts: &[u32]| {
        let mut start = 0;
        let colors: Vec<_> = counts.iter().map(|&count| {
            let range = ConstraintColorRange { start, count };
            start += count;
            range
        }).collect();
        let mut bytes = pack_constraint_range_params(&colors, 256);
        let original = bytes.clone();
        let first = pack_tail64(&colors, 256, &mut bytes);
        let words = first.map(|i| {
            let slot = &mut bytes[i * 256 + 8..i * 256 + 16];
            let packed = bytemuck::pod_read_unaligned::<[u32; 2]>(slot);
            slot.fill(0);
            packed
        });
        assert_eq!(bytes, original, "fallback slots must survive");
        first.zip(words)
    };
    assert_eq!(pack(&[65, 60, 14, 2]), Some((1, [0x020e, 0])));
    assert_eq!(pack(&[43, 27, 17, 5, 2, 1]), Some((0, [0x0205111b, 1])));
    assert_eq!(pack(&[64; 9]), Some((0, [0x40404040; 2])));
    for sizes in [&[][..], &[1], &[64, 65, 1], &[1, 0], &[1; 10]] {
        assert_eq!(pack(sizes), None);
    }
    let gap = [0, 2].map(|start| ConstraintColorRange { start, count: 1 });
    assert_eq!(pack_tail64(&gap, 16, &mut [0; 32]), None);
}

/// Per-color uniform slots used only for Colored GS dispatches.
pub(crate) struct ColoredGsRangeBuffers {
    pub stretch: Buffer,
    pub bend: Option<Buffer>,
    pub stretch_tail: Option<usize>,
    pub bend_tail: Option<usize>,
}

/// Owns only the data buffers uploaded to the GPU.
#[derive(Component)]
pub(crate) struct ClothBuffers {
    pub particles: Buffer,
    pub velocities: Buffer,
    pub previous_positions: Buffer,
    pub stretch: Option<StretchBuffers>,
    pub bending: Option<BendConstraintBuffers>,
    pub tethers: Option<TetherBuffers>,
    pub step_params: Buffer,
}

impl ClothBuffers {
    pub(super) fn clear_lambdas(&self, encoder: &mut bevy::render::render_resource::CommandEncoder) {
        if let Some(stretch) = &self.stretch {
            encoder.clear_buffer(&stretch.lambdas, 0, None);
        }
        if let Some(bend) = &self.bending {
            encoder.clear_buffer(&bend.lambdas, 0, None);
        }
        if let Some(tethers) = &self.tethers {
            encoder.clear_buffer(&tethers.lambdas, 0, None);
        }
    }

    /// Upload prepared data and externally prepared substep parameters.
    ///
    /// The caller retains the CPU color ranges for dispatch recording.
    pub fn new(device: &RenderDevice, prepared: &PreparedCloth, step_params: &StepParams) -> Self {
        let mut previous_positions: Vec<[f32; 4]> = prepared
            .particles
            .iter()
            .map(|particle| {
                let [x, y, z] = particle.position;
                [x, y, z, 0.0]
            })
            .collect();
        let uses_energy = matches!(
            prepared.schedule,
            ConstraintSchedule::Vbd { .. } | ConstraintSchedule::TinyNedoV3 { .. }
        );
        if uses_energy {
            // Keep the history prefix shared with velocity reconstruction. Energy solvers
            // writes the fixed inertia targets in the second half on prediction.
            let soft_count = match &prepared.schedule {
                ConstraintSchedule::Vbd { rest, .. } => rest.soft_count as usize,
                _ => 0,
            };
            previous_positions.resize(2 * prepared.particles.len() + soft_count, [0.0; 4]);
        }
        let storage = BufferUsages::STORAGE | BufferUsages::COPY_DST;
        #[cfg(test)]
        let storage = storage | BufferUsages::COPY_SRC;
        let uniform = BufferUsages::UNIFORM | BufferUsages::COPY_DST;
        let stretch = (!uses_energy).then(|| {
            let lambdas = vec![0.0_f32; prepared.stretch_constraints.len()];
            StretchBuffers {
                constraints: device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("xpbd stretch"),
                    contents: bytemuck::cast_slice(&prepared.stretch_constraints),
                    usage: storage,
                }),
                lambdas: device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("xpbd stretch lambdas"),
                    contents: bytemuck::cast_slice(&lambdas),
                    usage: storage,
                }),
            }
        });
        let bending = (!prepared.bend_constraints.is_empty()).then(|| {
            let lambdas = vec![0.0_f32; prepared.bend_constraints.len()];
            BendConstraintBuffers {
                constraints: device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("xpbd bend constraints"),
                    contents: bytemuck::cast_slice(&prepared.bend_constraints),
                    usage: BufferUsages::STORAGE,
                }),
                lambdas: device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("xpbd bend lambdas"),
                    contents: bytemuck::cast_slice(&lambdas),
                    usage: storage,
                }),
            }
        });

        let tethers = (!prepared.tethers.is_empty()).then(|| {
            let lambdas = vec![0.0_f32; prepared.tethers.len()];
            TetherBuffers {
                constraints: device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("xpbd tether constraints"),
                    contents: bytemuck::cast_slice(&prepared.tethers),
                    usage: BufferUsages::STORAGE,
                }),
                lambdas: device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("xpbd tether lambdas"),
                    contents: bytemuck::cast_slice(&lambdas),
                    usage: storage,
                }),
            }
        });

        Self {
            particles: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd particles"),
                contents: bytemuck::cast_slice(&prepared.particles),
                usage: storage,
            }),
            velocities: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd velocities"),
                contents: bytemuck::cast_slice(&prepared.velocities),
                usage: storage,
            }),
            previous_positions: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd previous positions"),
                contents: bytemuck::cast_slice(&previous_positions),
                usage: storage,
            }),
            stretch,
            bending,
            tethers,
            step_params: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd step params"),
                contents: bytemuck::bytes_of(step_params),
                usage: uniform,
            }),
        }
    }
}

impl ColoredGsRangeBuffers {
    pub fn new(device: &RenderDevice, schedule: &ColoredGsSchedule, tail64: bool) -> Self {
        let stride = constraint_range_param_stride(device) as usize;
        let pack = |colors: &[ConstraintColorRange]| {
            let mut bytes = pack_constraint_range_params(colors, stride);
            let tail = if tail64 {
                pack_tail64(colors, stride, &mut bytes)
            } else {
                None
            };
            (bytes, tail)
        };
        let (stretch_bytes, stretch_tail) = pack(&schedule.stretch_colors);
        let stretch = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("xpbd stretch group params"),
            contents: &stretch_bytes,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let (bytes, bend_tail) = pack(&schedule.bend_colors);
        let bend = (!bytes.is_empty()).then(|| {
            device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("xpbd bend group params"),
                contents: &bytes,
                usage: BufferUsages::UNIFORM,
            })
        });
        Self {
            stretch,
            bend,
            stretch_tail,
            bend_tail,
        }
    }
}

/// One immutable, device-aligned uniform slot per constraint color.
pub(crate) fn pack_constraint_range_params(
    ranges: &[ConstraintColorRange],
    stride: usize,
) -> Vec<u8> {
    let mut bytes = vec![0_u8; ranges.len() * stride];
    for (index, range) in ranges.iter().enumerate() {
        let params = ConstraintRangeParams {
            start: range.start,
            count: range.count,
            padding: [0; 2],
        };
        let offset = index * stride;
        bytes[offset..offset + size_of::<ConstraintRangeParams>()]
            .copy_from_slice(bytemuck::bytes_of(&params));
    }
    bytes
}

/// Byte distance between color slots; a color's dynamic offset is index * stride.
pub(crate) fn constraint_range_param_stride(device: &RenderDevice) -> u32 {
    let alignment = device.limits().min_uniform_buffer_offset_alignment;
    let payload_size = size_of::<ConstraintRangeParams>() as u32;
    payload_size.div_ceil(alignment) * alignment
}
