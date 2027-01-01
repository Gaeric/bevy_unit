//! CPU reference binding for the HS2R0001 ponytail, in metres.
//! Keep the original signed tangent W and both UV sets in the render mesh.

use bevy::{
    math::{DQuat, DVec3},
    mesh::VertexAttributeValues::{Float32x2, Float32x3, Float32x4},
    prelude::Mesh,
};

const LOCKS: usize = 13;
const RINGS: usize = 29;
const WIDTH: usize = 7; // six samples and one UV seam duplicate
const TUBE: usize = WIDTH * RINGS;
const STRIDE: usize = TUBE + 2 * 17;
const SCALE: f64 = 10.0;

#[derive(Clone, Copy)]
struct Vertex {
    position: DVec3,
    normal: DVec3,
    tangent: DVec3,
}

#[derive(Clone, Copy)]
struct Binding {
    segment: usize,
    weight: f64,
    local: Vertex,
}

pub(super) struct Tail<const N: usize> {
    first: usize,
    pub(super) rest: Vec<[DVec3; N]>,
    bindings: Vec<Binding>,
}

// realtime_locks._tube places more cross sections near the tie.
fn parameter(i: usize) -> f64 {
    let u = i as f64 / (RINGS - 1) as f64;
    0.48 * u + 0.52 * u * u
}

fn vertex_parameter(lock: usize, vertex: usize) -> f64 {
    if vertex < TUBE {
        return parameter(vertex / WIDTH);
    }
    // tail() takes groom points [12..29] on even locks and [0..17] on odd ones.
    let start = if lock % 2 == 0 { 12 } else { 0 };
    (start + (vertex - TUBE) / 2) as f64 / (RINGS - 1) as f64
}

fn segment(knots: &[f64], t: f64) -> (usize, f64) {
    let j = knots.partition_point(|&x| x < t).clamp(1, knots.len() - 1);
    (j - 1, (t - knots[j - 1]) / (knots[j] - knots[j - 1]))
}

impl<const N: usize> Tail<N> {
    /// Bind once, before extraction. This is the ordered grid emitted by realtime_locks.py.
    pub(super) fn bind(mesh: &Mesh) -> Option<Self> {
        if !(2..=RINGS).contains(&N) {
            return None;
        }
        let pos = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
        let normals = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
        let Float32x4(tangents) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT)? else {
            return None;
        };
        let Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)? else {
            return None;
        };
        let is_tail = |p: &[f32; 2]| (0.5..0.75).contains(&p[0]) && p[1] >= 0.5;
        let first = uv.iter().position(is_tail)?;
        let end = first + LOCKS * STRIDE;
        if !uv.get(first..end)?.iter().all(is_tail)
            || uv[end..].iter().any(is_tail)
            || [pos.len(), normals.len(), tangents.len()]
                .iter()
                .any(|&n| n < end)
        {
            return None;
        }
        let source: [f64; RINGS] = std::array::from_fn(parameter);
        // Use actual rings, including both endpoints. Preserve omitted detail as local offsets.
        let keep: [usize; N] = std::array::from_fn(|i| (i * (RINGS - 1) + (N - 1) / 2) / (N - 1));
        let knots = keep.map(|i| source[i]);
        let mut rest = Vec::with_capacity(LOCKS);
        let mut bindings = Vec::with_capacity(end - first);
        for lock in 0..LOCKS {
            let base = first + lock * STRIDE;
            let mut centers = [DVec3::ZERO; RINGS];
            for (i, center) in centers.iter_mut().enumerate() {
                let row = base + i * WIDTH;
                if pos[row] != pos[row + WIDTH - 1] {
                    return None;
                }
                for &p in &pos[row..row + WIDTH - 1] {
                    *center += DVec3::from_array(p.map(f64::from));
                }
                *center /= (WIDTH - 1) as f64 * SCALE;
            }
            let guide = keep.map(|i| centers[i]);
            for v in 0..STRIDE {
                let id = base + v;
                let (i, weight) = segment(&knots, vertex_parameter(lock, v));
                let center = guide[i].lerp(guide[i + 1], weight);
                let [x, y, z, _] = tangents[id];
                bindings.push(Binding {
                    segment: i,
                    weight,
                    local: Vertex {
                        position: DVec3::from_array(pos[id].map(f64::from)) / SCALE - center,
                        normal: DVec3::from_array(normals[id].map(f64::from)),
                        tangent: DVec3::new(x.into(), y.into(), z.into()),
                    },
                });
            }
            rest.push(guide);
        }
        Some(Self {
            first,
            rest,
            bindings,
        })
    }

    /// Relative rotation at each knot. Keep the root frame fixed to the tie and
    /// propagate only the swing needed to match each successive edge direction.
    fn rotations(rest: &[DVec3; N], guide: &[DVec3; N], root: DQuat) -> Option<[DQuat; N]> {
        let mut rotations = [root; N];
        for i in 1..N {
            let previous = rotations[i - 1];
            let a = previous * (rest[i] - rest[i - 1]).try_normalize()?;
            let b = (guide[i] - guide[i - 1]).try_normalize()?;
            // Opposite directions have no unique shortest swing. Reject instead of flipping.
            if a.dot(b) < -0.999999 {
                return None;
            }
            rotations[i] = (DQuat::from_rotation_arc(a, b) * previous).normalize();
        }
        Some(rotations)
    }

    /// Evaluate from the immutable rest data. A bad guide never partially updates the mesh.
    fn evaluate(&self, guides: &[[DVec3; N]], root: DQuat) -> Option<Vec<Vertex>> {
        if guides.len() != self.rest.len() || guides.is_empty() || !root.is_normalized() {
            return None;
        }
        let stride = self.bindings.len() / guides.len();
        let mut output = Vec::with_capacity(self.bindings.len());
        for (lock, guide) in guides.iter().enumerate() {
            let turns = Self::rotations(&self.rest[lock], guide, root)?;
            for b in &self.bindings[lock * stride..(lock + 1) * stride] {
                let i = b.segment;
                let q = turns[i].slerp(turns[i + 1], b.weight);
                output.push(Vertex {
                    position: guide[i].lerp(guide[i + 1], b.weight) + q * b.local.position,
                    normal: q * b.local.normal,
                    tangent: q * b.local.tangent,
                });
            }
        }
        Some(output)
    }

    pub(super) fn deform(&self, mesh: &mut Mesh, guides: &[[DVec3; N]], root: DQuat) -> Option<()> {
        let out = self.evaluate(guides, root)?;
        write_vertices(mesh, self.first, &out)
    }
}

fn write_vertices(mesh: &mut Mesh, first: usize, out: &[Vertex]) -> Option<()> {
    let range = first..first + out.len();
    let Float32x3(p) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    for (dst, v) in p.get_mut(range.clone())?.iter_mut().zip(out) {
        *dst = (v.position * SCALE).as_vec3().to_array();
    }
    let Float32x3(n) = mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)? else {
        return None;
    };
    for (dst, v) in n.get_mut(range.clone())?.iter_mut().zip(out) {
        *dst = v.normal.as_vec3().to_array();
    }
    let Float32x4(t) = mesh.attribute_mut(Mesh::ATTRIBUTE_TANGENT)? else {
        return None;
    };
    for (dst, v) in t.get_mut(range)?.iter_mut().zip(out) {
        dst[..3].copy_from_slice(&v.tangent.as_vec3().to_array());
    }
    Some(())
}

#[cfg(test)]
mod contact;
mod curls;
pub(super) mod dynamics;
mod fringe;
#[cfg(test)]
mod tests;
