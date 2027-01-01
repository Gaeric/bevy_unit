//! H3. The curl atlas contains two 91-ring tubes and eight ribbons per side.
//! Keep the helix and ribbon detail as offsets from a slow-moving backbone.
use super::{Binding, DVec3, Float32x2, Float32x4, Mesh, SCALE, Tail, Vertex};

pub(super) const NODES: usize = 7;
pub(super) const RINGS: usize = 91;
const WIDTH: usize = 9;
const SAMPLES: usize = 76;
const STARTS: [usize; 8] = [0, 0, 16, 16, 50, 50, 50, 50];
pub(super) const STRIDE: usize = WIDTH * RINGS + 2 * 376;

// realtime_locks.curls: ribbons use the original groom's parameter, NOT the
// resampled tube's ring count. Their atlas V restarts at zero for each cut.
fn parameters() -> impl Iterator<Item = f64> {
    let rings = (0..RINGS).flat_map(|i| [i as f64 / (RINGS - 1) as f64; WIDTH]);
    let wisps = STARTS
        .into_iter()
        .flat_map(|start| (start..SAMPLES).flat_map(|i| [i as f64 / (SAMPLES - 1) as f64; 2]));
    rings.chain(wisps)
}

pub(super) fn bind<const N: usize>(mesh: &Mesh) -> Option<Tail<N>> {
    if N != NODES && N != RINGS {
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
    let curl = |p: &[f32; 2]| p[0] >= 0.75 && (0.5..0.875).contains(&p[1]);
    let first = uv.iter().position(curl)?;
    let end = first + 2 * STRIDE;
    if !uv.get(first..end)?.iter().all(curl) || uv[end..].iter().any(curl) {
        return None;
    }
    let mut rest = Vec::with_capacity(2);
    let mut bindings = Vec::with_capacity(2 * STRIDE);
    let point = |p: [f32; 3]| DVec3::from_array(p.map(f64::from)) / SCALE;
    for base in [first, first + STRIDE] {
        let mut centers = [DVec3::ZERO; RINGS];
        for (i, c) in centers.iter_mut().enumerate() {
            let row = base + i * WIDTH;
            let ring = pos.get(row..row + WIDTH)?;
            if ring[0] != ring[WIDTH - 1] {
                return None;
            }
            *c = ring[..WIDTH - 1].iter().copied().map(point).sum::<DVec3>() / (WIDTH - 1) as f64;
        }
        let guide = std::array::from_fn(|i| {
            if N == RINGS {
                centers[i] // full centerline control
            } else {
                centers[0].lerp(centers[RINGS - 1], i as f64 / (N - 1) as f64)
            }
        });
        for (j, t) in parameters().enumerate() {
            let id = base + j;
            let u = t * (N - 1) as f64;
            let i = (u as usize).min(N - 2);
            let weight = u - i as f64;
            let center = guide[i].lerp(guide[i + 1], weight);
            let [x, y, z, _] = *tangents.get(id)?;
            bindings.push(Binding {
                segment: i,
                weight,
                local: Vertex {
                    position: point(*pos.get(id)?) - center,
                    normal: DVec3::from_array(normals.get(id)?.map(f64::from)),
                    tangent: DVec3::new(x.into(), y.into(), z.into()),
                },
            });
        }
        rest.push(guide);
    }
    (bindings.len() == end - first).then_some(Tail {
        first,
        rest,
        bindings,
    })
}
