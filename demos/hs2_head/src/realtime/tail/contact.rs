//! X1 offline surface oracle, independent of the guide solver and collision proxies.
use super::*;
use crate::realtime::{decode, read_asset};
use std::{env, fs, io::Write, path::PathBuf};

type Tri = [DVec3; 3];

fn edges([a, b, c]: Tri) -> [(DVec3, DVec3); 3] {
    [(a, b), (b, c), (c, a)]
}

fn inside(p: DVec3, tri: Tri, n: DVec3) -> bool {
    edges(tri)
        .iter()
        .all(|&(a, b)| (b - a).cross(p - a).dot(n) >= 0.0)
}

// Interior face features. Edge/edge below covers projections outside the face,
// parallel edges, degenerate triangles and coplanar crossings.
fn face_distance2(a: Tri, b: Tri, mut best: f64) -> f64 {
    let Some(n) = (b[1] - b[0]).cross(b[2] - b[0]).try_normalize() else {
        return best;
    };
    let h = a.map(|p| n.dot(p - b[0]));
    for i in 0..3 {
        let j = (i + 1) % 3;
        if h[i] * h[j] < 0.0 && inside(a[i].lerp(a[j], h[i] / (h[i] - h[j])), b, n) {
            return 0.0;
        }
        if h[i] * h[i] < best && inside(a[i], b, n) {
            best = h[i] * h[i];
        }
    }
    best
}

fn edge_distance2((p, q): (DVec3, DVec3), (a, b): (DVec3, DVec3)) -> f64 {
    let (u, v, r) = (q - p, b - a, p - a);
    let (uu, vv, uv) = (u.dot(u), v.dot(v), u.dot(v));
    let (ru, rv) = (r.dot(u), r.dot(v));
    let det = u.cross(v).length_squared();
    let mut s = if det > 0.0 {
        ((uv * rv - vv * ru) / det).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let t = if vv > 0.0 {
        ((rv + uv * s) / vv).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if uu > 0.0 {
        s = ((uv * t - ru) / uu).clamp(0.0, 1.0);
    }
    (r + u * s - v * t).length_squared()
}

fn distance2(a: Tri, b: Tri) -> f64 {
    let mut best = face_distance2(b, a, face_distance2(a, b, f64::INFINITY));
    if best > 0.0 {
        for e in edges(a) {
            for f in edges(b) {
                best = best.min(edge_distance2(e, f));
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Bounds(DVec3, DVec3);

impl Bounds {
    fn of([a, b, c]: Tri) -> Self {
        Self(a.min(b).min(c), a.max(b).max(c))
    }

    fn gap2(self, other: Self) -> f64 {
        (self.0 - other.1)
            .max(other.0 - self.1)
            .max(DVec3::ZERO)
            .length_squared()
    }
}

struct Surface {
    bounds: Bounds,
    children: Option<Box<[Surface; 2]>>,
    faces: Vec<(usize, Tri)>,
}

#[derive(Default)]
struct Stats {
    nearest: Option<(f64, usize, usize)>,
    contacts: usize,
}

// Count touching or crossing triangle pairs to a nanometre, not penetration depths.
const EPS2: f64 = 1e-18;

impl Surface {
    fn build(faces: &mut [(usize, Tri)]) -> Self {
        let mut bounds = Bounds::of(faces[0].1);
        for &(_, tri) in faces.iter() {
            let b = Bounds::of(tri);
            bounds = Bounds(bounds.0.min(b.0), bounds.1.max(b.1));
        }
        if faces.len() <= 4 {
            return Self {
                bounds,
                children: None,
                faces: faces.to_vec(),
            };
        }
        let axis = (bounds.1 - bounds.0).max_position();
        let key = |t: Tri| t[0][axis] + t[1][axis] + t[2][axis];
        let mid = faces.len() / 2;
        faces.select_nth_unstable_by(mid, |a, b| key(a.1).total_cmp(&key(b.1)));
        let (a, b) = faces.split_at_mut(mid);
        Self {
            bounds,
            children: Some(Box::new([Self::build(a), Self::build(b)])),
            faces: Vec::new(),
        }
    }

    fn scan(&self, id: usize, tri: Tri, bounds: Bounds, stats: &mut Stats) {
        let limit = |s: &Stats| s.nearest.map_or(f64::INFINITY, |v| v.0.max(EPS2));
        if bounds.gap2(self.bounds) > limit(stats) {
            return;
        }
        if let Some(pair) = &self.children {
            let first = usize::from(bounds.gap2(pair[1].bounds) < bounds.gap2(pair[0].bounds));
            for i in [first, 1 - first] {
                pair[i].scan(id, tri, bounds, stats);
            }
        } else {
            for &(body_id, face) in &self.faces {
                if bounds.gap2(Bounds::of(face)) > limit(stats) {
                    continue;
                }
                let d = distance2(tri, face);
                assert!(d.is_finite());
                stats.contacts += usize::from(d <= EPS2);
                if stats.nearest.is_none_or(|v| d < v.0) {
                    stats.nearest = Some((d, id, body_id));
                }
            }
        }
    }
}

#[test]
fn analytic_contacts() {
    let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
    let b = [
        DVec3::new(0.25, 0.25, -1.0),
        DVec3::new(0.25, 0.25, 1.0),
        DVec3::new(0.3, 0.25, 1.0),
    ];
    assert_eq!(distance2(a, b), 0.0);
    assert_eq!(distance2(b, a), 0.0);
    assert_eq!(distance2(a, a.map(|p| p + DVec3::Z * 0.5)), 0.25);
    let x = (-DVec3::X, DVec3::X);
    let y = (-DVec3::Y, DVec3::Y);
    assert_eq!(edge_distance2(x, y), 0.0);
    assert_eq!(edge_distance2(x, (y.0 + DVec3::Z, y.1 + DVec3::Z)), 1.0);
    let mut faces = [(0, a), (1, b), (2, a), (3, b), (4, a), (5, b)];
    let tree = Surface::build(&mut faces);
    for offset in [0.0, 0.02, 1.25, 2.5] {
        let tri = a.map(|p| p + DVec3::Z * offset);
        let mut stats = Stats::default();
        tree.scan(0, tri, Bounds::of(tri), &mut stats);
        let all = faces.map(|(_, f)| distance2(tri, f));
        assert_eq!(stats.contacts, all.iter().filter(|&&d| d <= EPS2).count());
        assert_eq!(
            stats.nearest.unwrap().0,
            all.into_iter().fold(f64::INFINITY, f64::min)
        );
    }
}

fn load(dir: &std::path::Path, name: &str) -> Surface {
    let bytes = fs::read(dir.join(format!("{name}.bin"))).unwrap();
    assert_eq!(bytes.len() % 72, 0);
    let mut faces: Vec<_> = bytes
        .chunks_exact(72)
        .enumerate()
        .map(|(i, row)| {
            let mut values = row
                .chunks_exact(8)
                .map(|x| f64::from_le_bytes(x.try_into().unwrap()));
            let tri = std::array::from_fn(|_| {
                DVec3::from_array(std::array::from_fn(|_| values.next().unwrap()))
            });
            (i, tri)
        })
        .collect();
    // Negative control on an actual body face: pierce its centroid along the normal.
    let [a, b, c] = faces[0].1;
    let center = (a + b + c) / 3.0;
    let offset = (b - a).cross(c - a).normalize() * 0.002;
    let probe = [center - offset, center + offset, b + offset];
    let tree = Surface::build(&mut faces);
    let mut stats = Stats::default();
    tree.scan(0, probe, Bounds::of(probe), &mut stats);
    assert!(stats.contacts > 0, "missed {name} crossing");
    tree
}

#[cfg(test)]
mod curl_probe;
mod fringe_probe;
mod smooth_probe;

#[test]
#[ignore = "use tools/verify_contact.py to prepare head and torso triangles"]
fn measure_turn() {
    let dir = PathBuf::from(env::var_os("HS2_CONTACT_DIR").unwrap());
    let surfaces = ["head", "torso"].map(|name| (name, load(&dir, name)));
    let mut log = fs::File::create(dir.join("guides.csv")).unwrap();
    writeln!(log, "{}", dynamics::capsule::HEADER).unwrap();
    for (case, file) in [("turn", "ticks.csv"), ("off", "off.csv"), ("on", "on.csv")] {
        let mut output = fs::File::create(dir.join(file)).unwrap();
        writeln!(
            output,
            "tick,part,gap_m,contacts,hair_face,body_face,lock,kind,motion_m"
        )
        .unwrap();
        measure(case, &surfaces, &mut output, &mut log);
    }
}

fn measure(
    case: &str,
    surfaces: &[(&str, Surface)],
    output: &mut impl Write,
    log: &mut impl Write,
) {
    let (mut mesh, _) = decode(&read_asset()).unwrap();
    let first = Tail::<16>::bind(&mesh).unwrap().first;
    let mut turn = dynamics::Turn::bind(&mesh, false).unwrap();
    let indices: Vec<_> = mesh.indices().unwrap().iter().collect();
    let faces: Vec<_> = indices
        .chunks_exact(3)
        .enumerate()
        .filter(|(_, t)| {
            t.iter()
                .all(|i| (first..first + STRIDE * LOCKS).contains(i))
        })
        .collect();
    assert_eq!(faces.len(), 4784);
    let rest = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()[first..first + LOCKS * STRIDE]
        .to_vec();
    let mut reference = dynamics::Turn::bind(&mesh, false).unwrap();
    let mut scratch = mesh.clone();
    for tick in 0..=120 {
        if case == "turn" {
            turn.seek(&mut mesh, tick).unwrap();
            reference.probe(&mut scratch, tick, "clear", log);
            reference.assert_same_guides(&turn);
            assert_eq!(
                scratch
                    .attribute(Mesh::ATTRIBUTE_POSITION)
                    .unwrap()
                    .as_float3(),
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
                    .unwrap()
                    .as_float3()
            );
        } else {
            turn.probe(&mut mesh, tick, case, log);
            if case == "off" {
                reference.seek(&mut scratch, tick).unwrap();
                turn.assert_same_guides(&reference);
            }
        }
        let p = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let motion = rest
            .iter()
            .zip(&p[first..])
            .map(|(a, b)| {
                DVec3::from_array(a.map(f64::from)).distance(DVec3::from_array(b.map(f64::from)))
            })
            .fold(0.0, f64::max)
            / SCALE;
        for (name, surface) in surfaces {
            // Inverse translation of query triangles keeps the GLB BVH immutable.
            let shift = if case != "turn" && *name == "torso" {
                dynamics::capsule::shift(f64::from(tick))
            } else {
                DVec3::ZERO
            };
            let mut stats = Stats::default();
            for &(i, t) in &faces {
                let tri = std::array::from_fn(|j| {
                    DVec3::from_array(p[t[j]].map(f64::from)) / SCALE - shift
                });
                surface.scan(i, tri, Bounds::of(tri), &mut stats);
            }
            let (gap2, hair, body) = stats.nearest.unwrap();
            let v = indices[3 * hair] - first;
            let kind = if v % STRIDE < TUBE { "tube" } else { "wisp" };
            writeln!(
                output,
                "{tick},{name},{},{},{hair},{body},{},{kind},{motion}",
                gap2.sqrt(),
                stats.contacts,
                v / STRIDE
            )
            .unwrap();
        }
    }
}
