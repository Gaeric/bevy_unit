//! CPU models for later validation; these tests do not execute or validate WESL.

use glam::{DVec3, Vec3};

use super::{LANES, PreparedSelfCollision};
use crate::{components::ClothSelfCollision, solver::layout::Particle};

#[derive(Clone, Copy)]
struct Point {
    current: Vec3,
    rest: Vec3,
    inv_mass: f32,
}

fn cell(position: Vec3, diameter: f32) -> Option<[i32; 3]> {
    let scaled = position / (2.0 * diameter);
    (scaled.is_finite() && scaled.abs().max_element() <= 4_194_304.0)
        .then(|| scaled.floor().as_ivec3().to_array())
}

fn bucket([x, y, z]: [i32; 3], buckets: usize) -> usize {
    let bits = (x as u32).wrapping_mul(92837111)
        ^ (y as u32).wrapping_mul(689287499)
        ^ (z as u32).wrapping_mul(283923481);
    bits as usize % buckets
}

fn block_prefix(counts: &[usize]) -> Vec<usize> {
    let mut prefix = Vec::with_capacity(counts.len());
    let mut totals = Vec::new();
    for block in counts.chunks(LANES as usize) {
        let mut count = 0;
        for item in block {
            prefix.push(count);
            count += item;
        }
        totals.push(count);
    }
    if totals.len() > 1 {
        let block_offsets = block_prefix(&totals);
        for (i, value) in prefix.iter_mut().enumerate() {
            *value += block_offsets[i / LANES as usize];
        }
    }
    prefix
}

fn ratio_squared(delta: Vec3, diameter: f32) -> f32 {
    if !delta.is_finite() || delta.abs().max_element() > diameter {
        return 2.0;
    }
    (delta / diameter).length_squared()
}

#[derive(Debug, PartialEq, Eq)]
struct Candidates {
    rows: Vec<Vec<usize>>,
    max_required: usize,
    overflow_rows: usize,
    invalid_particles: usize,
}

fn hash_candidates(points: &[Point], diameter: f32, buckets: usize, capacity: usize) -> Candidates {
    hash_with_radius(points, diameter, diameter, buckets, capacity).0
}

fn hash_with_radius(
    points: &[Point], diameter: f32, radius: f32, buckets: usize, capacity: usize,
) -> (Candidates, Vec<bool>) {
    let cells: Vec<_> = points.iter().map(|p| cell(p.current, diameter)).collect();
    let mut counts = vec![0; buckets];
    for &key in cells.iter().flatten() {
        counts[bucket(key, buckets)] += 1;
    }
    let offsets = block_prefix(&counts);
    let mut cursors = offsets.clone();
    let mut ids = vec![usize::MAX; points.len()];
    // Deliberately reverse the scatter order relative to the reference search.
    for (i, key) in cells.iter().enumerate().rev() {
        let Some(key) = key else { continue; };
        let index = bucket(*key, buckets);
        ids[cursors[index]] = i;
        cursors[index] += 1;
    }
    let mut out = Candidates {
        rows: vec![Vec::new(); points.len()],
        max_required: 0,
        overflow_rows: 0,
        invalid_particles: cells.iter().filter(|key| key.is_none()).count(),
    };
    let mut complete: Vec<_> = cells.iter().map(Option::is_some).collect();
    for (i, key) in cells.iter().enumerate() {
        let Some([x, y, z]) = *key else { continue; };
        let mut required = 0;
        let row = &mut out.rows[i];
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let target = [x + dx, y + dy, z + dz];
                    let k = bucket(target, buckets);
                    for &j in &ids[offsets[k]..offsets[k] + counts[k]] {
                        if i == j || cells[j] != Some(target)
                            || (points[i].inv_mass == 0.0 && points[j].inv_mass == 0.0)
                            || ratio_squared(points[i].current - points[j].current, radius) >= 1.0
                            || ratio_squared(points[i].rest - points[j].rest, diameter) <= 1.0
                        {
                            continue;
                        }
                        required += 1;
                        let index = row.binary_search(&j).expect_err("true-cell filtering prevents duplicates");
                        if index < capacity {
                            row.insert(index, j);
                            if row.len() > capacity { row.pop(); }
                        }
                    }
                }
            }
        }
        complete[i] = required <= capacity;
        out.max_required = out.max_required.max(required);
        out.overflow_rows += (required > capacity) as usize;
    }
    (out, complete)
}

fn brute_force(points: &[Point], diameter: f64, capacity: usize) -> Candidates {
    let valid = |p: Point| {
        p.current.to_array().iter().all(|&x| {
            (f64::from(x) / (2.0 * diameter)).abs() <= 4_194_304.0
        })
    };
    let mut out = Candidates {
        rows: vec![Vec::new(); points.len()],
        max_required: 0,
        overflow_rows: 0,
        invalid_particles: points.iter().filter(|&&p| !valid(p)).count(),
    };
    for (i, a) in points.iter().copied().enumerate().filter(|&(_, p)| valid(p)) {
        for (j, b) in points.iter().copied().enumerate().skip(i + 1).filter(|&(_, p)| valid(p)) {
            if a.inv_mass == 0.0 && b.inv_mass == 0.0 { continue; }
            if a.current.as_dvec3().distance(b.current.as_dvec3()) < diameter
                && a.rest.as_dvec3().distance(b.rest.as_dvec3()) > diameter
            {
                out.rows[i].push(j);
                out.rows[j].push(i);
            }
        }
    }
    for row in &mut out.rows {
        out.max_required = out.max_required.max(row.len());
        out.overflow_rows += (row.len() > capacity) as usize;
        row.truncate(capacity);
    }
    out
}

fn point(x: f32, rest_x: f32, inv_mass: f32) -> Point {
    Point { current: Vec3::new(x, 0.0, 0.0), rest: Vec3::new(rest_x, 0.0, 0.0), inv_mass }
}

#[test]
fn counting_hash_matches_brute_force_with_aliases_and_overflow() {
    let points = [
        point(-0.125, 0.0, 0.0),
        point(0.125, 2.0, 1.0),
        point(0.0, 1.0, 0.0), // Excluded at exactly one diameter at rest.
        point(0.0, 6.0, 2.0), // Coincident with ID 2 now, not at rest.
        point(1.125, 4.0, 1.0), // Exactly one diameter from ID 1 now.
        point(100.0, 5.0, 1.0), // Distant true cell, aliased when there is one bucket.
        point(f32::NAN, 8.0, 1.0),
        point(10_000_000.0, 9.0, 1.0),
    ];
    for buckets in [1, 2, 7, 65, 4097] {
        for capacity in [1, 2, 7] {
            assert_eq!(hash_candidates(&points, 1.0, buckets, capacity), brute_force(&points, 1.0, capacity));
        }
    }
}

#[test]
fn vbd_wide_rows_reconstruct_legacy_counts_and_ids_before_gather() {
    let points = [
        point(1.125, 0.0, 1.0), // Low-ID slack-only neighbor of 1.
        point(0.0, 2.0, 1.0),
        point(-0.875, 4.0, 1.0), // Actual neighbor of 1, displaced at capacity 1.
        point(1.0, 2.5, 1.0), // Rest-excluded from 1, despite the wide search.
        point(f32::NAN, 8.0, 1.0),
        point(1.0, 12.0, 1.0), // Exactly at the response boundary for 1.
    ];
    for cap in [1, 2, 3, 5] {
        let (wide, complete) = hash_with_radius(&points, 1.0, 1.25, 1, cap);
        let exact = hash_candidates(&points, 1.0, 1, cap);
        assert!(!complete[4]);
        assert_eq!(complete[1], cap >= 3);
        if cap == 1 {
            assert_eq!(wide.rows[1], [0]);
            assert_eq!(exact.rows[1], [2]);
        }
        let active: Vec<Vec<_>> = wide.rows.iter().enumerate().map(|(i, row)| {
            if !complete[i] { return exact.rows[i].clone(); }
            row.iter().copied().filter(|&j| {
                ratio_squared(points[i].current - points[j].current, 1.0) < 1.0
            }).collect()
        }).collect();
        assert_eq!(active, brute_force(&points, 1.0, cap).rows);
    }
}

// Model the GPU snapshot (xyz, complete). Failed checks rebuild the whole
// hash, not just the failing row: even a moving pin can enter another row.
fn reusable(points: &[Point], built: &[(Vec3, bool)], diameter: f32) -> bool {
    built.len() == points.len() && (1e-30..=1e30).contains(&diameter)
        && points.iter().zip(built).all(|(p, &(position, complete))| {
            complete && cell(p.current, diameter).is_some()
                && ratio_squared(p.current - position, diameter) < 1.0 / 256.0
        })
}

#[test]
fn reuse_requires_complete_build_and_bounds_drift_from_build_including_pins() {
    let mut points = [point(0.0, 0.0, 0.0), point(1.03125, 2.0, 1.0)];
    assert!(!reusable(&points, &[(Vec3::ZERO, false); 2], 1.0)); // cold GPU buffer
    let (wide, complete) = hash_with_radius(&points, 1.0, 1.25, 2, 1);
    let built: Vec<_> = points.iter().zip(complete).map(|(p, ok)| (p.current, ok)).collect();
    assert_eq!(wide.rows[1], [0]); // exactly full but complete
    assert!(brute_force(&points, 1.0, 1).rows[1].is_empty());
    points[0].current.x = 0.046875;
    assert!(reusable(&points, &built, 1.0));
    assert_eq!(brute_force(&points, 1.0, 1).rows[1], [0]); // must filter again
    points[0].current.x = 0.0625; // tiny last step, at the limit from build
    assert!(!reusable(&points, &built, 1.0));
}

#[test]
fn wide_overflow_and_invalid_particles_prevent_reuse_until_a_clean_build() {
    let mut points = [point(0.0, 0.0, 1.0), point(1.125, 2.0, 1.0), point(-0.9, 4.0, 1.0)];
    let snapshot = |points: &[Point]| {
        let (_, complete) = hash_with_radius(points, 1.0, 1.25, 3, 1);
        points.iter().zip(complete).map(|(p, ok)| (p.current, ok)).collect::<Vec<_>>()
    };
    assert!(!reusable(&points, &snapshot(&points), 1.0)); // only the wide row overflowed
    points[0].current.x = 8_388_608.0; // last valid cell
    let built = snapshot(&points);
    assert!(reusable(&points, &built, 1.0));
    for invalid in [8_388_609.0, f32::NAN, f32::INFINITY] {
        points[0].current.x = invalid;
        assert!(!reusable(&points, &built, 1.0));
        let invalid_build = snapshot(&points);
        points[0].current.x = 8_388_608.0;
        assert!(!reusable(&points, &invalid_build, 1.0));
    }
}

#[test]
fn folded_layers_make_contacts_but_raw_rest_splits_do_not() {
    let points = [
        Point { current: Vec3::ZERO, rest: Vec3::ZERO, inv_mass: 0.0 },
        Point { current: Vec3::ZERO, rest: Vec3::ZERO, inv_mass: 1.0 },
        Point { current: Vec3::Z * 0.25, rest: Vec3::X * 3.0, inv_mass: 1.0 },
        Point { current: Vec3::Z * 0.25 + Vec3::Y * 3.0, rest: Vec3::Y * 3.0, inv_mass: 1.0 },
    ];
    let candidates = hash_candidates(&points, 1.0, 1, 3);
    assert_eq!(candidates, brute_force(&points, 1.0, 3));
    assert_eq!(candidates.rows, [vec![2], vec![2], vec![0, 1], vec![]]);
}

#[test]
fn hierarchical_scan_matches_prefix_with_partial_blocks() {
    for length in [1, 63, 64, 65, 4096, 4097] {
        let counts: Vec<_> = (0..length).map(|i| (i * 13) % 7).collect();
        let mut expected = 0;
        for (prefix, count) in block_prefix(&counts).into_iter().zip(counts) {
            assert_eq!(prefix, expected);
            expected += count;
        }
    }
}

// Independent once-per-pair scatter oracle for the snapshot correction contract.
fn corrections(points: &[Point], previous: &[DVec3], rows: &[Vec<usize>], friction: f64) -> Vec<DVec3> {
    let mut result = vec![DVec3::ZERO; points.len()];
    for (i, row) in rows.iter().enumerate() {
        for &j in row.iter().filter(|&&j| j > i && rows[j].contains(&i)) {
            let a = points[i];
            let b = points[j];
            let delta = a.current.as_dvec3() - b.current.as_dvec3();
            let normal = delta.try_normalize().unwrap_or_else(|| {
                (a.rest.as_dvec3() - b.rest.as_dvec3()).normalize()
            });
            let depth = 1.0 - delta.length();
            let motion = delta - (previous[i] - previous[j]);
            let tangent = motion - normal * motion.dot(normal);
            let relative = normal * depth - tangent.clamp_length_max(friction * depth);
            let weights = f64::from(a.inv_mass) + f64::from(b.inv_mass);
            let pair_degree = rows[i].len().max(rows[j].len()) as f64;
            result[i] += relative * (f64::from(a.inv_mass) / weights / pair_degree);
            result[j] -= relative * (f64::from(b.inv_mass) / weights / pair_degree);
        }
    }
    result
}

#[test]
fn reciprocity_skips_dropped_pairs_and_fixed_endpoint_stays_fixed() {
    let points = [point(0.0, 0.0, 0.0), point(0.0, 2.0, 1.0), point(0.0, 4.0, 2.0)];
    let candidates = hash_candidates(&points, 1.0, 1, 1);
    assert_eq!(candidates.rows, [vec![1], vec![0], vec![0]]);
    assert_eq!(candidates.overflow_rows, 3);
    assert_eq!(corrections(&points, &[DVec3::ZERO; 3], &candidates.rows, 0.0),
        [DVec3::ZERO, DVec3::X, DVec3::ZERO]);
}

#[test]
fn crowded_pairs_use_the_same_damping_at_both_ends() {
    let points = [point(0.0, 0.0, 1.0), point(0.75, 2.0, 1.0), point(-0.75, 4.0, 1.0)];
    let candidates = hash_candidates(&points, 1.0, 2, 2);
    assert_eq!(candidates.rows, [vec![1, 2], vec![0], vec![0]]);
    assert_eq!(corrections(&points, &[DVec3::ZERO; 3], &candidates.rows, 0.0),
        [DVec3::ZERO, DVec3::X * 0.0625, -DVec3::X * 0.0625]);
}

#[test]
fn pair_relative_friction_is_capped_before_inverse_mass_split() {
    let points = [point(0.5, 0.0, 1.0), point(0.0, 2.0, 3.0)];
    let cached = hash_candidates(&points, 1.0, 1, 1);
    let result = corrections(&points, &[DVec3::new(0.5, -2.0, 0.0), DVec3::ZERO], &cached.rows, 0.5);
    assert_eq!(result[0] - result[1], DVec3::new(0.5, -0.25, 0.0));
    assert_eq!(result[0] * 3.0, -result[1]);
}

#[test]
fn preparation_keeps_raw_rest_positions_and_bounds_candidate_indices() {
    let particles = [Particle { position: [2.0, 3.0, 4.0], inv_mass: 1.0 }; 2];
    let config = ClothSelfCollision { diameter: 0.125, friction: 0.5, neighbor_capacity: u32::MAX };
    let prepared = PreparedSelfCollision::new(config, &particles, false)
        .expect("capacity clamps to the number of other particles");
    let vbd = PreparedSelfCollision::new(config, &particles, true).expect("valid VBD settings");
    assert_eq!(prepared.params.search_radius, config.diameter);
    assert_eq!(vbd.params.search_radius, 1.25 * config.diameter);
    assert_eq!(vbd.params.cell_width, prepared.params.cell_width);
    assert_eq!(prepared.params.capacity, 1);
    assert_eq!(prepared.candidate_words, 4);
    assert_eq!(prepared.rest_positions, [[2.0, 3.0, 4.0, 0.0]; 2]);
    assert!(PreparedSelfCollision::new(ClothSelfCollision {
        diameter: 0.125, friction: 0.5, neighbor_capacity: 0,
    }, &particles, false).is_err());
}
