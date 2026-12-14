//! Independent first-substep objective gradient; no solver-prepared data or GPU forces.

use bevy::math::{DVec3, Vec3};

use super::{Fixture, potential::DT};

/// Accumulate dE/dx in one pass over triangles. Positions may be 3D, even
/// though the rest grid is planar. Hard-pin reaction forces are discarded below.
fn gradient(grid: &Fixture, points: &[Vec3]) -> Vec<DVec3> {
    let inertia = f64::from(grid.particle_mass) / (DT * DT);
    let mut grad: Vec<_> = points
        .iter()
        .zip(&grid.rest)
        .map(|(p, r)| inertia * (p.as_dvec3() - r.as_dvec3()))
        .collect();
    let mu = f64::from(grid.material.shear);
    let lambda = f64::from(grid.material.area) + mu;
    for &triangle in &grid.triangles {
        let [a, b, c] = triangle.map(|i| i as usize);
        let [ra, rb, rc] = [a, b, c].map(|i| grid.rest[i].as_dvec3());
        let [pa, pb, pc] = [a, b, c].map(|i| points[i].as_dvec3());
        let (r1, r2) = (rb - ra, rc - ra);
        let (e1, e2) = (pb - pa, pc - pa);
        let rest_double_area = r1.cross(r2).length();
        let area_vector = e1.cross(e2) / rest_double_area;
        let j = (area_vector.length_squared() + 1e-20).sqrt();
        let n = area_vector / j;

        // W = mu/2 (I1-2) - mu (J-1) + lambda/2 (J-1)^2 per unit rest area.
        // I1 = tr(G_rest^-1 G_current), where G is the 2x2 edge Gram matrix.
        // Multiplying its edge derivatives by the rest area cancels one factor
        // of double area in det(G_rest). J is current/rest double area.
        let shear_scale = 0.5 * mu / rest_double_area;
        let area_scale = 0.5 * (lambda * (j - 1.0) - mu);
        let off_diagonal = r1.dot(r2);
        let gb =
            shear_scale * (r2.length_squared() * e1 - off_diagonal * e2) + area_scale * e2.cross(n);
        let gc =
            shear_scale * (r1.length_squared() * e2 - off_diagonal * e1) + area_scale * n.cross(e1);
        grad[a] -= gb + gc;
        grad[b] += gb;
        grad[c] += gc;
    }
    grad
}

pub(super) fn residual(grid: &Fixture, points: &[Vec3]) -> f64 {
    // The full pinned top row is contiguous at the beginning of this mesh.
    let g = gradient(grid, points);
    let free = &g[grid.pins.len()..];
    (free.iter().map(|v| v.length_squared()).sum::<f64>() / free.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Scalar energy using the two orthogonal rest legs (not Gram matrices).
    fn energy(grid: &Fixture, points: &[DVec3]) -> f64 {
        let mut sum = 0.0;
        for i in grid.pins.len()..points.len() {
            sum += 0.5 * f64::from(grid.particle_mass) / DT.powi(2)
                * points[i].distance_squared(grid.rest[i].as_dvec3());
        }
        let mu = f64::from(grid.material.shear);
        let lambda = f64::from(grid.material.area) + mu;
        for (face, &tri) in grid.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|i| i as usize);
            // Right angles occur at a and d, respectively, of (a,b,c), (c,b,d).
            let (origin, t, s) = if face % 2 == 0 { (a, b, c) } else { (c, a, b) };
            let r = grid.rest[origin].as_dvec3();
            let ht = grid.rest[t].as_dvec3().distance(r);
            let hs = grid.rest[s].as_dvec3().distance(r);
            let u = (points[t] - points[origin]) / ht;
            let v = (points[s] - points[origin]) / hs;
            let dj = u.cross(v).length() - 1.0;
            sum += 0.5
                * ht
                * hs
                * (0.5 * mu * (u.length_squared() + v.length_squared() - 2.0) - mu * dj
                    + 0.5 * lambda * dj.powi(2));
        }
        sum
    }

    #[test]
    fn all_free_gradient_components_match_energy_differences() {
        let grid = Fixture::grid(3);
        for z in [0.0, 0.03] {
            let mut points = grid.initial.clone();
            points[6] += Vec3::new(-0.04, 0.07, z);
            points[15] += Vec3::new(0.01, -0.03, -z);
            let g = gradient(&grid, &points);
            let mut x: Vec<_> = points.iter().map(|p| p.as_dvec3()).collect();
            for i in grid.pins.len()..x.len() {
                for axis in 0..3 {
                    let p = x[i];
                    let h = 1e-6;
                    x[i][axis] = p[axis] + h;
                    let plus = energy(&grid, &x);
                    x[i][axis] = p[axis] - h;
                    let minus = energy(&grid, &x);
                    x[i] = p;
                    let fd = (plus - minus) / (2.0 * h);
                    assert!(
                        (g[i][axis] - fd).abs() < 1e-7,
                        "vertex {i}, axis {axis}: {} vs {fd}",
                        g[i][axis]
                    );
                }
            }
        }
    }
}
