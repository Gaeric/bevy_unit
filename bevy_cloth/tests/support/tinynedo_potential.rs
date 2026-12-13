//! Independent f64 scalar potential for this two-triangle fixture, in SI units.

use bevy::math::{DVec3, Vec3};

pub const SIDE: f32 = 1.0 / 16.0;
pub const REST: [Vec3; 4] = [
    Vec3::ZERO,
    Vec3::new(SIDE, 0.0, 0.0),
    Vec3::new(0.0, -SIDE, 0.0),
    Vec3::new(SIDE, -SIDE, 0.0),
];
pub const TRIANGLES: [[u32; 3]; 2] = [[0, 2, 1], [3, 1, 2]];
pub const SHEAR: f32 = 16.0;
pub const AREA: f32 = 16.0;
pub const BEND: f32 = 0.125;
pub const MASS: f32 = 1.0 / 256.0;
pub const DT: f64 = 1.0 / 64.0;

/// First-substep positions only: zero initial velocity, fixed world-space pins 0 and 1.
fn energy(x: &[DVec3; 4], gravity: DVec3) -> f64 {
    let side = f64::from(SIDE);
    let rest_area = 0.5 * side * side;
    let mu = f64::from(SHEAR);
    let lambda = f64::from(AREA) + mu;
    let mut total = 0.0;
    for i in [2, 3] {
        let target = REST[i].as_dvec3() + DT * DT * gravity;
        total += 0.5 * f64::from(MASS) / (DT * DT) * x[i].distance_squared(target);
    }
    let mut normals = [DVec3::ZERO; 2];
    for (face, [a, b, c]) in TRIANGLES
        .map(|tri| tri.map(|i| i as usize))
        .into_iter()
        .enumerate()
    {
        // Each rest triangle has perpendicular legs of length SIDE at its first vertex.
        let u = (x[b] - x[a]) / side;
        let v = (x[c] - x[a]) / side;
        normals[face] = u.cross(v);
        let area_change = normals[face].length() - 1.0;
        let i1 = u.length_squared() + v.length_squared();
        total += rest_area
            * (0.5 * mu * (i1 - 2.0) - mu * area_change + 0.5 * lambda * area_change.powi(2));
    }
    // Rest is flat. Squaring the unsigned angle gives the same energy as squaring
    // the wrapped signed dihedral, independent of which way the edge is traversed.
    let theta = normals[0]
        .cross(normals[1])
        .length()
        .atan2(normals[0].dot(normals[1]));
    total + 0.5 * f64::from(BEND) * side * 2.0_f64.sqrt() * theta.powi(2)
}

pub fn gradient(x: [Vec3; 4], gravity: Vec3) -> [DVec3; 2] {
    const EPS: f64 = 1e-7; // meters; small relative to the edge, evaluated in f64
    let x = x.map(|p| p.as_dvec3());
    [2, 3].map(|i| {
        let mut g = DVec3::ZERO;
        for axis in 0..3 {
            let (mut plus, mut minus) = (x, x);
            plus[i][axis] += EPS;
            minus[i][axis] -= EPS;
            g[axis] = (energy(&plus, gravity.as_dvec3()) - energy(&minus, gravity.as_dvec3()))
                / (2.0 * EPS);
        }
        g
    })
}

/// RMS of the Euclidean force norm per free particle (not RMS per coordinate).
pub fn residual(x: [Vec3; 4], gravity: Vec3) -> f64 {
    let [a, b] = gradient(x, gravity);
    (0.5 * (a.length_squared() + b.length_squared())).sqrt()
}
