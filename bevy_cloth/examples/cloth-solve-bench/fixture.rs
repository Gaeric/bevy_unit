//! Initial conditions for one zero-gravity substep with uniform free-particle mass.

use bevy::math::Vec3;
use bevy_cloth::{ClothVbdMaterial, FixedAttachment};

use super::potential;
#[path = "grid_residual.rs"]
mod grid_residual;

enum Oracle {
    Micro,
    Grid,
}

pub struct Fixture {
    pub rest: Vec<Vec3>,
    /// Mesh positions after applying hard pins, before the first substep.
    pub initial: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub pins: Vec<FixedAttachment>,
    pub particle_mass: f32,
    pub material: ClothVbdMaterial,
    oracle: Oracle,
}

/// Vertical square with the same winding as tools/generate_glb.py::cloth.
pub fn square_grid(resolution: u32, width: f64) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    assert!(
        (1..65535).contains(&resolution),
        "grid must fit u32 indices"
    );
    let side = resolution + 1;
    let mut rest = Vec::with_capacity((side * side) as usize);
    for row in 0..side {
        for column in 0..side {
            let u = f64::from(column) / f64::from(resolution);
            let v = f64::from(row) / f64::from(resolution);
            rest.push(Vec3::new(
                (width * (u - 0.5)) as f32,
                (-width * v) as f32,
                0.0,
            ));
        }
    }
    let mut triangles = Vec::with_capacity(2 * (resolution as usize).pow(2));
    for row in 0..resolution {
        for column in 0..resolution {
            let a = row * side + column;
            let (b, c, d) = (a + side, a + 1, a + side + 1);
            triangles.extend([[a, b, c], [c, b, d]]);
        }
    }
    (rest, triangles)
}

impl Fixture {
    pub fn micro() -> Self {
        let rest = potential::REST.to_vec();
        let mut initial = rest.clone();
        initial[0] += Vec3::new(0.004, 0.0, 0.008);
        let pins = (0..2)
            .map(|particle| FixedAttachment {
                particle,
                position: initial[particle as usize],
            })
            .collect();
        Self {
            rest,
            initial,
            triangles: potential::TRIANGLES.to_vec(),
            pins,
            particle_mass: potential::MASS,
            material: ClothVbdMaterial {
                shear: potential::SHEAR,
                area: potential::AREA,
                bend: potential::BEND,
                ..Default::default()
            },
            oracle: Oracle::Micro,
        }
    }

    pub fn grid(resolution: u32) -> Self {
        let (rest, triangles) = square_grid(resolution, 2.0);
        let side = resolution + 1;

        // Pull the full top row outward by h/8: a 12.5% extension of the first
        // strip, independent of resolution. All free particles start at rest.
        let offset = Vec3::Y * (0.25 / resolution as f32);
        let mut initial = rest.clone();
        let mut pins = Vec::with_capacity(side as usize);
        for particle in 0..side {
            let position = rest[particle as usize] + offset;
            initial[particle as usize] = position;
            pins.push(FixedAttachment { particle, position });
        }

        // In 2D each element stiffness scales as area/h², i.e. O(1).
        // Keep m/dt² = 16 N/m comparable to shear as h changes. This is a
        // conditioning benchmark, not refinement at fixed physical density.
        Self {
            rest,
            initial,
            triangles,
            pins,
            particle_mass: potential::MASS,
            material: ClothVbdMaterial {
                shear: potential::SHEAR,
                area: potential::AREA,
                bend: 0.0, // Intentionally membrane-only; the micro fixture covers bending.
                ..Default::default()
            },
            oracle: Oracle::Grid,
        }
    }

    /// RMS norm of the first-substep objective gradient over free particles, in newtons.
    pub fn residual(&self, points: &[Vec3]) -> f64 {
        assert_eq!(points.len(), self.rest.len(), "incomplete mesh readback");
        let rms = match self.oracle {
            Oracle::Micro => {
                potential::residual(points.try_into().expect("four micro vertices"), Vec3::ZERO)
            }
            Oracle::Grid => grid_residual::residual(self, points),
        };
        assert!(rms.is_finite(), "nonfinite objective residual");
        rms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_resolution_matches_velvet_counts_winding_and_top_edge() {
        let grid = Fixture::grid(200);
        assert_eq!(grid.rest.len(), 40401);
        assert_eq!(grid.triangles.len(), 80000);
        assert_eq!(&grid.triangles[..2], &[[0, 201, 1], [1, 201, 202]]);
        assert_eq!(grid.triangles[79999], [40199, 40399, 40400]);
        assert_eq!(grid.rest[0], Vec3::NEG_X);
        assert_eq!(grid.rest[40400], Vec3::new(1.0, -2.0, 0.0));
        assert_eq!(grid.pins.len(), 201);
        for (i, pin) in grid.pins.iter().enumerate() {
            assert_eq!(pin.particle as usize, i);
            assert_eq!(pin.position, grid.rest[i] + Vec3::Y * 0.00125);
            assert_eq!(grid.initial[i], pin.position);
        }
        assert_eq!(grid.initial[201..], grid.rest[201..]);
    }

    #[test]
    fn grid_has_zero_rest_force_and_nonzero_loaded_force() {
        let grid = Fixture::grid(7); // includes rounded, non-binary rest coordinates
        assert!(grid.residual(&grid.rest) < 1e-12);
        assert!(grid.residual(&grid.initial) > 0.0);
    }
}
