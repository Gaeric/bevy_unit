use bevy::math::Vec3;

/// Vertical 1 m square with the same winding as tools/generate_glb.py::cloth.
pub fn square_grid(side: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    assert!((2..=65535).contains(&side), "grid must fit u32 indices");
    let resolution = side - 1;
    let mut rest = Vec::with_capacity((side * side) as usize);
    for row in 0..side {
        for column in 0..side {
            let u = f64::from(column) / f64::from(resolution);
            let v = f64::from(row) / f64::from(resolution);
            rest.push(Vec3::new((u - 0.5) as f32, -v as f32, 0.0));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_resolution_grid_has_expected_winding_and_corners() {
        let (rest, triangles) = square_grid(201);
        assert_eq!(rest.len(), 40401);
        assert_eq!(triangles.len(), 80000);
        assert_eq!(&triangles[..2], &[[0, 201, 1], [1, 201, 202]]);
        assert_eq!(triangles[79999], [40199, 40399, 40400]);
        assert_eq!(rest[0], Vec3::new(-0.5, 0.0, 0.0));
        assert_eq!(rest[200], Vec3::new(0.5, 0.0, 0.0));
        assert_eq!(rest[40400], Vec3::new(0.5, -1.0, 0.0));
    }
}
