use bevy::prelude::*;
use std::path::Path;

const GRID: UVec3 = UVec3::new(144, 304, 256);
const ORIGIN: Vec3 = Vec3::new(-1.12, 15.84, -2.88);
const STEP: f32 = 0.016;

// Each group has fixed samples per curve, stored root-first at 10 µm resolution.
fn curves(mut data: &[u8], mut add: impl FnMut(usize, &[Vec3])) -> Option<()> {
    data = data.strip_prefix(b"HS2G0001")?;
    for group in 0..4 {
        let count = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) as usize;
        let samples = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?) as usize;
        data = data.get(8..)?;
        if !(2..=256).contains(&samples) || !(1..=100_000).contains(&count) {
            return None;
        }
        let mut points = Vec::with_capacity(samples);
        for _ in 0..count {
            points.clear();
            for p in data.get(..6 * samples)?.as_chunks::<6>().0 {
                let coord = |i: usize| i16::from_le_bytes([p[i], p[i + 1]]) as f32 * 0.0001;
                let point = Vec3::new(coord(0), coord(2) + 18.0, coord(4));
                let cell = (point - ORIGIN) / STEP;
                if cell.min_element() < 1.0
                    || cell.cmpge(GRID.as_vec3() - 1.0).any()
                    || points.last() == Some(&point)
                {
                    return None;
                }
                points.push(point);
            }
            data = &data[6 * samples..];
            add(group, &points);
        }
    }
    data.is_empty().then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_curves_fit_grid_and_reject_truncation() {
        let path = Path::new(&crate::shared_assets_path()).join("materials/hs2_groom.bin");
        let data = std::fs::read(path).unwrap();
        let mut counts = [0usize; 4];
        let mut segments = 0;
        assert!(
            curves(&data, |group, points| {
                counts[group] += 1;
                segments += points.len() - 1;
            })
            .is_some()
        );
        assert!(counts.iter().all(|&n| n > 700));
        assert!(segments > 900_000);
        assert!(curves(&data[..data.len() - 1], |_, _| {}).is_none());
        assert!(curves(&data[..7], |_, _| {}).is_none());
    }
}
