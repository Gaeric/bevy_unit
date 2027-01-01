//! Final tube and ribbon triangles in head space, after render quantization.
use super::*;
use crate::motion::{Motion, Pose, Replay};
use std::{io::BufWriter, num::NonZeroU32, time::Duration};

#[test]
#[ignore = "tools/verify_curls.py prepares real GLB surfaces"]
fn measure_curls() {
    let dir = PathBuf::from(env::var_os("HS2_CURL_DIR").unwrap());
    let surfaces = ["head", "torso", "ear"].map(|name| (name, load(&dir, name)));
    sample::<{ curls::NODES }>(&dir, &surfaces);
    sample::<{ curls::RINGS }>(&dir, &surfaces);
}

fn sample<const N: usize>(dir: &std::path::Path, surfaces: &[(&str, Surface)]) {
    let (mut mesh, _) = decode(&read_asset()).unwrap();
    let mut model = dynamics::Curls::<N>::bind(&mesh).unwrap();
    let mut clock = Replay::new(Motion::Turn, NonZeroU32::new(4).unwrap(), [0.0; 3]);
    let mut pose = Pose {
        yaw_rad: 0.0,
        translation_m: [0.0; 3],
    };
    let mut runtime = dynamics::Turn::bind(&mesh, false).unwrap();
    runtime.enable_curls(&mesh).unwrap();
    let mut scratch = mesh.clone();
    let first = model.binding.first;
    assert_eq!(first, 12134);
    let indices: Vec<_> = mesh.indices().unwrap().iter().collect();
    let mut log = fs::File::create_new(dir.join(format!("{N}.csv"))).unwrap();
    writeln!(log, "tick,side,part,gap_m,hair_face,body_face,contacts").unwrap();
    let file = fs::File::create_new(dir.join(format!("{N}.f32"))).unwrap();
    let mut out = BufWriter::new(file);
    let mut elapsed = Duration::ZERO;
    for tick in 0..=120u32 {
        let now = Duration::from_nanos((u64::from(tick) * 1_000_000_000).div_ceil(60));
        clock.advance(now - elapsed, |step| {
            pose = step.current;
            model.step(pose);
        });
        elapsed = now;
        model.deform(&mut mesh, pose).unwrap();
        if N == curls::NODES {
            assert_eq!(runtime.seek(&mut scratch, tick), Some(pose.yaw_rad));
        }
        let xyz = |id| mesh.attribute(id).unwrap().as_float3().unwrap();
        let p = xyz(Mesh::ATTRIBUTE_POSITION);
        let n = xyz(Mesh::ATTRIBUTE_NORMAL);
        let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
            panic!()
        };
        let range = first..first + 2 * curls::STRIDE;
        if N == curls::NODES {
            let Float32x4(other) = scratch.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
                panic!()
            };
            for (id, rows) in [(Mesh::ATTRIBUTE_POSITION, p), (Mesh::ATTRIBUTE_NORMAL, n)] {
                let expected = scratch.attribute(id).unwrap().as_float3().unwrap();
                assert_eq!(rows[range.clone()], expected[range.clone()]);
            }
            assert_eq!(t[range.clone()], other[range.clone()]);
        }
        for i in range {
            for value in p[i].iter().chain(&n[i]).chain(&t[i][..3]) {
                assert!(value.is_finite());
                out.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        for side in 0..2 {
            let base = first + side * curls::STRIDE;
            let mut stats = [Stats::default(), Stats::default(), Stats::default()];
            let mut count = 0;
            for (id, face) in indices.chunks_exact(3).enumerate() {
                let ids = base..base + curls::STRIDE;
                if !face.iter().all(|i| ids.contains(i)) {
                    continue;
                }
                count += 1;
                let tri = [0, 1, 2].map(|j| DVec3::from_array(p[face[j]].map(f64::from)) / SCALE);
                for ((_, surface), s) in surfaces.iter().zip(&mut stats) {
                    surface.scan(id, tri, Bounds::of(tri), s);
                }
            }
            assert_eq!(count, 2176);
            for ((part, _), s) in surfaces.iter().zip(stats) {
                let (gap, hair, body) = s.nearest.unwrap();
                writeln!(
                    log,
                    "{tick},{side},{part},{},{hair},{body},{}",
                    gap.sqrt(),
                    s.contacts
                )
                .unwrap();
            }
        }
    }
    out.flush().unwrap();
}
