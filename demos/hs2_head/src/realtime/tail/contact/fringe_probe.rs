//! H3c: head-local f32 render geometry, including inset faces and transparent ends.
use super::*;
use std::io::BufWriter;

const FIRST: usize = 5625;
const END: usize = 9053;

#[test]
#[ignore = "tools/verify_fringe.py prepares real GLB surfaces"]
fn measure_fringe() {
    let dir = PathBuf::from(env::var_os("HS2_FRINGE_DIR").unwrap());
    let (mut mesh, _) = decode(&read_asset()).unwrap();
    let mut turn = dynamics::Turn::bind(&mesh, false).unwrap();
    turn.enable_curls(&mesh).unwrap();
    turn.enable_fringe(&mesh).unwrap();
    let mut smooth = env::var_os("HS2_SMOOTH_PROBE").map(|_| {
        turn.smooth_start();
        super::smooth_probe::Probe::new(&dir, &mesh)
    });
    let last = 120;
    let mut log = BufWriter::new(fs::File::create_new(dir.join("hits.csv")).unwrap());
    writeln!(log, "tick,group,zone,part,gap_m,hair,body,contacts").unwrap();
    let mut out = BufWriter::new(fs::File::create_new(dir.join("fringe.f32")).unwrap());
    let head = load(&dir, "head");
    let ear = load(&dir, "ear");
    let indices: Vec<_> = mesh.indices().unwrap().iter().collect();
    for tick in 0..=last {
        let yaw = turn.seek(&mut mesh, tick).unwrap();
        if let Some(probe) = &mut smooth {
            probe.sample(tick, yaw, &mesh, &head, &ear);
        }
        let xyz = |id| mesh.attribute(id).unwrap().as_float3().unwrap();
        let pos = xyz(Mesh::ATTRIBUTE_POSITION);
        let normals = xyz(Mesh::ATTRIBUTE_NORMAL);
        let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
            panic!()
        };
        if matches!(tick, 0 | 31 | 32 | 61 | 62) {
            let file = fs::File::create_new(dir.join(format!("hair-{tick}.f32"))).unwrap();
            let mut hair = BufWriter::new(file);
            for value in pos.iter().flatten() {
                hair.write_all(&value.to_le_bytes()).unwrap();
            }
            hair.flush().unwrap();
        }
        for i in FIRST..END {
            for value in pos[i].iter().chain(&normals[i]).chain(&t[i][..3]) {
                assert!(value.is_finite());
                out.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        let tri =
            |f: &[usize]| [0, 1, 2].map(|j| DVec3::from_array(pos[f[j]].map(f64::from)) / SCALE);
        let mut curl_faces: Vec<_> = indices
            .chunks_exact(3)
            .enumerate()
            .filter(|(_, f)| (12134..15276).contains(&f[0]))
            .map(|(i, f)| (i, tri(f)))
            .collect();
        assert_eq!(curl_faces.len(), 4352);
        let curls = Surface::build(&mut curl_faces);
        let mut base = FIRST;
        for (group, width, inner) in [(0, 73, 6), (1, 14, 12), (2, 14, 12)] {
            let start = base;
            base += (22 + inner) * width + 144;
            let mut stats: [[Stats; 3]; 5] = Default::default();
            let mut count = 0;
            for (id, face) in indices.chunks_exact(3).enumerate() {
                if !(start..base).contains(&face[0]) {
                    continue;
                }
                assert!(face.iter().all(|v| (start..base).contains(v)));
                count += 1;
                let row = (face.iter().max().unwrap() - start) / width;
                let zone = match row {
                    0..=2 => 0, // first tenth: intentional root joins
                    3..=10 => 1,
                    11..=21 => 2,
                    _ if row < 22 + inner => 3,
                    _ => 4,
                };
                let f = tri(face);
                for (s, surface) in stats[zone].iter_mut().zip([&head, &ear, &curls]) {
                    surface.scan(id, f, Bounds::of(f), s);
                }
            }
            assert_eq!(count, 2 * (width - 1) * (21 + inner - 1) + 128);
            for (zone, set) in stats.iter().enumerate() {
                for (part, s) in ["head", "ear", "curls"].iter().zip(set) {
                    let (gap, hair, body) = s.nearest.unwrap();
                    writeln!(
                        log,
                        "{tick},{group},{zone},{part},{},{hair},{body},{}",
                        gap.sqrt(),
                        s.contacts
                    )
                    .unwrap();
                }
            }
        }
        assert_eq!(base, END);
    }
    out.flush().unwrap();
    log.flush().unwrap();
}
