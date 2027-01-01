//! H4: use the same combined motion mesh as the fringe probe, in character space.
use super::*;
use std::{io::BufWriter, path::Path};

pub(super) struct Probe {
    log: BufWriter<fs::File>,
    data: BufWriter<fs::File>,
    torso: Surface,
    top: Surface,
    indices: Vec<usize>,
}

impl Probe {
    pub(super) fn new(dir: &Path, mesh: &Mesh) -> Self {
        let create = |name| BufWriter::new(fs::File::create_new(dir.join(name)).unwrap());
        let mut log = create("clearance.csv");
        writeln!(log, "tick,group,part,gap_m,hair,body,contacts").unwrap();
        Self {
            log,
            data: create("locks.f32"),
            torso: load(dir, "torso"),
            top: load(dir, "top"),
            indices: mesh.indices().unwrap().iter().collect(),
        }
    }

    pub(super) fn sample(
        &mut self,
        tick: u32,
        yaw: f64,
        mesh: &Mesh,
        head: &Surface,
        ear: &Surface,
    ) {
        let s = f64::from(tick.saturating_sub(30).min(30)) / 60.;
        assert!((yaw - (720. * s * s - 960. * s * s * s).to_radians()).abs() < 1e-12);
        let xyz = |id| mesh.attribute(id).unwrap().as_float3().unwrap();
        let pos = xyz(Mesh::ATTRIBUTE_POSITION);
        let normal = xyz(Mesh::ATTRIBUTE_NORMAL);
        let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
            panic!()
        };
        for i in 9053..15276 {
            for x in pos[i].iter().chain(&normal[i]).chain(&t[i][..3]) {
                assert!(x.is_finite());
                self.data.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        for (group, range, count) in [
            ("tail", 9053..12134, 4784),
            ("left", 12134..13705, 2176),
            ("right", 13705..15276, 2176),
        ] {
            let mut stats: [Stats; 4] = Default::default();
            let mut seen = 0;
            for (id, f) in self.indices.chunks_exact(3).enumerate() {
                if !range.contains(&f[0]) {
                    continue;
                }
                assert!(f.iter().all(|i| range.contains(i)));
                seen += 1;
                let tri = [0, 1, 2].map(|j| DVec3::from_array(pos[f[j]].map(f64::from)) / SCALE);
                for (st, surf) in stats.iter_mut().zip([head, &self.torso, &self.top, ear]) {
                    surf.scan(id, tri, Bounds::of(tri), st);
                }
            }
            assert_eq!(seen, count);
            for (part, st) in ["head", "torso", "top", "ear"].iter().zip(stats) {
                let (d, hair, body) = st.nearest.unwrap();
                writeln!(
                    self.log,
                    "{tick},{group},{part},{},{hair},{body},{}",
                    d.sqrt(),
                    st.contacts
                )
                .unwrap();
            }
        }
        self.log.flush().unwrap();
        self.data.flush().unwrap();
    }
}
