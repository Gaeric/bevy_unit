//! Three damped yaw modes for the continuous fringe and its two framing locks.
//! A height-dependent rotation deforms both layers and the embedded ribbon
//! roots in the same field. Coordinates here are head-local metres.
use super::*;

const FIRST: usize = 5625;
const COUNT: usize = 3428;
const GROUPS: [(usize, usize); 3] = [(73, 6), (14, 12), (14, 12)];

#[derive(Default, Clone, Copy)]
struct Mode {
    angle: f64,
    speed: f64,
}

struct Point {
    rest: Vertex,
    weight: f64,
    derivative: f64,
    group: usize,
}

impl Point {
    fn new(rest: Vertex, group: usize) -> Self {
        // Clamp at the crown. The side strips must stay close to their bind
        // shape near the cheek (especially their inset at y=1.90 m).
        let (top, span) = if group == 0 {
            (1.966, 0.080)
        } else {
            (1.920, 0.090)
        };
        let t: f64 = ((top - rest.position.y) / span).clamp(0.0, 1.0);
        Self {
            rest,
            weight: t * t * (3.0 - 2.0 * t),
            derivative: -6.0 * t * (1.0 - t) / span,
            group,
        }
    }

    fn evaluate(&self, angle: f64) -> Vertex {
        let v = self.rest;
        if self.weight == 0.0 || angle == 0.0 {
            return v;
        }
        // For p' = Ry(theta(y)) p, J = R (I + shear * Y^T).
        // shear.y = 0, so the inverse transpose has an exact rank-one form.
        let rot = DQuat::from_rotation_y(self.weight * angle);
        let shear = DVec3::Y.cross(v.position) * (self.derivative * angle);
        Vertex {
            position: rot * v.position,
            normal: rot * (v.normal - DVec3::Y * shear.dot(v.normal)).normalize(),
            tangent: rot * (v.tangent + shear * v.tangent.y).normalize(),
        }
    }
}

pub(super) struct Fringe {
    points: Vec<Point>,
    modes: [Mode; 3],
    yaw_speed: f64,
    scratch: Vec<Vertex>,
}

impl Fringe {
    pub(super) fn bind(mesh: &Mesh) -> Option<Self> {
        let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
        let normals = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
        let Float32x4(tangents) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT)? else {
            return None;
        };
        let Float32x2(uv) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)? else {
            return None;
        };
        let mut points = Vec::with_capacity(COUNT);
        for (group, (cols, inset)) in GROUPS.into_iter().enumerate() {
            let layers = (22 + inset) * cols;
            for id in 0..layers + 8 * 9 * 2 {
                let i = FIRST + points.len();
                let [u, v] = *uv.get(i)?;
                let [x, y, z, flag] = *tangents.get(i)?;
                if !(0.0..0.5).contains(&u)
                    || !(0.5..1.0).contains(&v)
                    || (flag > 2.0) != (id >= layers)
                {
                    return None;
                }
                let rest = Vertex {
                    position: DVec3::from_array(positions.get(i)?.map(f64::from)) / SCALE,
                    normal: DVec3::from_array(normals.get(i)?.map(f64::from)),
                    tangent: DVec3::new(x.into(), y.into(), z.into()),
                };
                points.push(Point::new(rest, group));
            }
        }
        (points.len() == COUNT).then_some(Self {
            points,
            modes: [Mode::default(); 3],
            yaw_speed: 0.0,
            scratch: Vec::with_capacity(COUNT),
        })
    }

    pub(super) fn reset(&mut self) {
        self.modes = [Mode::default(); 3];
        self.yaw_speed = 0.0;
    }

    pub(super) fn step(&mut self, step: crate::motion::Step, dt: f64) {
        let speed = (step.current.yaw_rad - step.previous.yaw_rad) / dt;
        // Relative angular velocity receives the negative head impulse. The
        // material parameters are proxies, not measured hair properties.
        for (mode, frequency) in self.modes.iter_mut().zip([68.0, 44.0, 44.0]) {
            mode.speed -= speed - self.yaw_speed;
            mode.speed -= dt * frequency * frequency * mode.angle;
            mode.speed *= (-0.86_f64 * frequency * dt).exp();
            mode.angle += mode.speed * dt;
        }
        self.yaw_speed = speed;
    }

    pub(super) fn deform(&mut self, mesh: &mut Mesh) -> Option<()> {
        self.scratch.clear();
        for p in &self.points {
            self.scratch.push(p.evaluate(self.modes[p.group].angle));
        }
        super::write_vertices(mesh, FIRST, &self.scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime::{decode, read_asset};

    #[test]
    fn seek_reset_and_preserve_channels() {
        let (source, _) = decode(&read_asset()).unwrap();
        let player = |enabled| {
            let mut turn = dynamics::Turn::bind(&source, false).unwrap();
            turn.enable_curls(&source).unwrap();
            if enabled {
                turn.enable_fringe(&source).unwrap();
            }
            turn
        };
        let mut turn = player(true);
        let mut mesh = source.clone();
        for tick in [0, 31, 32, 61, 62, 120, 0, 62] {
            let mut seek = source.clone();
            let mut control = source.clone();
            turn.seek(&mut mesh, tick).unwrap();
            player(true).seek(&mut seek, tick).unwrap();
            player(false).seek(&mut control, tick).unwrap();
            for id in [
                Mesh::ATTRIBUTE_POSITION,
                Mesh::ATTRIBUTE_NORMAL,
                Mesh::ATTRIBUTE_TANGENT,
                Mesh::ATTRIBUTE_UV_0,
                Mesh::ATTRIBUTE_UV_1,
            ] {
                assert_eq!(mesh.attribute(id), seek.attribute(id));
                if tick == 0 {
                    assert_eq!(mesh.attribute(id), source.attribute(id));
                }
                let a = mesh.attribute(id).unwrap().get_bytes();
                let b = control.attribute(id).unwrap().get_bytes();
                let stride = a.len() / source.count_vertices();
                assert_eq!(a[..FIRST * stride], b[..FIRST * stride]);
                assert_eq!(a[(FIRST + COUNT) * stride..], b[(FIRST + COUNT) * stride..]);
                if id == Mesh::ATTRIBUTE_UV_0 || id == Mesh::ATTRIBUTE_UV_1 {
                    assert_eq!(a, b);
                }
            }
            let Float32x4(t) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
                panic!()
            };
            let Float32x4(rest) = source.attribute(Mesh::ATTRIBUTE_TANGENT).unwrap() else {
                panic!()
            };
            assert!(t.iter().zip(rest).all(|(a, b)| a[3] == b[3]));
            assert_eq!(mesh.indices(), source.indices());
        }
    }
}
