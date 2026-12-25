//! Rest geometry and vertex scheduling for the internal VBD energies.

use bevy::math::{DVec3, Vec3};
use std::collections::BTreeSet;

use crate::{
    components::{ClothVbdMaterial, ClothVbdSprings, FiberDirection, VbdFiber},
    solver::layout::Particle,
};

use super::{
    ConstraintColorRange,
    bending::{prepare_bending, triangle_normal},
};

#[derive(Clone, Debug)]
pub(crate) struct VbdMembrane {
    pub particles: [u32; 3],
    /// Rows of the inverse 2D rest-edge matrix, ordered as in evaluate_vbd_membrane.
    pub grad1: [f32; 2],
    pub grad2: [f32; 2],
    pub rest_area: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct VbdHinge {
    /// Opposite corners, then the two endpoints of the directed edge.
    pub particles: [u32; 4],
    pub rest_angle: f32,
    pub rest_edge_length: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RestSpring {
    pub particles: [u32; 2],
    pub rest_length: f32,
    pub stiffness: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VbdIncident {
    SoftAttachment { element: u32 },
    Spring { element: u32, corner: u32 },
    Membrane { element: u32, corner: u32 },
    Hinge { element: u32, corner: u32 },
}

#[derive(Default)]
pub(super) struct DirectionalMaterials<'a> {
    pub local: &'a [[f32; 3]],
    pub families: &'a [VbdFiber],
    pub orthotropic: Option<&'a crate::ClothVbdOrthotropic>,
}

#[derive(Clone, Debug)]
pub(crate) struct VbdRestData {
    pub membranes: Vec<VbdMembrane>,
    /// [warp, weft, engineering shear, coupling]. None selects isotropic elasticity.
    pub orthotropic: Option<[f32; 4]>,
    /// Triangle-major: [directional derivatives of N1 and N2, rest_area * k].
    pub fibers: Vec<[f32; 3]>,
    pub hinges: Vec<VbdHinge>,
    pub springs: Vec<RestSpring>,
    pub soft_count: u32,
    /// CSR: vertex i gathers incidents[offsets[i]..offsets[i + 1]].
    pub offsets: Vec<u32>,
    pub incidents: Vec<VbdIncident>,
    /// Only free vertices, grouped into contiguous ranges by color.
    pub vertices: Vec<u32>,
    pub colors: Vec<ConstraintColorRange>,
}

impl VbdRestData {
    /// Measure from world-space rest positions, before applying any pin targets.
    /// Triangle indices and anchor IDs must already be validated.
    pub fn new(
        particles: &[Particle],
        indices: &[u32],
        anchors: &BTreeSet<u32>,
        material: ClothVbdMaterial,
    ) -> Result<Self, String> {
        Self::with_elements(
            particles,
            indices,
            anchors,
            material,
            None,
            &[],
            DirectionalMaterials::default(),
        )
    }

    pub(super) fn with_elements(
        particles: &[Particle],
        indices: &[u32],
        anchors: &BTreeSet<u32>,
        material: ClothVbdMaterial,
        settings: Option<&ClothVbdSprings>,
        soft: &[crate::SoftAttachment],
        directions: DirectionalMaterials<'_>,
    ) -> Result<Self, String> {
        let mut seen = BTreeSet::new();
        for pin in soft {
            let id = pin.particle;
            if id as usize >= particles.len() || anchors.contains(&id) || !seen.insert(id) {
                return Err(format!("soft attachment {id} requires a unique free particle"));
            }
            if !pin.position.is_finite() || !pin.stiffness.is_finite() || pin.stiffness <= 0.0 {
                return Err(format!("invalid soft attachment position or stiffness for {id}"));
            }
        }
        if particles
            .iter()
            .any(|p| !Vec3::from_array(p.position).is_finite())
        {
            return Err("VBD rest positions must be finite in world space".into());
        }
        u32::try_from(particles.len()).map_err(|_| "VBD particle count exceeds u32")?;
        let DirectionalMaterials {
            local,
            families,
            orthotropic,
        } = directions;
        if let Some(model) = orthotropic {
            if material.shear != 0.0 || material.area != 0.0 {
                return Err("orthotropic membrane replaces isotropic shear and area".into());
            }
            if settings.is_some_and(|springs| springs.mesh_edge_stiffness.is_some()) {
                return Err("orthotropic membrane cannot be combined with mesh springs".into());
            }
            if ![model.warp, model.weft, model.shear]
                .into_iter()
                .all(|k| k.is_finite() && k > 0.0)
                || !model.coupling.is_finite()
                || f64::from(model.coupling).powi(2)
                    >= f64::from(model.warp) * f64::from(model.weft)
            {
                return Err("orthotropic stiffness must be finite and positive definite".into());
            }
            if let FiberDirection::PerTriangle(directions) = &model.direction
                && directions.len() != indices.len() / 3
            {
                return Err("orthotropic membrane needs one warp direction per triangle".into());
            }
        }
        for (i, family) in families.iter().enumerate() {
            if !family.stiffness.is_finite() || family.stiffness <= 0.0 {
                return Err(format!("VBD fiber {i} needs positive finite stiffness"));
            }
            if let FiberDirection::PerTriangle(directions) = &family.direction
                && directions.len() != indices.len() / 3
            {
                return Err(format!("VBD fiber {i} needs one direction per triangle"));
            }
        }
        let mut membranes = Vec::new();
        let mut fibers = Vec::new();
        if material.has_membrane() || orthotropic.is_some() || !families.is_empty() {
            for (face, triangle) in indices.chunks_exact(3).enumerate() {
                let ids = [triangle[0], triangle[1], triangle[2]];
                let Some(mut membrane) = prepare_membrane(particles, ids)? else {
                    continue;
                };
                let gradients = |axis: &FiberDirection| {
                    let direction = match axis {
                        FiberDirection::Uniform(direction) => *direction,
                        FiberDirection::PerTriangle(directions) => directions[face],
                    };
                    directional_gradients(local, particles, ids, direction)
                };
                if let Some(model) = orthotropic {
                    let warp = gradients(&model.direction)
                        .map_err(|error| format!("VBD warp, triangle {face}: {error}"))?;
                    orient_membrane(&mut membrane, particles, warp)?;
                }
                for (i, family) in families.iter().enumerate() {
                    let [g1, g2] = gradients(&family.direction)
                        .map_err(|error| format!("VBD fiber {i}, triangle {face}: {error}"))?;
                    let weight = membrane.rest_area * family.stiffness;
                    if !weight.is_finite() || weight <= 0.0 {
                        return Err(format!("VBD fiber {i}, triangle {face}: invalid weight"));
                    }
                    fibers.push([g1 as f32, g2 as f32, weight]);
                }
                membranes.push(membrane);
            }
        }

        // Reuse the hinge topology, degeneracy rules and signed rest angles,
        // but do not carry any XPBD compliance into VBD.
        let mut hinges = Vec::new();
        if material.has_hinges() {
            for bend in prepare_bending(particles, indices, 0.0)? {
                let [_, _, a, b] = bend.particles;
                let rest_edge_length =
                    rest_position(particles, a).distance(rest_position(particles, b)) as f32;
                if !rest_edge_length.is_finite() || rest_edge_length == 0.0 {
                    return Err(format!("VBD rest edge [{a}, {b}] exceeds f32 range"));
                }
                hinges.push(VbdHinge {
                    particles: bend.particles,
                    rest_angle: bend.rest_angle,
                    rest_edge_length,
                });
            }
        }

        let springs = match settings {
            Some(settings) => prepare_springs(particles, indices, material, settings)?,
            None => Vec::new(),
        };
        let (offsets, incidents) =
            build_incidence(particles.len(), &membranes, &hinges, &springs, soft)?;
        let mut data = Self {
            soft_count: soft.len() as u32,
            membranes,
            orthotropic: orthotropic.map(|m| [m.warp, m.weft, m.shear, m.coupling]),
            fibers,
            hinges,
            springs,
            offsets,
            incidents,
            vertices: Vec::new(),
            colors: Vec::new(),
        };
        data.color_vertices(anchors);
        Ok(data)
    }

    fn color_vertices(&mut self, anchors: &BTreeSet<u32>) {
        let count = self.offsets.len() - 1;
        let mut vertex_colors: Vec<Option<usize>> = vec![None; count];
        let mut buckets: Vec<Vec<u32>> = Vec::new();
        let mut blocked_at = Vec::new();

        for vertex in 0..count {
            if anchors.contains(&(vertex as u32)) {
                continue;
            }
            let start = self.offsets[vertex] as usize;
            let end = self.offsets[vertex + 1] as usize;
            for &incident in &self.incidents[start..end] {
                let neighbors: &[u32] = match incident {
                    VbdIncident::SoftAttachment { .. } => continue,
                    VbdIncident::Membrane { element, .. } => {
                        &self.membranes[element as usize].particles
                    }
                    VbdIncident::Hinge { element, .. } => &self.hinges[element as usize].particles,
                    VbdIncident::Spring { element, .. } => {
                        &self.springs[element as usize].particles
                    }
                };
                // Include every corner of the element, not just mesh-edge neighbors.
                for &neighbor in neighbors {
                    if let Some(color) = vertex_colors[neighbor as usize] {
                        blocked_at[color] = vertex;
                    }
                }
            }
            // Stamp blocked colors with this vertex's ID so nothing needs clearing.
            let color = blocked_at
                .iter()
                .position(|&stamp| stamp != vertex)
                .unwrap_or(buckets.len());
            if color == buckets.len() {
                buckets.push(Vec::new());
                blocked_at.push(usize::MAX);
            }
            vertex_colors[vertex] = Some(color);
            buckets[color].push(vertex as u32);
        }

        for bucket in buckets {
            self.colors.push(ConstraintColorRange {
                start: self.vertices.len() as u32,
                count: bucket.len() as u32,
            });
            self.vertices.extend(bucket);
        }
    }
}

fn rest_position(particles: &[Particle], vertex: u32) -> DVec3 {
    Vec3::from_array(particles[vertex as usize].position).as_dvec3()
}

fn prepare_springs(
    particles: &[Particle],
    indices: &[u32],
    material: ClothVbdMaterial,
    settings: &ClothVbdSprings,
) -> Result<Vec<RestSpring>, String> {
    let mut pairs = BTreeSet::new();
    let mut springs = Vec::new();
    let measured_length =
        |[a, b]: [u32; 2]| rest_position(particles, a).distance(rest_position(particles, b)) as f32;
    if let Some(stiffness) = settings.mesh_edge_stiffness {
        if material.has_membrane() {
            return Err("VBD mesh springs replace the membrane: set shear, area and membrane_damping to zero".into());
        }
        if !stiffness.is_finite() || stiffness <= 0.0 {
            return Err("VBD mesh spring stiffness must be positive and finite".into());
        }
        pairs = super::mesh::mesh_edges(indices);
        for &pair in &pairs {
            springs.push(RestSpring {
                particles: pair,
                rest_length: measured_length(pair),
                stiffness,
            });
        }
    }
    for spring in &settings.extra {
        let [a, b] = spring.particles;
        let pair = [a.min(b), a.max(b)];
        if a == b || pair[1] as usize >= particles.len() {
            return Err(format!("invalid VBD spring endpoints {pair:?}"));
        }
        if !pairs.insert(pair) {
            return Err(format!("duplicate VBD spring {pair:?}"));
        }
        if !spring.stiffness.is_finite() || spring.stiffness <= 0.0 {
            return Err(format!("invalid VBD spring stiffness for {pair:?}"));
        }
        springs.push(RestSpring {
            particles: pair,
            rest_length: spring.rest_length.unwrap_or_else(|| measured_length(pair)),
            stiffness: spring.stiffness,
        });
    }
    for spring in &springs {
        if !spring.rest_length.is_finite() || spring.rest_length < 0.0 {
            return Err(format!(
                "invalid VBD spring rest length for {:?}",
                spring.particles
            ));
        }
    }
    Ok(springs)
}

/// Express the projected local direction in the edge basis. The same coefficients
/// transport it through the full rest transform, including nonuniform scaling.
fn directional_gradients(
    local: &[[f32; 3]],
    particles: &[Particle],
    ids: [u32; 3],
    direction: Vec3,
) -> Result<[f64; 2], &'static str> {
    let [a, b, c] = ids.map(|id| Vec3::from_array(local[id as usize]).as_dvec3());
    let ab = b - a;
    let ac = c - a;
    let normal = ab.cross(ac).try_normalize().ok_or("invalid local face")?;
    let d = direction.as_dvec3();
    let tangent = d - normal * d.dot(normal);
    if !d.is_finite() || tangent.length_squared() <= 1e-12 * d.length_squared() {
        return Err("direction needs a finite nonzero tangent projection");
    }
    // Solve tangent = u*ab + v*ac. The common area divisor cancels below.
    let u = tangent.cross(ac).dot(normal);
    let v = ab.cross(tangent).dot(normal);
    let [x0, x1, x2] = ids.map(|id| rest_position(particles, id));
    let length = (u * (x1 - x0) + v * (x2 - x0)).length();
    let g = [u / length, v / length];
    if g.iter().any(|&x| !(x as f32).is_finite()) {
        return Err("rest coefficients exceed f32 range");
    }
    Ok(g)
}

/// Columns of the inverse rest matrix now reconstruct warp and normal × warp.
fn orient_membrane(
    triangle: &mut VbdMembrane,
    particles: &[Particle],
    [g1, g2]: [f64; 2],
) -> Result<(), String> {
    let [a, b, c] = triangle.particles.map(|id| rest_position(particles, id));
    let ab = b - a;
    let ac = c - a;
    let warp = ab * g1 + ac * g2;
    let det = ab.cross(ac).length();
    let h1 = (-warp.dot(ac) / det) as f32;
    let h2 = (warp.dot(ab) / det) as f32;
    if !h1.is_finite() || !h2.is_finite() {
        return Err("VBD weft gradients exceed f32 range".into());
    }
    triangle.grad1 = [g1 as f32, h1];
    triangle.grad2 = [g2 as f32, h2];
    Ok(())
}

fn prepare_membrane(particles: &[Particle], ids: [u32; 3]) -> Result<Option<VbdMembrane>, String> {
    let [a, b, c] = ids.map(|id| rest_position(particles, id));
    if triangle_normal(a, b, c).is_none() {
        return Ok(None); // Same relative-area threshold as rest hinges.
    }

    let ab = b - a;
    let ac = c - a;
    let length = ab.length();
    let twice_area = ab.cross(ac).length();
    // In the rest tangent frame the edges are (length, 0) and (along, height).
    let along = ab.dot(ac) / length;
    let height = twice_area / length;
    let grad1 = [length.recip() as f32, (-along / twice_area) as f32];
    let grad2 = [0.0, height.recip() as f32];
    let rest_area = (0.5 * twice_area) as f32;
    if rest_area == 0.0
        || ![rest_area, grad1[0], grad1[1], grad2[1]]
            .iter()
            .all(|x| x.is_finite())
    {
        return Err(format!("VBD rest triangle {ids:?} exceeds f32 range"));
    }

    Ok(Some(VbdMembrane {
        particles: ids,
        grad1,
        grad2,
        rest_area,
    }))
}

fn build_incidence(
    vertex_count: usize,
    membranes: &[VbdMembrane],
    hinges: &[VbdHinge],
    springs: &[RestSpring],
    soft: &[crate::SoftAttachment],
) -> Result<(Vec<u32>, Vec<VbdIncident>), String> {
    let count = 3 * membranes.len() as u64 + 4 * hinges.len() as u64
        + 2 * springs.len() as u64 + soft.len() as u64;
    let count = u32::try_from(count).map_err(|_| "VBD incident count exceeds u32")?;
    let mut offsets = vec![0_u32; vertex_count + 1];
    let vertices = membranes
        .iter()
        .flat_map(|membrane| membrane.particles)
        .chain(hinges.iter().flat_map(|hinge| hinge.particles))
        .chain(springs.iter().flat_map(|spring| spring.particles))
        .chain(soft.iter().map(|pin| pin.particle));
    for vertex in vertices {
        offsets[vertex as usize + 1] += 1;
    }
    for vertex in 0..vertex_count {
        offsets[vertex + 1] += offsets[vertex];
    }

    let mut cursors = offsets[..vertex_count].to_vec();
    let placeholder = VbdIncident::Membrane {
        element: 0,
        corner: 0,
    };
    let mut incidents = vec![placeholder; count as usize];
    let mut insert = |vertex: u32, incident| {
        let cursor = &mut cursors[vertex as usize];
        incidents[*cursor as usize] = incident;
        *cursor += 1;
    };
    for (element, membrane) in membranes.iter().enumerate() {
        for (corner, vertex) in membrane.particles.into_iter().enumerate() {
            insert(
                vertex,
                VbdIncident::Membrane {
                    element: element as u32,
                    corner: corner as u32,
                },
            );
        }
    }
    for (element, hinge) in hinges.iter().enumerate() {
        for (corner, vertex) in hinge.particles.into_iter().enumerate() {
            insert(
                vertex,
                VbdIncident::Hinge {
                    element: element as u32,
                    corner: corner as u32,
                },
            );
        }
    }
    for (element, spring) in springs.iter().enumerate() {
        for (corner, vertex) in spring.particles.into_iter().enumerate() {
            insert(
                vertex,
                VbdIncident::Spring {
                    element: element as u32,
                    corner: corner as u32,
                },
            );
        }
    }
    for (element, pin) in soft.iter().enumerate() {
        insert(pin.particle, VbdIncident::SoftAttachment { element: element as u32 });
    }
    Ok((offsets, incidents))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ELASTIC: ClothVbdMaterial = ClothVbdMaterial {
        shear: 1.0,
        area: 1.0,
        bend: 1.0,
        membrane_damping: 0.0,
        bend_damping: 0.0,
    };

    fn particles(positions: &[[f32; 3]]) -> Vec<Particle> {
        positions
            .iter()
            .map(|&position| Particle {
                position,
                inv_mass: 1.0,
            })
            .collect()
    }

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }

    #[test]
    fn fibers_use_original_face_order_and_world_rest_lengths_without_extra_incidents() {
        let local = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        // Local X maps to 2Y, local Y to 3Z, plus translation.
        let points = particles(&[[5., 1., 2.], [5., 3., 2.], [5., 1., 5.]]);
        let families = [
            VbdFiber {
                direction: FiberDirection::Uniform(Vec3::new(1., 1., 7.)),
                stiffness: 10.,
            },
            VbdFiber {
                direction: FiberDirection::PerTriangle(vec![Vec3::Y, -Vec3::X]),
                stiffness: 20.,
            },
        ];
        let rest = VbdRestData::with_elements(
            &points,
            &[0, 0, 1, 2, 0, 1],
            &BTreeSet::new(),
            ClothVbdMaterial::default(),
            None,
            &[],
            DirectionalMaterials {
                local: &local,
                families: &families,
                orthotropic: None,
            },
        )
        .unwrap();
        assert_eq!(rest.incidents.len(), 3);
        assert_eq!(rest.colors.len(), 3);
        assert_eq!(rest.fibers.len(), 2);
        // With corner 2 as origin, the two edges are -3Z and 2Y-3Z.
        let [g1, g2, weight] = rest.fibers[0];
        close(g1, -2.0 / 13_f32.sqrt());
        close(g2, 1.0 / 13_f32.sqrt());
        close(weight, 30.0);
        assert_eq!(rest.fibers[1], [0.5, -0.5, 60.0]);
    }

    #[test]
    fn fibers_reject_invalid_directions_counts_and_stiffness() {
        let local = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let invalid = |direction, stiffness| {
            VbdRestData::with_elements(
                &particles(&local),
                &[0, 1, 2],
                &BTreeSet::new(),
                ELASTIC,
                None,
                &[],
                DirectionalMaterials {
                    local: &local,
                    families: &[VbdFiber { direction, stiffness }],
                    orthotropic: None,
                },
            )
            .is_err()
        };
        for d in [Vec3::ZERO, Vec3::Z, Vec3::NAN] {
            assert!(invalid(FiberDirection::Uniform(d), 1.0));
        }
        assert!(invalid(FiberDirection::PerTriangle(vec![]), 1.0));
        for k in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert!(invalid(FiberDirection::Uniform(Vec3::X), k));
        }
    }

    #[test]
    fn membrane_recovers_an_orthonormal_frame_from_skewed_world_edges() {
        // Translated and rotated rest triangle, with tangent edges (2,0) and (1,3).
        let points = particles(&[[5.0, -3.0, 4.0], [5.0, -1.0, 4.0], [5.0, -2.0, 7.0]]);
        let data = VbdRestData::new(&points, &[0, 1, 2], &BTreeSet::new(), ELASTIC).unwrap();
        assert!(data.hinges.is_empty());
        let [membrane] = data.membranes.as_slice() else {
            panic!("expected one membrane");
        };
        assert_eq!(membrane.particles, [0, 1, 2]);
        close(membrane.rest_area, 3.0);
        let [x0, x1, x2] = [0, 1, 2].map(|id| Vec3::from_array(points[id].position));
        let edge1 = x1 - x0;
        let edge2 = x2 - x0;
        for (column, expected) in [Vec3::Y, Vec3::Z].into_iter().enumerate() {
            // Same row access as the shader: F = [edge1, edge2] * Dm^-1.
            let f = edge1 * membrane.grad1[column] + edge2 * membrane.grad2[column];
            close(f.distance(expected), 0.0);
        }
    }

    const HINGE: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [4.0, 2.0, 1.0], // Isolated particle still needs an inertial update.
    ];
    const HINGE_INDICES: [u32; 6] = [2, 0, 1, 3, 1, 0];

    #[test]
    fn extra_spring_adds_a_conflict_between_non_mesh_neighbors() {
        let settings = ClothVbdSprings {
            mesh_edge_stiffness: None,
            extra: vec![crate::VbdSpring {
                particles: [3, 2],
                stiffness: 42.0,
                rest_length: Some(0.25),
            }],
        };
        let data = VbdRestData::with_elements(
            &particles(&HINGE),
            &HINGE_INDICES,
            &BTreeSet::new(),
            ClothVbdMaterial {
                bend: 0.0,
                ..ELASTIC
            },
            Some(&settings),
            &[],
            DirectionalMaterials::default(),
        )
        .unwrap();
        assert_eq!(data.membranes.len(), 2);
        assert!(data.hinges.is_empty());
        assert_eq!(data.springs[0].particles, [2, 3]);
        assert_eq!(data.springs[0].rest_length, 0.25);
        assert_eq!(data.offsets, [0, 2, 4, 6, 8, 8]);
        for (corner, index) in [5, 7].into_iter().enumerate() {
            assert_eq!(
                data.incidents[index],
                VbdIncident::Spring {
                    element: 0,
                    corner: corner as u32,
                }
            );
        }
        assert_eq!(data.colors.len(), 4);
        assert_eq!(data.vertices, [0, 4, 1, 2, 3]);
    }

    #[test]
    fn springs_reject_ambiguous_or_invalid_inputs() {
        let points = particles(&HINGE);
        let check = |material, mesh_edge_stiffness, extra| {
            prepare_springs(
                &points,
                &HINGE_INDICES,
                material,
                &ClothVbdSprings {
                    mesh_edge_stiffness,
                    extra,
                },
            )
        };
        let spring = crate::VbdSpring {
            particles: [1, 0],
            stiffness: 20.0,
            rest_length: None,
        };
        let none = ClothVbdMaterial::default();
        assert!(check(ELASTIC, Some(1.0), vec![]).is_err());
        assert!(check(none, Some(1.0), vec![spring]).is_err());
        let reversed = crate::VbdSpring {
            particles: [0, 1],
            ..spring
        };
        assert!(check(none, None, vec![spring, reversed]).is_err());
        for particles in [[0, 0], [0, 5]] {
            let bad = crate::VbdSpring {
                particles,
                ..spring
            };
            assert!(check(none, None, vec![bad]).is_err());
        }
        for stiffness in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(check(none, Some(stiffness), vec![]).is_err());
            let bad = crate::VbdSpring {
                stiffness,
                ..spring
            };
            assert!(check(none, None, vec![bad]).is_err());
        }
        for length in [-1.0, f32::NAN, f32::INFINITY] {
            let bad = crate::VbdSpring {
                rest_length: Some(length),
                ..spring
            };
            assert!(check(none, None, vec![bad]).is_err());
        }
    }

    #[test]
    fn incidence_gathers_each_local_corner_and_colors_the_whole_hinge() {
        let data = VbdRestData::new(
            &particles(&HINGE),
            &HINGE_INDICES,
            &BTreeSet::new(),
            ELASTIC,
        )
        .unwrap();
        let [hinge] = data.hinges.as_slice() else {
            panic!("expected one hinge");
        };
        assert_eq!(hinge.particles, [2, 3, 0, 1]);
        close(hinge.rest_edge_length, 2.0);
        close(hinge.rest_angle, std::f32::consts::FRAC_PI_2);
        assert_eq!(data.offsets, [0, 3, 6, 8, 10, 10]);
        let membrane = |element, corner| VbdIncident::Membrane { element, corner };
        let hinge = |element, corner| VbdIncident::Hinge { element, corner };
        assert_eq!(
            data.incidents,
            [
                membrane(0, 1),
                membrane(1, 2),
                hinge(0, 2), // Vertex 0
                membrane(0, 2),
                membrane(1, 1),
                hinge(0, 3), // Vertex 1
                membrane(0, 0),
                hinge(0, 0), // Vertex 2
                membrane(1, 0),
                hinge(0, 1), // Vertex 3
            ]
        );
        // Vertices 2 and 3 share no triangle or mesh edge, but must differ in color.
        let ranges: Vec<_> = data
            .colors
            .iter()
            .map(|range| (range.start, range.count))
            .collect();
        assert_eq!(ranges, [(0, 2), (2, 1), (3, 1), (4, 1)]);
        assert_eq!(data.vertices, [0, 4, 1, 2, 3]);
    }

    #[test]
    fn anchors_are_kept_in_elements_but_omitted_from_dispatch() {
        let points = particles(&HINGE);
        let data =
            VbdRestData::new(&points, &HINGE_INDICES, &BTreeSet::from([0, 3]), ELASTIC).unwrap();
        assert_eq!(data.membranes[0].particles, [2, 0, 1]);
        assert_eq!(data.hinges[0].particles, [2, 3, 0, 1]);
        assert_eq!(data.vertices, [1, 4, 2]);
        assert_eq!(data.colors.len(), 2);

        let all_pinned =
            VbdRestData::new(&points, &HINGE_INDICES, &(0..5).collect(), ELASTIC).unwrap();
        assert!(all_pinned.vertices.is_empty());
        assert!(all_pinned.colors.is_empty());
    }

    #[test]
    fn degenerate_membranes_do_not_gather_or_create_coloring_conflicts() {
        let points = particles(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1e-8, 0.0]]);
        let data = VbdRestData::new(&points, &[0, 1, 2], &BTreeSet::new(), ELASTIC).unwrap();
        assert!(data.membranes.is_empty());
        assert!(data.hinges.is_empty());
        assert_eq!(data.offsets, [0, 0, 0, 0]);
        assert!(data.incidents.is_empty());
        assert_eq!(data.vertices, [0, 1, 2]);
        assert_eq!(data.colors.len(), 1);
        assert_eq!(data.colors[0].count, 3);
    }

    #[test]
    fn disabled_hinges_do_not_require_consistent_winding() {
        let same_winding = [2, 0, 1, 3, 0, 1];
        let points = particles(&HINGE);
        let no_pins = BTreeSet::new();
        let membrane_only = ClothVbdMaterial {
            bend: 0.0,
            ..ELASTIC
        };
        let data = VbdRestData::new(&points, &same_winding, &no_pins, membrane_only).unwrap();
        assert_eq!(data.membranes.len(), 2);
        assert!(data.hinges.is_empty());
        assert_eq!(data.colors.len(), 3);
        assert!(VbdRestData::new(&points, &same_winding, &no_pins, ELASTIC).is_err());
    }

    #[test]
    fn damping_only_keeps_elements_and_color_conflicts() {
        let material = ClothVbdMaterial {
            membrane_damping: 1.0,
            bend_damping: 1.0,
            ..Default::default()
        };
        let data = VbdRestData::new(
            &particles(&HINGE),
            &HINGE_INDICES,
            &BTreeSet::new(),
            material,
        )
        .unwrap();
        assert_eq!(data.membranes.len(), 2);
        assert_eq!(data.hinges.len(), 1);
        assert_eq!(data.colors.len(), 4);
    }

    #[test]
    fn rejects_unrepresentable_rest_geometry() {
        let prepare = |points: &[[f32; 3]]| {
            VbdRestData::new(&particles(points), &[0, 1, 2], &BTreeSet::new(), ELASTIC).unwrap_err()
        };
        assert!(
            prepare(&[[f32::INFINITY, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                .contains("finite")
        );
        for scale in [1e-30, 1e30] {
            assert!(
                prepare(&[[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]])
                    .contains("f32 range")
            );
        }
    }
}
