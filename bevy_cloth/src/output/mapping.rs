//! Optional split render surface. The solver and its CSR stay in particle order.

use bevy::{
    mesh::{PrimitiveTopology, VertexAttributeValues},
    prelude::*,
};
use bytemuck::{Pod, Zeroable};

/// Add alongside `Cloth` at spawn to redirect GPU output to a separate `Mesh3d`.
/// Both meshes must be loaded, indexed triangle lists in matching face order.
/// The target needs a unique, uncompressed mesh with authored normals and tangents.
/// Its transform can move; mesh handles, topology and this mapping are immutable.
#[derive(Component, Clone)]
pub struct ClothRenderMap {
    pub target: Entity,
    /// Simulation world to presentation world (e.g. metres to scene units).
    pub world_from_simulation: Mat4,
    /// One particle ID for each vertex of the target, including duplicates.
    pub render_to_particle: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedRenderMap {
    pub target: Entity,
    pub mesh: AssetId<Mesh>,
    pub world_from_simulation: Mat4,
    pub(super) vertices: Vec<SplitVertex>,
}

/// Three 16-byte rows. The tangent sign already lives in the target mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct SplitVertex {
    axis: [f32; 3],
    particle: u32,
    normal: [f32; 3],
    _pad: f32,
    tangent: [f32; 3],
    _pad2: f32,
}

impl ClothRenderMap {
    pub(crate) fn prepare(
        &self,
        source: &Mesh,
        target: &Mesh,
        mesh: AssetId<Mesh>,
    ) -> Result<PreparedRenderMap, &'static str> {
        let ids = &self.render_to_particle;
        let matrix = self.world_from_simulation;
        if matrix.row(3) != Vec4::W || !matrix.inverse().is_finite() {
            return Err("invalid presentation transform");
        }
        let mut attrs = target
            .try_attributes()
            .map_err(|_| "split output needs a CPU-readable mesh")?;
        let positions = target
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(VertexAttributeValues::as_float3)
            .ok_or("missing split positions")?;
        let normals = target
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(VertexAttributeValues::as_float3)
            .ok_or("missing split normals")?;
        let Some(VertexAttributeValues::Float32x4(tangents)) =
            target.attribute(Mesh::ATTRIBUTE_TANGENT)
        else {
            return Err("missing split tangents");
        };
        if ids.is_empty()
            || ids.len() > u32::MAX as usize
            || attrs.any(|(_, values)| values.len() != ids.len())
        {
            return Err("split vertex count mismatch");
        }
        let mut points = vec![None; source.count_vertices()];
        for (&p, &id) in positions.iter().zip(ids) {
            let slot = points.get_mut(id as usize).ok_or("invalid particle ID")?;
            if *slot.get_or_insert(p) != p {
                return Err("split positions disagree");
            }
        }
        let points: Vec<_> = points
            .into_iter()
            .map(|p| p.map(Vec3::from_array).ok_or("unused particle"))
            .collect::<Result<_, _>>()?;
        let indices = source.indices().ok_or("missing particle indices")?;
        let render = target.indices().ok_or("missing split indices")?;
        if target.primitive_topology() != PrimitiveTopology::TriangleList
            || render.len() != indices.len()
            || render
                .iter()
                .zip(indices.iter())
                .any(|(i, j)| ids.get(i).copied() != Some(j as u32))
        {
            return Err("split topology mismatch");
        }
        // Measure the rest axis in authored local space, before pins move particles.
        let mut axes = vec![Vec3::ZERO; points.len()];
        let mut faces = indices.iter();
        while let (Some(a), Some(b), Some(c)) = (faces.next(), faces.next(), faces.next()) {
            let area = (points[b] - points[a]).cross(points[c] - points[a]);
            for i in [a, b, c] {
                axes[i] += area;
            }
        }
        for axis in &mut axes {
            *axis = axis.try_normalize().ok_or("degenerate split rest axis")?;
        }
        let mut vertices = Vec::with_capacity(ids.len());
        for ((&particle, &normal), &t) in ids.iter().zip(normals).zip(tangents) {
            let tangent = Vec4::from_array(t);
            if Vec3::from_array(normal).try_normalize().is_none()
                || tangent.truncate().try_normalize().is_none()
                || !tangent.w.is_finite()
            {
                return Err("invalid split frame");
            }
            vertices.push(SplitVertex {
                axis: axes[particle as usize].to_array(),
                particle,
                normal,
                _pad: 0.,
                tangent: tangent.truncate().to_array(),
                _pad2: 0.,
            });
        }
        Ok(PreparedRenderMap {
            target: self.target,
            mesh,
            world_from_simulation: self.world_from_simulation,
            vertices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::Indices;

    #[test]
    fn split_rejects_wrong_counts_ids_winding_and_frames() {
        let positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE];
        let source = Mesh::new(PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_indices(Indices::U32(vec![0, 1, 2, 2, 1, 3]));
        let mut target = source
            .clone()
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE, Vec3::Y],
            )
            .with_inserted_indices(Indices::U16(vec![0, 1, 2, 4, 1, 3]))
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![Vec3::Z; 5])
            .with_inserted_attribute(Mesh::ATTRIBUTE_TANGENT, vec![Vec4::X; 5]);
        let check = |target: &Mesh, ids| {
            ClothRenderMap {
                target: Entity::PLACEHOLDER,
                world_from_simulation: Mat4::IDENTITY,
                render_to_particle: ids,
            }
            .prepare(&source, target, AssetId::default())
            .err()
        };
        let valid = || vec![0, 1, 2, 3, 2];
        assert_eq!(check(&target, valid()), None);
        for (ids, expected) in [
            (vec![0, 1, 2, 3], "split vertex count mismatch"),
            (vec![0, 1, 2, 3, 4], "invalid particle ID"),
            (vec![0, 1, 2, 3, 1], "split positions disagree"),
            (vec![1, 0, 2, 3, 2], "split topology mismatch"),
        ] {
            assert_eq!(check(&target, ids), Some(expected));
        }
        target.insert_indices(Indices::U16(vec![0, 1, 2, 1, 4, 3]));
        assert_eq!(check(&target, valid()), Some("split topology mismatch"));
        target.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
        assert_eq!(check(&target, valid()), Some("missing split tangents"));
    }
}
