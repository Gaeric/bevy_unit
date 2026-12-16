//! Preflight the shape, address space and fixed-point pools used by the v3 kernels.

use crate::prepare::TinyNedoGraph;

use super::{FP32_WEIGHTS, WIDTH, WORKGROUP};

// The largest shared allocation is Reduce's peak, free count and square sum.
const SHARED_BYTES: u32 = 3 * WORKGROUP * 4;

pub(super) struct Shape {
    pub vertices: u32,
    pub clusters: u32,
    pub supers: u32,
}

fn validate_csr(name: &str, nodes: usize, rows: &[u32], neighbors: &[u32]) -> Result<(), String> {
    let entries = u32::try_from(neighbors.len()).map_err(|_| format!("{name} CSR exceeds u32"))?;
    if rows.len().checked_sub(1) != Some(nodes)
        || rows.first() != Some(&0)
        || rows.last() != Some(&entries)
        || rows.windows(2).any(|pair| pair[0] > pair[1])
        || neighbors.iter().any(|&id| id as usize >= nodes)
    {
        return Err(format!("invalid tinyNeDO {name} CSR for {nodes} nodes"));
    }
    Ok(())
}

fn validate_partition(
    name: &str,
    ids: &[u32],
    inverse: &[f32],
    max_group: u32,
) -> Result<(), String> {
    if inverse.is_empty() || inverse.len() > ids.len() {
        return Err(format!("invalid tinyNeDO {name} count"));
    }
    let mut counts = vec![0u32; inverse.len()];
    for &id in ids {
        let count = counts
            .get_mut(id as usize)
            .ok_or_else(|| format!("invalid tinyNeDO {name} id {id}"))?;
        *count += 1;
    }
    for (id, (&count, &inv)) in counts.iter().zip(inverse).enumerate() {
        if count == 0 || inv != 1.0 / count as f32 {
            return Err(format!(
                "invalid tinyNeDO {name} {id} reciprocal size for {count} members"
            ));
        }
        if count > max_group {
            return Err(format!(
                "tinyNeDO {name} {id} exceeds safe i32 pool size {max_group}"
            ));
        }
    }
    Ok(())
}

impl Shape {
    pub(super) fn checked(graph: &TinyNedoGraph, limits: &wgpu::Limits) -> Result<Self, String> {
        // Update uses 8 storage bindings. The highest binding index is Pool's 15.
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_uniform_buffers_per_shader_stage < 1
            || (limits.max_buffers_and_acceleration_structures_per_shader_stage != 0
                && limits.max_buffers_and_acceleration_structures_per_shader_stage < 9)
            || limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < 16
            || limits.max_compute_workgroup_storage_size < SHARED_BYTES
            || limits.max_uniform_buffer_binding_size < 16
            || limits.max_compute_workgroup_size_x < WORKGROUP
            || limits.max_compute_invocations_per_workgroup < WORKGROUP
        {
            return Err(format!(
                "tinyNeDO needs bindings 0..15, 8 storage buffers + 1 uniform, 64 lanes and {SHARED_BYTES} bytes of workgroup storage"
            ));
        }

        // All three pools sum round(value * 4096) in i32. LayerNorm over 32
        // channels bounds an unscaled component by sqrt(32) < 6. With the
        // pinned encoder gamma/beta, |v| < 10. Coarse1 averages v and applies
        // a weight column (max L1 < 6.14), bias (< .14) and SiLU: |h| < 64.
        // Reserve one rounding unit per contributor, even for the global pool
        // which actually rounds only once per workgroup. These conservative
        // caps also keep all node*WIDTH offsets and the reduce stride in u32.
        let safe_count = |amplitude: u32| i32::MAX as u32 / (4096 * amplitude + 1);
        let n = graph.cluster_id.len();
        if n == 0 || n > safe_count(6) as usize {
            return Err(format!(
                "tinyNeDO vertex count {n} outside 1..={} (safe i32 global pool)",
                safe_count(6)
            ));
        }
        let c = graph.cluster_inv.len();
        if graph.super_id.len() != c {
            return Err("tinyNeDO requires one super id per cluster".into());
        }
        validate_partition(
            "cluster",
            &graph.cluster_id,
            &graph.cluster_inv,
            safe_count(10),
        )?;
        validate_partition(
            "supercluster",
            &graph.super_id,
            &graph.super_inv,
            safe_count(64),
        )?;
        let s = graph.super_inv.len();
        validate_csr("fine", n, &graph.rows, &graph.neighbors)?;
        validate_csr("coarse", c, &graph.coarse_rows, &graph.coarse_neighbors)?;
        validate_csr("super", s, &graph.super_rows, &graph.super_neighbors)?;
        let shape = Self {
            vertices: n as u32,
            clusters: c as u32,
            supers: s as u32,
        };

        // Each hop covers two nodes per workgroup; supers never outnumber clusters.
        let largest_dispatch = shape
            .vertices
            .max(shape.clusters * WIDTH)
            .div_ceil(WORKGROUP);
        if largest_dispatch > limits.max_compute_workgroups_per_dimension {
            return Err(format!(
                "tinyNeDO needs {largest_dispatch} workgroups along X, limit {}",
                limits.max_compute_workgroups_per_dimension
            ));
        }
        // C and S cannot exceed N. All other scratch, id and row-pointer
        // buffers fit in the fine feature tensor, including tiny graphs.
        let largest_buffer = [
            FP32_WEIGHTS.len() as u64,
            n as u64 * u64::from(WIDTH) * 4,
            graph.neighbors.len() as u64 * 4,
            graph.coarse_neighbors.len() as u64 * 4,
            graph.super_neighbors.len() as u64 * 4,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if largest_buffer > max_bytes {
            return Err(format!(
                "tinyNeDO needs a {largest_buffer}-byte storage binding, limit {max_bytes}"
            ));
        }
        Ok(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neural_preflight_accounts_for_hop_width_and_device_limits() {
        // C=67, S=5: coarse hops need 34 groups, super hops only need 3.
        let mut graph = TinyNedoGraph {
            rows: vec![0; 68],
            neighbors: vec![],
            cluster_id: (0..67).collect(),
            cluster_inv: vec![1.0; 67],
            coarse_rows: vec![0; 68],
            coarse_neighbors: vec![],
            super_id: (0..67).map(|i| i / 16).collect(),
            super_inv: vec![1.0 / 16.0, 1.0 / 16.0, 1.0 / 16.0, 1.0 / 16.0, 1.0 / 3.0],
            super_rows: vec![0; 6],
            super_neighbors: vec![],
        };
        let mut limits = wgpu::Limits::default();
        limits.max_compute_workgroups_per_dimension = 34;
        assert!(Shape::checked(&graph, &limits).is_ok());
        limits.max_compute_workgroups_per_dimension = 33;
        assert!(Shape::checked(&graph, &limits).is_err());
        limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = FP32_WEIGHTS.len() as u64 - 1;
        assert!(Shape::checked(&graph, &limits).is_err());
        limits = wgpu::Limits::default();
        limits.max_compute_workgroup_storage_size = SHARED_BYTES - 1;
        assert!(Shape::checked(&graph, &limits).is_err());
        // Synthetic oversized clusters exercise the fine dispatch limit. The
        // production builder caps membership at 16, so coarse normally dominates.
        graph.cluster_id = (0..67 * 64).map(|i| i / 64).collect();
        graph.cluster_inv.fill(1.0 / 64.0);
        graph.rows.resize(67 * 64 + 1, 0);
        limits.max_compute_workgroup_storage_size = SHARED_BYTES;
        limits.max_compute_workgroups_per_dimension = 67;
        assert!(Shape::checked(&graph, &limits).is_ok());
        limits.max_compute_workgroups_per_dimension = 66;
        assert!(Shape::checked(&graph, &limits).is_err());
        graph.super_id[66] = 67;
        assert!(Shape::checked(&graph, &wgpu::Limits::default()).is_err());
    }
}
