//! Connected graph hierarchy for tinyNeDO v3, following `mesh.js` at
//! wrong-nebula/tinyNeDO d191873e9884e951caafde9fc64914d63d9a00c0 (Apache-2.0).

const CLUSTER_SIZE: usize = 16;

#[derive(Clone, Debug)]
pub(crate) struct TinyNedoGraph {
    /// Sorted fine 1-rings, including the vertex itself (even for hard pins).
    pub rows: Vec<u32>,
    pub neighbors: Vec<u32>,
    /// Vertex -> cluster; reciprocal vertex count per cluster.
    pub cluster_id: Vec<u32>,
    pub cluster_inv: Vec<f32>,
    pub coarse_rows: Vec<u32>,
    pub coarse_neighbors: Vec<u32>,
    /// Cluster -> supercluster; reciprocal cluster count per supercluster.
    pub super_id: Vec<u32>,
    pub super_inv: Vec<f32>,
    pub super_rows: Vec<u32>,
    pub super_neighbors: Vec<u32>,
}

/// CSR at one level. Sorting rows before coarsening fixes the BFS visit order.
struct Adjacency {
    rows: Vec<u32>,
    neighbors: Vec<u32>,
}

impl Adjacency {
    fn from_lists(lists: Vec<Vec<u32>>) -> Result<Self, String> {
        let mut rows = Vec::with_capacity(lists.len() + 1);
        let mut neighbors = Vec::new();
        rows.push(0);
        for (node, mut list) in lists.into_iter().enumerate() {
            list.push(node as u32);
            list.sort_unstable();
            list.dedup();
            neighbors.extend(list);
            let end = u32::try_from(neighbors.len())
                .map_err(|_| "tinyNeDO neighbor count exceeds u32")?;
            rows.push(end);
        }
        Ok(Self { rows, neighbors })
    }

    fn ring(&self, node: usize) -> &[u32] {
        &self.neighbors[self.rows[node] as usize..self.rows[node + 1] as usize]
    }
}

struct Partition {
    ids: Vec<u32>,
    inverse_sizes: Vec<f32>,
    graph: Adjacency,
}

fn coarsen(graph: &Adjacency) -> Result<Partition, String> {
    let node_count = graph.rows.len() - 1;
    let mut ids = vec![u32::MAX; node_count];
    let mut inverse_sizes = Vec::new();
    let mut queue = Vec::with_capacity(CLUSTER_SIZE);
    for seed in 0..node_count {
        if ids[seed] != u32::MAX {
            continue;
        }
        let cluster = inverse_sizes.len() as u32;
        ids[seed] = cluster;
        queue.clear();
        queue.push(seed);
        let mut head = 0;
        while head < queue.len() && queue.len() < CLUSTER_SIZE {
            for &neighbor in graph.ring(queue[head]) {
                let next = neighbor as usize;
                if ids[next] == u32::MAX {
                    ids[next] = cluster;
                    queue.push(next);
                    if queue.len() == CLUSTER_SIZE {
                        break;
                    }
                }
            }
            head += 1;
        }
        inverse_sizes.push(1.0 / queue.len() as f32);
    }

    // Every fine edge has both directions, so mapping its endpoints preserves symmetry.
    let mut lists = vec![Vec::new(); inverse_sizes.len()];
    for (node, &cluster) in ids.iter().enumerate() {
        for &neighbor in graph.ring(node) {
            let other = ids[neighbor as usize];
            if other != cluster {
                lists[cluster as usize].push(other);
            }
        }
    }
    Ok(Partition {
        ids,
        inverse_sizes,
        graph: Adjacency::from_lists(lists)?,
    })
}

impl TinyNedoGraph {
    /// Both the particle count and triangle indices have been validated by `prepare_mesh`.
    pub(super) fn new(vertex_count: usize, indices: &[u32]) -> Result<Self, String> {
        if vertex_count == 0 {
            return Err("tinyNeDO requires at least one particle".into());
        }
        let mut lists = vec![Vec::new(); vertex_count];
        for tri in indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                lists[a as usize].push(b);
                lists[b as usize].push(a);
            }
        }
        let fine = Adjacency::from_lists(lists)?;
        let coarse = coarsen(&fine)?;
        let supers = coarsen(&coarse.graph)?;
        Ok(Self {
            rows: fine.rows,
            neighbors: fine.neighbors,
            cluster_id: coarse.ids,
            cluster_inv: coarse.inverse_sizes,
            coarse_rows: coarse.graph.rows,
            coarse_neighbors: coarse.graph.neighbors,
            super_id: supers.ids,
            super_inv: supers.inverse_sizes,
            super_rows: supers.graph.rows,
            super_neighbors: supers.graph.neighbors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tinynedo_rows_include_self_and_clusters_never_cross_disconnected_components() {
        let graph = TinyNedoGraph::new(5, &[4, 0, 2, 2, 4, 0]).unwrap();
        assert_eq!(graph.rows, [0, 3, 4, 7, 8, 11]);
        assert_eq!(graph.neighbors, [0, 2, 4, 1, 0, 2, 4, 3, 0, 2, 4]);
        assert_eq!(graph.cluster_id, [0, 1, 0, 2, 0]);
        assert_eq!(graph.cluster_inv, [1.0 / 3.0, 1.0, 1.0]);
        assert_eq!(graph.coarse_rows, [0, 1, 2, 3]);
        assert_eq!(graph.coarse_neighbors, [0, 1, 2]);
        assert_eq!(graph.super_id, [0, 1, 2]);
        assert_eq!(graph.super_inv, [1.0; 3]);
    }

    #[test]
    fn tinynedo_strip_coarsens_twice_using_actual_member_counts() {
        // Reverse the face order; BFS visits sorted neighbors, not triangle insertion order.
        let indices: Vec<_> = (0..271).rev().flat_map(|i| [i + 2, i + 1, i]).collect();
        let graph = TinyNedoGraph::new(273, &indices).unwrap();
        let expected_ids: Vec<_> = (0..273).map(|i| i / 16).collect();
        assert_eq!(graph.cluster_id, expected_ids);
        assert_eq!(&graph.cluster_inv[..17], &[1.0 / 16.0; 17]);
        assert_eq!(graph.cluster_inv[17], 1.0);
        assert_eq!(&graph.super_id[..16], &[0; 16]);
        assert_eq!(&graph.super_id[16..], &[1, 1]);
        assert_eq!(graph.super_inv, [1.0 / 16.0, 0.5]);
        assert_eq!(graph.super_rows, [0, 2, 4]);
        assert_eq!(graph.super_neighbors, [0, 1, 0, 1]);
    }
}
