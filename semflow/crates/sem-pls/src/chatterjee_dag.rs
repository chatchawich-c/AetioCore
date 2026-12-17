//! Scale-Free Asymmetric Rank Causal Discovery (Chatterjee xi_n + Azadkia-Chatterjee T_n)
//! and MODWT Multi-Scale Causal Feedback Separation (Paper 120).

use core_nonparam::chatterjee::{asymmetric_orientation, azadkia_chatterjee_tn, chatterjee_xi};
use core_nonparam::eval_stats::{kendall_tau_b, spearman_rho};
use core_ops::CoreOpsError;
use core_wavelet::modwt::{ModwtBank, ModwtFamily};
use core_wavelet::MultiScaleBank;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct DirectedEdgeScore {
    pub from: usize,
    pub to: usize,
    pub xi_forward: f64,
    pub delta_xi: f64,
    pub cond_tn: f64,
}

/// Complete rank causal DAG with explicit parent adjacency lists and topological vertex ordering.
#[derive(Debug, Clone)]
pub struct RankDagDiscovery {
    pub n_vars: usize,
    pub edges: Vec<DirectedEdgeScore>,
    pub parents: Vec<Vec<usize>>,
    pub topo_order: Vec<usize>,
}

/// Per-time-scale DAG discovered on an orthonormal MODWT band (`D_1..D_J` or smooth `S_J`).
#[derive(Debug, Clone)]
pub struct ScaleSeparatedDag {
    pub scale_label: String,
    pub dag: RankDagDiscovery,
}

/// Discover scale-free directed causal edges among columns `cols[var][row]` using Chatterjee xi_n,
/// asymmetric orientation `Delta_xi`, and conditional pruning `T_n`.
pub fn discover_rank_dag(
    cols: &[Vec<f64>],
    xi_threshold: f64,
    tn_threshold: f64,
) -> Vec<DirectedEdgeScore> {
    let p = cols.len();
    let mut edges = Vec::new();
    for i in 0..p {
        for j in (i + 1)..p {
            let xi_ij = chatterjee_xi(&cols[i], &cols[j]);
            let xi_ji = chatterjee_xi(&cols[j], &cols[i]);
            let (src, dst, xi_fwd, delta) = if xi_ij >= xi_ji {
                (i, j, xi_ij, xi_ij - xi_ji)
            } else {
                (j, i, xi_ji, xi_ji - xi_ij)
            };
            if xi_fwd >= xi_threshold {
                let cond_refs: Vec<&[f64]> = (0..p)
                    .filter(|&k| k != src && k != dst)
                    .take(2)
                    .map(|k| cols[k].as_slice())
                    .collect();
                let tn = azadkia_chatterjee_tn(&cols[dst], &cols[src], &cond_refs);
                if tn >= tn_threshold {
                    edges.push(DirectedEdgeScore {
                        from: src,
                        to: dst,
                        xi_forward: xi_fwd,
                        delta_xi: delta,
                        cond_tn: tn,
                    });
                }
            }
        }
    }
    edges
}

/// Compute acyclic `parents[node]` adjacency lists and `topo_order: Vec<usize>` from directed edges
/// using Kahn's algorithm with greedy weakest-`delta_xi` cycle breaking when needed.
pub fn build_acyclic_topology(
    n_vars: usize,
    mut candidate_edges: Vec<DirectedEdgeScore>,
) -> RankDagDiscovery {
    // Sort strongest-first so weak edges are pruned first if any cycle appears
    candidate_edges.sort_by(|a, b| {
        b.delta_xi
            .total_cmp(&a.delta_xi)
            .then_with(|| b.cond_tn.total_cmp(&a.cond_tn))
    });

    let mut active: Vec<DirectedEdgeScore> = candidate_edges;
    loop {
        let mut indeg = vec![0usize; n_vars];
        let mut adj = vec![Vec::<usize>::new(); n_vars];
        for e in &active {
            if e.from < n_vars && e.to < n_vars && e.from != e.to {
                indeg[e.to] += 1;
                adj[e.from].push(e.to);
            }
        }
        let mut q = VecDeque::new();
        for (v, &deg) in indeg.iter().enumerate() {
            if deg == 0 {
                q.push_back(v);
            }
        }
        let mut topo_order = Vec::with_capacity(n_vars);
        while let Some(u) = q.pop_front() {
            topo_order.push(u);
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    q.push_back(v);
                }
            }
        }
        if topo_order.len() == n_vars {
            let mut parents = vec![Vec::new(); n_vars];
            for e in &active {
                if e.from < n_vars && e.to < n_vars && e.from != e.to {
                    parents[e.to].push(e.from);
                }
            }
            return RankDagDiscovery {
                n_vars,
                edges: active,
                parents,
                topo_order,
            };
        }
        // Remove weakest remaining edge participating in remaining cyclic nodes
        let mut cyclic = vec![false; n_vars];
        for (v, &deg) in indeg.iter().enumerate() {
            if deg > 0 {
                cyclic[v] = true;
            }
        }
        if let Some(pos) = active.iter().rposition(|e| {
            cyclic.get(e.from).copied().unwrap_or(false)
                && cyclic.get(e.to).copied().unwrap_or(false)
        }) {
            active.remove(pos);
        } else if !active.is_empty() {
            active.pop();
        } else {
            return RankDagDiscovery {
                n_vars,
                edges: Vec::new(),
                parents: vec![Vec::new(); n_vars],
                topo_order: (0..n_vars).collect(),
            };
        }
    }
}

/// Discover rank causal DAG returning explicit `topo_order: Vec<usize>` and `parents` adjacency lists.
pub fn discover_rank_dag_with_topology(
    cols: &[Vec<f64>],
    xi_threshold: f64,
    tn_threshold: f64,
) -> RankDagDiscovery {
    let edges = discover_rank_dag(cols, xi_threshold, tn_threshold);
    build_acyclic_topology(cols.len(), edges)
}

/// Paper 120: Separate feedback cycles across time scales using shift-invariant circular MODWT
/// (`D_1..D_J` high-frequency bands + smooth `S_J` trend band), returning an acyclic
/// [`RankDagDiscovery`] per scale band.
pub fn discover_scale_separated_dags(
    cols: &[Vec<f64>],
    family: ModwtFamily,
    levels: usize,
    xi_threshold: f64,
    tn_threshold: f64,
) -> Result<Vec<ScaleSeparatedDag>, CoreOpsError> {
    let p = cols.len();
    if p == 0 || levels == 0 {
        return Err(CoreOpsError::InvalidDimension);
    }
    let n = cols[0].len();
    if n < 2 || cols.iter().any(|c| c.len() != n) {
        return Err(CoreOpsError::InvalidDimension);
    }

    let bank = ModwtBank { family, levels };
    let mut scratch = vec![0.0_f64; bank.min_scratch_len(n)];
    // bands[scale_idx][var_idx][sample_idx], where 0..levels are D_1..D_J and levels is S_J
    let mut bands = vec![vec![vec![0.0_f64; n]; p]; levels + 1];

    for var_idx in 0..p {
        let mut detail_storage = vec![vec![0.0_f64; n]; levels];
        let mut detail_slices: Vec<&mut [f64]> = detail_storage
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect();
        let mut approx = vec![0.0_f64; n];
        bank.analyze_scales(
            &cols[var_idx],
            &mut detail_slices,
            &mut approx,
            &mut scratch,
        )?;
        for j in 0..levels {
            bands[j][var_idx].copy_from_slice(&detail_storage[j]);
        }
        bands[levels][var_idx].copy_from_slice(&approx);
    }

    let mut out = Vec::with_capacity(levels + 1);
    for (s_idx, scale_cols) in bands.iter().enumerate() {
        let label = if s_idx < levels {
            format!("D{}", s_idx + 1)
        } else {
            format!("S{}", levels)
        };
        let dag = discover_rank_dag_with_topology(scale_cols, xi_threshold, tn_threshold);
        out.push(ScaleSeparatedDag {
            scale_label: label,
            dag,
        });
    }
    Ok(out)
}

pub fn rank_dependence_pair(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64) {
    (
        chatterjee_xi(x, y),
        asymmetric_orientation(x, y),
        spearman_rho(x, y),
        kendall_tau_b(x, y),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chatterjee_topology_and_modwt_scale_separated_dags() {
        // SEED = 42 multi-scale system separating fast oscillation (X0 -> X1 on D1)
        // from slow nonlinear structural drift (X1_slow -> X0_slow / X2 on S2)
        let n = 128usize;
        let mut x0 = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut x2 = Vec::with_capacity(n);
        let mut state: u64 = 42;
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for t in 0..n {
            let tf = t as f64;
            // Fast alternating driver cleanly captured in D1 + smooth low-freq envelope in S2
            let slow = 2.0 * (2.0 * std::f64::consts::PI * tf / 64.0).sin();
            let fast = if t % 2 == 0 { 1.0 } else { -1.0 } * (1.2 + 0.1 * next_u());
            let v0 = slow + fast;
            let v1 = 0.8 * fast * fast.signum() + 0.3 * slow * slow + 0.01 * next_u();
            let v2 = slow + 0.4 * v1 + 0.01 * next_u();
            x0.push(v0);
            x1.push(v1);
            x2.push(v2);
        }
        let cols = vec![x0, x1, x2];

        // 1) Explicit topo_order & parents adjacency lists
        let raw_dag = discover_rank_dag_with_topology(&cols, 0.1, 0.05);
        assert_eq!(raw_dag.topo_order.len(), 3);
        let mut seen = raw_dag.topo_order.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2]);
        assert_eq!(raw_dag.parents.len(), 3);

        // Verify topological invariant: every parent appears strictly before child in topo_order
        let mut pos = [0usize; 3];
        for (idx, &v) in raw_dag.topo_order.iter().enumerate() {
            pos[v] = idx;
        }
        for (child, plist) in raw_dag.parents.iter().enumerate() {
            for &par in plist {
                assert!(
                    pos[par] < pos[child],
                    "Cycle detected in parents/topo_order"
                );
            }
        }

        // 2) Paper 120: MODWT scale-separated DAG discovery returns D1, D2, S2 acyclic DAGs
        let multi = discover_scale_separated_dags(&cols, ModwtFamily::D4, 2, 0.15, 0.05).unwrap();
        assert_eq!(multi.len(), 3);
        assert_eq!(multi[0].scale_label, "D1");
        assert_eq!(multi[1].scale_label, "D2");
        assert_eq!(multi[2].scale_label, "S2");
        for sd in &multi {
            assert_eq!(sd.dag.topo_order.len(), 3);
            assert!(
                !sd.dag.edges.is_empty(),
                "Expected causal edges on scale {}",
                sd.scale_label
            );
        }
    }
}
