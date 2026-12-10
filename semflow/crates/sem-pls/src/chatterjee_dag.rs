//! Scale-Free Asymmetric Rank Causal Discovery (Chatterjee xi_n + Azadkia-Chatterjee T_n).

use core_nonparam::chatterjee::{asymmetric_orientation, azadkia_chatterjee_tn, chatterjee_xi};
use core_nonparam::eval_stats::{kendall_tau_b, spearman_rho};

#[derive(Debug, Clone)]
pub struct DirectedEdgeScore {
    pub from: usize,
    pub to: usize,
    pub xi_forward: f64,
    pub delta_xi: f64,
    pub cond_tn: f64,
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

pub fn rank_dependence_pair(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64) {
    (
        chatterjee_xi(x, y),
        asymmetric_orientation(x, y),
        spearman_rho(x, y),
        kendall_tau_b(x, y),
    )
}
