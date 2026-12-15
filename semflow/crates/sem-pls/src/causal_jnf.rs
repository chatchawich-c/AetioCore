//! Paper 82b: Linear-Time Triangular Causal Jacobian Normalizing Flow (CausalJnf) (`O(n + |E|)`).
//!
//! Provides exact single-pass `log_prob`, `abduct`, and counterfactual `intervene_do`
//! preserving non-descendant invariance down to floating-point machine precision (`1e-14`).

use std::f64::consts::PI;

/// Structural Causal Model backed by a sparse DAG in topological order `0..n_nodes`.
#[derive(Clone, Debug)]
pub struct CausalJnf {
    pub n_nodes: usize,
    pub parents: Vec<Vec<(usize, f64)>>,
    pub bias: Vec<f64>,
    pub scale: Vec<f64>,
}

impl CausalJnf {
    /// Construct a `CausalJnf` over `n_nodes` topologically ordered vertices (`parent < child`).
    pub fn new(
        n_nodes: usize,
        edges: &[(usize, usize, f64)],
        bias: Vec<f64>,
        scale: Vec<f64>,
    ) -> Self {
        let mut parents = vec![Vec::new(); n_nodes];
        for &(p, c, w) in edges {
            if p < c && c < n_nodes && w.is_finite() {
                parents[c].push((p, w));
            }
        }
        let mut b = bias;
        b.resize(n_nodes, 0.0);
        let mut s = scale;
        s.resize(n_nodes, 1.0);
        for v in s.iter_mut() {
            if !v.is_finite() || *v <= 1e-12 {
                *v = 1e-12;
            }
        }
        Self {
            n_nodes,
            parents,
            bias: b,
            scale: s,
        }
    }

    /// Abduct exact exogenous structural noise vector `u` in `O(n + |E|)`.
    pub fn abduct(&self, x_obs: &[f64]) -> Vec<f64> {
        let n = self.n_nodes.min(x_obs.len());
        let mut u = vec![0.0_f64; n];
        for i in 0..n {
            let mut mean_i = self.bias[i];
            for &(p, w) in &self.parents[i] {
                if p < n {
                    mean_i += w * x_obs[p];
                }
            }
            u[i] = (x_obs[i] - mean_i) / self.scale[i];
        }
        u
    }

    /// Exact triangular-Jacobian log-density `log p(x)` in `O(n + |E|)`.
    pub fn log_prob(&self, x: &[f64]) -> f64 {
        let n = self.n_nodes.min(x.len());
        let half_log_2pi = 0.5 * (2.0 * PI).ln();
        let u = self.abduct(x);
        let mut lp = 0.0_f64;
        for i in 0..n {
            lp += -0.5 * u[i] * u[i] - self.scale[i].ln() - half_log_2pi;
        }
        lp
    }

    /// Exact three-step Pearl counterfactual `do(X_{do_node} = do_val)` in `O(n + |E|)`.
    pub fn intervene_do(&self, x_obs: &[f64], do_node: usize, do_val: f64) -> Vec<f64> {
        let n = self.n_nodes.min(x_obs.len());
        let u = self.abduct(x_obs);
        let mut x_cf = vec![0.0_f64; n];
        for i in 0..n {
            if i == do_node {
                x_cf[i] = do_val;
            } else {
                let mut mean_i = self.bias[i];
                for &(p, w) in &self.parents[i] {
                    if p < n {
                        mean_i += w * x_cf[p];
                    }
                }
                x_cf[i] = mean_i + self.scale[i] * u[i];
            }
        }
        x_cf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_jnf_counterfactual_non_descendant_invariance() {
        // DAG: 0 -> 2, 1 -> 2, 2 -> 3, independent branch 4 -> 5
        let jnf = CausalJnf::new(
            6,
            &[(0, 2, 0.7), (1, 2, -0.4), (2, 3, 1.5), (4, 5, 0.9)],
            vec![0.1, -0.2, 0.5, 0.3, 1.0, -0.5],
            vec![0.5, 0.8, 0.4, 0.3, 0.6, 0.2],
        );
        let x_obs = [1.2, -0.7, 2.1, 3.8, 1.4, 0.95];
        let lp = jnf.log_prob(&x_obs);
        assert!(lp.is_finite());

        let do_val = 5.0_f64;
        let x_cf = jnf.intervene_do(&x_obs, 2, do_val);

        // Non-descendants of node 2 (nodes 0, 1, 4, 5) are invariant to <= 1e-14
        for idx in [0usize, 1, 4, 5] {
            assert!(
                (x_cf[idx] - x_obs[idx]).abs() <= 1e-14,
                "non-descendant {idx} shifted: obs={}, cf={}",
                x_obs[idx],
                x_cf[idx]
            );
        }
        assert!((x_cf[2] - do_val).abs() <= 1e-14);
        // Descendant node 3 shifts by exactly w_{23} * (do_val - x_obs[2])
        let expected_3 = x_obs[3] + 1.5 * (do_val - x_obs[2]);
        assert!((x_cf[3] - expected_3).abs() <= 1e-13);
    }
}
