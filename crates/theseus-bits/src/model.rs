//! The vertical-slice MLP (32 -> 64 -> 8, tanh, softmax-CE) on flat vectors.
//!
//! Parameters and gradients are one `Vec<f32>` in canonical tensor order
//! w1 [32,64], b1 [64], w2 [64,8], b2 [8]; matrices are row-major, in x out.

use crate::kernels::{chain, gemm, sum8, Layout};
use crate::math::{log_ref, softmax_exp, tanh_bwd, tanh_slice};
use crate::{assert_mxcsr, data, gpt, Kernel};

pub const D_IN: usize = 32;
pub const D_HIDDEN: usize = 64;
pub const D_OUT: usize = 8;

/// (name, element count) of every tensor, in canonical order.
pub const TENSORS: [(&str, usize); 4] = [("w1", D_IN * D_HIDDEN), ("b1", D_HIDDEN), ("w2", D_HIDDEN * D_OUT), ("b2", D_OUT)];
pub const N_PARAMS: usize = D_IN * D_HIDDEN + D_HIDDEN + D_HIDDEN * D_OUT + D_OUT;

/// The model named by R. Everything outside this crate sees it only as a list
/// of named tensors in canonical order, one flat parameter vector and a shard
/// gradient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arch {
    Mlp,
    Gpt(gpt::Config),
}

impl Arch {
    /// (name, shape) of every tensor, in canonical order (SPEC 5.1, 5.2).
    pub fn tensors(self) -> Vec<(String, Vec<usize>)> {
        match self {
            Arch::Mlp => {
                let shapes = [vec![D_IN, D_HIDDEN], vec![D_HIDDEN], vec![D_HIDDEN, D_OUT], vec![D_OUT]];
                TENSORS.iter().zip(shapes).map(|((name, _), shape)| (name.to_string(), shape)).collect()
            }
            Arch::Gpt(c) => c.tensors(),
        }
    }

    /// Element counts of the tensors, in the same order.
    pub fn lens(self) -> Vec<usize> {
        self.tensors().iter().map(|(_, shape)| shape.iter().product()).collect()
    }

    pub fn n_params(self) -> usize {
        match self {
            Arch::Mlp => N_PARAMS,
            Arch::Gpt(c) => c.n_params(),
        }
    }

    /// The parameters of S0.
    pub fn init(self, seed: u64) -> Vec<f32> {
        match self {
            Arch::Mlp => init_params(seed),
            Arch::Gpt(c) => c.init_params(seed),
        }
    }
}

/// Splits a flat parameter or gradient vector into its tensors.
pub fn tensors(flat: &[f32]) -> [&[f32]; 4] {
    assert_eq!(flat.len(), N_PARAMS);
    let mut rest = flat;
    TENSORS.map(|(_, len)| {
        let (head, tail) = rest.split_at(len);
        rest = tail;
        head
    })
}

/// Initial parameters: uniform in [-a, a) with a = 1/sqrt(fan_in) for weights,
/// zero biases. S0 is an input of the run, so any deterministic method will do.
pub fn init_params(seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(N_PARAMS);
    for (t, (name, len)) in TENSORS.iter().enumerate() {
        let fan_in = if *name == "w1" { D_IN } else { D_HIDDEN };
        let a = 1.0 / (fan_in as f32).sqrt();
        out.extend((0..*len).map(|i| {
            if name.starts_with('b') {
                return 0.0;
            }
            // Stream word 3 = 1 keeps init apart from the Feistel counters (word 3 = 0).
            let r = data::philox4x32(data::key(seed), [t as u32, i as u32, 0, 1])[0];
            let u = (r >> 8) as f32 / (1u32 << 24) as f32;
            (u + u - 1.0) * a
        }));
    }
    out
}

/// Softmax cross-entropy of one sample. Returns the loss and writes the
/// un-normalized gradient `dz = softmax(z) - onehot(y)`.
pub fn softmax_ce(z: &[f32], y: usize, dz: &mut [f32], kernel: Kernel) -> f32 {
    assert!(y < z.len() && dz.len() == z.len());
    let mu = z[1..].iter().fold(z[0], |mu, &v| if v > mu { v } else { mu });
    let shifted: Vec<f32> = z.iter().map(|&v| v - mu).collect();
    softmax_exp(&shifted, dz, kernel);
    let sigma = sum8(dz, kernel);
    for (j, d) in dz.iter_mut().enumerate() {
        *d = *d / sigma - if j == y { 1.0 } else { 0.0 };
    }
    (mu + log_ref(sigma)) - z[y]
}

/// Gradient, loss sum and token count of one shard, samples taken in order.
/// `x` holds n rows of `D_IN` features; `y` holds n labels.
pub fn shard_grad(params: &[f32], x: &[f32], y: &[u32], kernel: Kernel, threads: usize) -> (Vec<f32>, f32, u32) {
    shard_grad_traced(params, x, y, kernel, threads, &mut |_, _| {})
}

/// `shard_grad`, reporting every op output to `op` in program order.
pub fn shard_grad_traced(
    params: &[f32],
    x: &[f32],
    y: &[u32],
    kernel: Kernel,
    threads: usize,
    op: &mut dyn FnMut(&str, &[f32]),
) -> (Vec<f32>, f32, u32) {
    assert_mxcsr();
    assert_eq!(x.len(), y.len() * D_IN);

    #[cfg(feature = "inject-microbatch")]
    if threads > 1 && y.len() > 1 {
        // NC-15: two microbatches, each summed from zero, then added.
        let half = y.len() / 2;
        let (mut g, l0, n0) = shard_grad(params, &x[..half * D_IN], &y[..half], kernel, 1);
        let (g1, l1, n1) = shard_grad(params, &x[half * D_IN..], &y[half..], kernel, 1);
        g.iter_mut().zip(g1).for_each(|(a, b)| *a += b);
        return (g, l0 + l1, n0 + n1);
    }

    let n = y.len();
    let [w1, b1, w2, b2] = tensors(params);
    let mul = |layout, a: &[f32], b: &[f32], m, k, cols| gemm(layout, a, b, m, k, cols, threads, kernel);
    let add_bias = |m: &mut [f32], b: &[f32]| m.chunks_mut(b.len()).for_each(|row| row.iter_mut().zip(b).for_each(|(v, b)| *v += b));

    let mut h_pre = mul(Layout::Nn, x, w1, n, D_IN, D_HIDDEN);
    op("fwd.x_w1", &h_pre);
    add_bias(&mut h_pre, b1);
    op("fwd.add_b1", &h_pre);
    let mut h = vec![0.0; h_pre.len()];
    tanh_slice(&h_pre, &mut h, kernel);
    op("fwd.tanh", &h);
    let mut z = mul(Layout::Nn, &h, w2, n, D_HIDDEN, D_OUT);
    op("fwd.h_w2", &z);
    add_bias(&mut z, b2);
    op("fwd.add_b2", &z);

    let mut dz = vec![0.0; z.len()];
    let losses: Vec<f32> = (0..n)
        .map(|i| softmax_ce(&z[i * D_OUT..][..D_OUT], y[i] as usize, &mut dz[i * D_OUT..][..D_OUT], kernel))
        .collect();
    op("fwd.loss", &losses);
    op("bwd.dz", &dz);

    let dw2 = mul(Layout::Tn, &h, &dz, D_HIDDEN, n, D_OUT);
    op("bwd.dw2", &dw2);
    let dh = mul(Layout::Nt, &dz, w2, n, D_OUT, D_HIDDEN);
    op("bwd.dh", &dh);
    let dh_pre = tanh_bwd(&h, &dh);
    op("bwd.tanh", &dh_pre);
    let dw1 = mul(Layout::Tn, x, &dh_pre, D_IN, n, D_HIDDEN);
    op("bwd.dw1", &dw1);
    let columns = |m: &[f32], width: usize| (0..width).map(|j| chain(m.iter().skip(j).step_by(width).copied())).collect::<Vec<_>>();
    let db1 = columns(&dh_pre, D_HIDDEN);
    op("bwd.db1", &db1);
    let db2 = columns(&dz, D_OUT);
    op("bwd.db2", &db2);
    let loss_sum = chain(losses);
    op("loss_sum", &[loss_sum]);

    ([dw1, db1, dw2, db2].concat(), loss_sum, n as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_ce_of_equal_logits() {
        let mut dz = [0.0; 4];
        let loss = softmax_ce(&[3.0; 4], 2, &mut dz, Kernel::Avx2);
        assert_eq!(loss.to_bits(), ((3.0 + log_ref(4.0)) - 3.0f32).to_bits());
        assert_eq!(dz, [0.25, 0.25, -0.75, 0.25]);
    }

    #[test]
    fn init_is_seeded_and_bounded() {
        let p = init_params(7);
        assert_eq!(p, init_params(7));
        assert_ne!(p, init_params(8));
        let [w1, b1, w2, b2] = tensors(&p);
        assert!(w1.iter().all(|v| v.abs() <= 1.0 / 32f32.sqrt()) && w2.iter().all(|v| v.abs() <= 0.125));
        assert!(b1.iter().chain(b2).all(|&v| v == 0.0));
    }

    /// The bitwise tests cannot see a wrong backward pass; finite differences can.
    #[test]
    fn gradient_matches_finite_differences() {
        let p = init_params(3);
        let x: Vec<f32> = (0..3 * D_IN).map(|i| ((i * 37 % 19) as f32 - 9.0) / 9.0).collect();
        let y = [1, 5, 7];
        let loss = |p: &[f32]| shard_grad(p, &x, &y, Kernel::Avx2, 1).1;
        let grad = shard_grad(&p, &x, &y, Kernel::Avx2, 1).0;
        for i in (0..N_PARAMS).step_by(41).chain([2048, 2112, 2624, 2631]) {
            let (mut up, mut down) = (p.clone(), p.clone());
            up[i] += 1e-2;
            down[i] -= 1e-2;
            let numeric = (loss(&up) - loss(&down)) / (up[i] - down[i]);
            assert!((numeric - grad[i]).abs() < 2e-3, "param {i}: {numeric} vs {}", grad[i]);
        }
    }
}
