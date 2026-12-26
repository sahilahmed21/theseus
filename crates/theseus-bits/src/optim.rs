//! SPEC reduce, clip, LR schedule, AdamW and the non-finite test.

use crate::kernels::{chain, pair, sum8};
use crate::Kernel;

/// `PAIR(g_0..g_{L-1}) / f32(tokens)`, element-wise. Only the reducer divides.
pub fn reduce(grads: Vec<Vec<f32>>, tokens: u64) -> Vec<f32> {
    assert!(tokens > 0 && tokens < 1 << 24, "token count {tokens} is not exact in f32");
    assert!(grads.iter().all(|g| g.len() == grads[0].len()));
    let mut sum = pair(grads, |mut a, b| {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        a
    })
    .expect("at least one shard");
    let n = tokens as f32;
    sum.iter_mut().for_each(|g| *g /= n);
    sum
}

/// Global-norm clip in place. Returns `(gnorm, kappa)`. `lens` are the element
/// counts of the tensors of `g`, in canonical order.
pub fn clip(g: &mut [f32], lens: &[usize], c: f32, kernel: Kernel) -> (f32, f32) {
    assert_eq!(lens.iter().sum::<usize>(), g.len());
    let mut rest = &g[..];
    let q = chain(lens.iter().map(|&len| {
        let (t, tail) = rest.split_at(len);
        rest = tail;
        let squares: Vec<f32> = t.iter().map(|&v| v * v).collect();
        sum8(&squares, kernel)
    }));
    let norm = q.sqrt();
    let kappa = if norm > c { c / (norm + 1e-6) } else { 1.0 };
    if kappa != 1.0 {
        g.iter_mut().for_each(|v| *v *= kappa);
    }
    (norm, kappa)
}

/// Learning rate of step t, for `warm` warmup steps out of `total`.
pub fn lr_at(lr: f32, t: u32, warm: u32, total: u32) -> f32 {
    assert!(t < total);
    if t < warm {
        lr * ((t + 1) as f32 / warm as f32)
    } else {
        lr * ((total - t) as f32 / (total - warm) as f32)
    }
}

/// Optimizer hyperparameters. R stores them as bit patterns, c1 and c2 included.
#[derive(Clone, Copy, Debug)]
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    /// `1 - beta1`
    pub c1: f32,
    /// `1 - beta2`
    pub c2: f32,
    pub eps: f32,
    pub wd: f32,
}

/// The logical state S_t.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub theta: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// `beta1^t`, carried because `powi` is banned.
    pub p1: f32,
    /// `beta2^t`
    pub p2: f32,
}

impl State {
    /// S_0 for the given parameters.
    pub fn new(theta: Vec<f32>) -> Self {
        let zeros = vec![0.0; theta.len()];
        State { m: zeros.clone(), v: zeros, theta, p1: 1.0, p2: 1.0 }
    }
}

/// One AdamW update with the (already reduced and clipped) gradient `g`.
pub fn adamw_step(s: &mut State, g: &[f32], lr_t: f32, h: &AdamW) {
    assert!(g.len() == s.theta.len() && g.len() == s.m.len() && g.len() == s.v.len());
    s.p1 *= h.beta1;
    s.p2 *= h.beta2;
    let (d1, d2) = (1.0 - s.p1, 1.0 - s.p2);
    for (((theta, m), v), &g) in s.theta.iter_mut().zip(&mut s.m).zip(&mut s.v).zip(g) {
        *m = h.beta1.mul_add(*m, h.c1 * g);
        *v = h.beta2.mul_add(*v, h.c2 * (g * g));
        let u = (*m / d1) / ((*v / d2).sqrt() + h.eps);
        *theta = (-lr_t).mul_add(h.wd.mul_add(*theta, u), *theta);
    }
}

/// False if any element is NaN or infinite; the coordinator must then halt.
pub fn all_finite(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Arch, N_PARAMS};

    #[test]
    fn reduce_is_pair_then_divide() {
        let g = [1e8f32, 1.0, -1e8, 1.0, 3.0];
        let want = (((g[0] + g[1]) + (g[2] + g[3])) + g[4]) / 7.0;
        assert_eq!(reduce(g.iter().map(|&v| vec![v]).collect(), 7), [want]);
    }

    #[test]
    fn clip_scales_only_above_the_limit() {
        let mut g = vec![0.0; N_PARAMS];
        (g[0], g[N_PARAMS - 1]) = (3.0, 4.0);
        assert_eq!(clip(&mut g.clone(), &Arch::Mlp.lens(), 10.0, Kernel::Avx2), (5.0, 1.0));
        let (norm, kappa) = clip(&mut g, &Arch::Mlp.lens(), 1.0, Kernel::Scalar);
        assert_eq!((norm, kappa), (5.0, 1.0 / (5.0f32 + 1e-6)));
        assert_eq!(g[0], 3.0 * kappa);
    }

    #[test]
    fn lr_warmup_then_linear_decay() {
        assert_eq!(lr_at(1.0, 0, 20, 300), 1.0 / 20.0);
        assert_eq!(lr_at(1.0, 19, 20, 300), 1.0);
        assert_eq!(lr_at(1.0, 20, 20, 300), 1.0);
        assert_eq!(lr_at(1.0, 299, 20, 300), 1.0 / 280.0);
    }

    #[test]
    fn adamw_first_step_matches_the_formula() {
        let h = AdamW { beta1: 0.9, beta2: 0.999, c1: 1.0 - 0.9, c2: 1.0 - 0.999, eps: 1e-8, wd: 0.01 };
        let mut s = State::new(vec![2.0]);
        adamw_step(&mut s, &[0.5], 0.1, &h);
        let (m, v) = (h.c1 * 0.5, h.c2 * 0.25);
        let u = (m / (1.0 - h.beta1)) / ((v / (1.0 - h.beta2)).sqrt() + h.eps);
        assert_eq!((s.m[0], s.v[0], s.p1, s.p2), (m, v, h.beta1, h.beta2));
        assert_eq!(s.theta[0], (-0.1f32).mul_add(h.wd.mul_add(2.0, u), 2.0));
        assert!(all_finite(&s.theta) && !all_finite(&[0.0, f32::NAN]) && !all_finite(&[f32::INFINITY]));
    }
}
