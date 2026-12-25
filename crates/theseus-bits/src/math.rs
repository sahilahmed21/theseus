//! SPEC exp, log and tanh. Constants and algorithm are the verified F1 ones.
//! `exp_ref`/`log_ref` are the scalar definition; AVX2 must match them bitwise.

use crate::{avx2, Kernel};

#[allow(clippy::approx_constant, clippy::excessive_precision)] // F1 text, verbatim
pub(crate) const LOG2E: f32 = 1.442_695_04;
pub(crate) const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
pub(crate) const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
pub(crate) const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
pub(crate) const C: [f32; 8] = [1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0];
pub(crate) const L: [f32; 5] = [1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0];
pub(crate) const SQRT_HALF_BITS: i32 = 0x3f35_04f3;
pub(crate) const QNAN: u32 = 0x7fc0_0000;

// max-then-min, not clamp(): it mirrors the AVX2 operand order exactly.
#[allow(clippy::manual_clamp)]
pub fn exp_ref(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let x = x.max(-87.0).min(88.0);
    let t = x.mul_add(LOG2E, MAGIC);
    let n = t - MAGIC;
    let r = n.mul_add(-LN2_LO, n.mul_add(-LN2_HI, x));
    let mut p = C[7];
    for &c in C[..7].iter().rev() {
        p = p.mul_add(r, c);
    }
    let ni = t.to_bits() as i32 - MAGIC.to_bits() as i32;
    p * f32::from_bits(((ni + 127) << 23) as u32)
}

#[allow(clippy::manual_clamp)]
pub fn log_ref(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return f32::from_bits(QNAN);
    }
    let x = x.max(f32::MIN_POSITIVE).min(f32::MAX);
    let bits = x.to_bits() as i32;
    let e = (bits - SQRT_HALF_BITS) >> 23;
    let m = f32::from_bits((bits - (e << 23)) as u32);
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut p = L[4];
    for &c in L[..4].iter().rev() {
        p = p.mul_add(z, c);
    }
    let p = (s + s) * p;
    let ef = e as f32;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, p))
}

fn map8(x: &[f32], out: &mut [f32], kernel: Kernel, simd: fn(&[f32; 8], &mut [f32; 8]), one: fn(f32) -> f32) {
    assert_eq!(x.len(), out.len());
    let done = if kernel == Kernel::Avx2 { x.len() / 8 * 8 } else { 0 };
    for (i, o) in x[..done].as_chunks::<8>().0.iter().zip(out[..done].as_chunks_mut::<8>().0) {
        simd(i, o);
    }
    for (i, o) in x[done..].iter().zip(&mut out[done..]) {
        *o = one(*i);
    }
}

pub fn exp_slice(x: &[f32], out: &mut [f32], kernel: Kernel) {
    map8(x, out, kernel, avx2::exp8, exp_ref);
}

pub fn log_slice(x: &[f32], out: &mut [f32], kernel: Kernel) {
    map8(x, out, kernel, avx2::log8, log_ref);
}

/// The exp that softmax uses. It is `exp_slice`, except under negative control NC-7.
pub fn softmax_exp(x: &[f32], out: &mut [f32], kernel: Kernel) {
    #[cfg(not(feature = "inject-libm-exp"))]
    exp_slice(x, out, kernel);
    #[cfg(feature = "inject-libm-exp")]
    {
        let _ = kernel;
        #[allow(clippy::disallowed_methods)] // NC-7: the banned call is the injected bug
        for (i, o) in x.iter().zip(out) {
            *o = i.exp();
        }
    }
}

/// `1 - 2 / (exp(x + x) + 1)`.
pub fn tanh_slice(x: &[f32], out: &mut [f32], kernel: Kernel) {
    let twice: Vec<f32> = x.iter().map(|&v| v + v).collect();
    exp_slice(&twice, out, kernel);
    for o in out {
        *o = 1.0 - 2.0 / (*o + 1.0);
    }
}

/// `dy * (1 - y * y)`, where `y` is the tanh output.
pub fn tanh_bwd(y: &[f32], dy: &[f32]) -> Vec<f32> {
    assert_eq!(y.len(), dy.len());
    y.iter().zip(dy).map(|(&y, &d)| d * (1.0 - y * y)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const EDGES: [f32; 17] = [
        0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 88.0, -87.0, 100.0, -100.0, f32::MIN_POSITIVE, 1e-45, f32::MAX,
        f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.707_106_77,
    ];

    #[test]
    fn slices_match_ref_on_edges() {
        for f in [(exp_slice as fn(&[f32], &mut [f32], Kernel), exp_ref as fn(f32) -> f32), (log_slice, log_ref)] {
            for kernel in [Kernel::Scalar, Kernel::Avx2] {
                let mut out = [0.0; 17];
                f.0(&EDGES, &mut out, kernel);
                for (x, y) in EDGES.iter().zip(out) {
                    assert_eq!(y.to_bits(), f.1(*x).to_bits(), "{kernel:?} {x}");
                }
            }
        }
    }

    #[test]
    fn tanh_values() {
        let mut y = [0.0; 3];
        tanh_slice(&[0.0, 20.0, -20.0], &mut y, Kernel::Avx2);
        assert_eq!(y, [0.0, 1.0, -1.0]);
        assert_eq!(tanh_bwd(&[0.5], &[4.0]), [3.0]);
    }
}
