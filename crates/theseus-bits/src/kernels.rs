//! SPEC DOT chain (GEMM), SUM8, PAIR and CHAIN.

use crate::avx2::{self, MR, NR};
use crate::Kernel;

/// Storage of the operands of an (m x k) by (k x n) product with an m x n result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `a` is m x k, `b` is k x n.
    Nn,
    /// `a` is m x k, `b` is n x k (C = A * B^T).
    Nt,
    /// `a` is k x m, `b` is k x n (C = A^T * B).
    Tn,
}

impl Layout {
    /// (row stride, k stride) of `a`.
    fn a_strides(self, m: usize, k: usize) -> (usize, usize) {
        match self {
            Layout::Nn | Layout::Nt => (k, 1),
            Layout::Tn => (1, m),
        }
    }
}

/// Reference: every element is `c = +0.0; for k ascending: c = fma(a_k, b_k, c)`.
fn gemm_ref(layout: Layout, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let (rs, ks) = layout.a_strides(m, k);
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                let bv = if layout == Layout::Nt { b[j * k + p] } else { b[p * n + j] };
                acc = a[i * rs + p * ks].mul_add(bv, acc);
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// GEMM. Threads and SIMD split output rows and columns only, never k.
#[allow(clippy::too_many_arguments)]
pub fn gemm(layout: Layout, a: &[f32], b: &[f32], m: usize, k: usize, n: usize, threads: usize, kernel: Kernel) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert!(threads >= 1);
    if kernel == Kernel::Ref {
        return gemm_ref(layout, a, b, m, k, n);
    }
    // NT: the scalar path repacks B to k x n once. Packing moves values; it does
    // not reorder any chain. The packed path reads either shape by stride.
    let transposed: Vec<f32>;
    let (b, b_ps, b_js) = if layout != Layout::Nt {
        (b, n, 1)
    } else if kernel == Kernel::Scalar {
        transposed = (0..k * n).map(|i| b[(i % n) * k + i / n]).collect();
        (transposed.as_slice(), n, 1)
    } else {
        (b, 1, k)
    };
    let mut c = vec![0.0f32; m * n];
    let (rs, ks) = layout.a_strides(m, k);
    let op = Operands { a, rs, ks, b, b_ps, b_js, n, kernel };

    #[cfg(feature = "inject-splitk")]
    if threads > 1 {
        // NC-6: partial chains over slices of k, started at zero and then added.
        for part in 0..threads {
            let (k0, k1) = (part * k / threads, (part + 1) * k / threads);
            let mut partial = vec![0.0f32; m * n];
            if n > 0 && k1 > k0 {
                Operands { a: &a[k0 * ks..], b: &b[k0 * b_ps..], ..op }.rows(&mut partial, 0, k1 - k0);
            }
            c.iter_mut().zip(partial).for_each(|(c, p)| *c += p);
        }
        return c;
    }

    if m == 0 || n == 0 {
        return c;
    }
    if threads == 1 {
        op.rows(&mut c, 0, k);
        return c;
    }
    let per = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, chunk) in c.chunks_mut(per * n).enumerate() {
            s.spawn(move || op.rows(chunk, t * per, k));
        }
    });
    c
}

/// Terms of a chain and rows of A packed per block.
const KC: usize = 256;
const MC: usize = 16 * MR;

/// The inputs of one product: `A[i][p] = a[i * rs + p * ks]` and
/// `B[p][j] = b[p * b_ps + j * b_js]`.
#[derive(Clone, Copy)]
struct Operands<'a> {
    a: &'a [f32],
    rs: usize,
    ks: usize,
    b: &'a [f32],
    b_ps: usize,
    b_js: usize,
    n: usize,
    kernel: Kernel,
}

impl Operands<'_> {
    /// Computes the rows of `c` (zeroed), which start at output row `r0`.
    fn rows(self, c: &mut [f32], r0: usize, k: usize) {
        if self.kernel == Kernel::Avx2 {
            self.rows_packed(c, r0, k);
        } else {
            self.rows_scalar(c, r0, k);
        }
    }

    /// A row of chains side by side: term p of every column, then term p + 1.
    /// Each element still sees k in ascending order. `b` is k x n here.
    fn rows_scalar(self, c: &mut [f32], r0: usize, k: usize) {
        let Operands { a, rs, ks, b, n, .. } = self;
        for (r, row) in c.chunks_mut(n).enumerate() {
            for p in 0..k {
                let av = a[(r0 + r) * rs + p * ks];
                row.iter_mut().zip(&b[p * n..][..n]).for_each(|(c, &bv)| *c = av.mul_add(bv, *c));
            }
        }
    }

    /// Packed MR x NR tiles. The k blocks run in ascending order and each tile
    /// starts from the values already in `c`, so every element is still one
    /// chain over k: no partial sum is ever started from zero and added.
    fn rows_packed(self, c: &mut [f32], r0: usize, k: usize) {
        let Operands { a, rs, ks, b, b_ps, b_js, n, .. } = self;
        let m = c.len() / n;
        let mut pa = vec![0.0f32; MC * KC.min(k)];
        let mut pb = vec![0.0f32; n.next_multiple_of(NR) * KC.min(k)];
        for k0 in (0..k).step_by(KC) {
            let kc = KC.min(k - k0);
            // B panels of NR columns, zero-padded; the panel of column j0 starts at j0 * kc.
            for j0 in (0..n).step_by(NR) {
                let width = NR.min(n - j0);
                for (p, row) in pb[j0 * kc..][..NR * kc].chunks_mut(NR).enumerate() {
                    let at = (k0 + p) * b_ps + j0 * b_js;
                    if b_js == 1 {
                        row[..width].copy_from_slice(&b[at..at + width]);
                    } else {
                        row[..width].iter_mut().enumerate().for_each(|(j, v)| *v = b[at + j * b_js]);
                    }
                    row[width..].fill(0.0);
                }
            }
            for i0 in (0..m).step_by(MC) {
                let mc = MC.min(m - i0);
                for ri in (0..mc).step_by(MR) {
                    let height = MR.min(mc - ri);
                    for (p, column) in pa[ri * kc..][..MR * kc].chunks_mut(MR).enumerate() {
                        for (r, v) in column.iter_mut().enumerate() {
                            *v = if r < height { a[(r0 + i0 + ri + r) * rs + (k0 + p) * ks] } else { 0.0 };
                        }
                    }
                }
                for j0 in (0..n).step_by(NR) {
                    for ri in (0..mc).step_by(MR) {
                        let (height, width) = (MR.min(mc - ri), NR.min(n - j0));
                        let (pa, pb) = (&pa[ri * kc..], &pb[j0 * kc..]);
                        let at = (i0 + ri) * n + j0;
                        if height == MR && width == NR {
                            avx2::tile(pa, pb, &mut c[at..], n, kc);
                            continue;
                        }
                        // An edge tile runs on a padded copy.
                        let mut edge = [0.0f32; MR * NR];
                        for r in 0..height {
                            edge[r * NR..][..width].copy_from_slice(&c[at + r * n..][..width]);
                        }
                        avx2::tile(pa, pb, &mut edge, NR, kc);
                        for r in 0..height {
                            c[at + r * n..][..width].copy_from_slice(&edge[r * NR..][..width]);
                        }
                    }
                }
            }
        }
    }
}

/// PAIR: add adjacent pairs until one value remains; an odd last one carries up.
/// Returns `None` for an empty list.
pub fn pair<T>(mut v: Vec<T>, mut add: impl FnMut(T, T) -> T) -> Option<T> {
    while v.len() > 1 {
        let mut next = Vec::with_capacity(v.len().div_ceil(2));
        let mut it = v.into_iter();
        while let Some(x) = it.next() {
            next.push(match it.next() {
                Some(y) => add(x, y),
                None => x,
            });
        }
        v = next;
    }
    v.pop()
}

/// CHAIN: `c = +0.0; for x in order: c = c + x`.
pub fn chain(x: impl IntoIterator<Item = f32>) -> f32 {
    x.into_iter().fold(0.0, |c, v| c + v)
}

const SUM_BLOCK: usize = 4096;

/// SUM8: 4096-element blocks, 8 lanes per block, PAIR over lanes and over blocks.
/// The empty sum is +0.0.
pub fn sum8(x: &[f32], kernel: Kernel) -> f32 {
    if kernel == Kernel::Ref {
        return sum8_ref(x);
    }
    let blocks = x.chunks(SUM_BLOCK).map(|block| {
        let mut lanes = [0.0f32; 8];
        let done = if kernel == Kernel::Avx2 { block.len() / 8 * 8 } else { 0 };
        if done > 0 {
            lanes = avx2::sum8_lanes(&block[..done]);
        }
        for (i, &v) in block.iter().enumerate().skip(done) {
            lanes[i % 8] += v;
        }
        pair(lanes.to_vec(), |a, b| a + b).unwrap()
    });
    pair(blocks.collect(), |a, b| a + b).unwrap_or(0.0)
}

/// Reference: SUM8 written out from the SPEC row.
fn sum8_ref(x: &[f32]) -> f32 {
    let mut partials = Vec::new();
    for block in x.chunks(SUM_BLOCK) {
        let mut l = [0.0f32; 8];
        for (i, &v) in block.iter().enumerate() {
            l[i % 8] += v;
        }
        partials.push(((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7])));
    }
    pair(partials, |a, b| a + b).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PAIR's shape stated another way: split at the largest power of two below n.
    fn tree(x: &[String]) -> String {
        if x.len() == 1 {
            return x[0].clone();
        }
        let h = x.len().next_power_of_two() / 2;
        format!("({}+{})", tree(&x[..h]), tree(&x[h..]))
    }

    #[test]
    fn pair_shape_for_lengths_1_to_17() {
        for len in 1..=17 {
            let leaves: Vec<String> = (0..len).map(|i| i.to_string()).collect();
            let got = pair(leaves.clone(), |a, b| format!("({a}+{b})")).unwrap();
            assert_eq!(got, tree(&leaves), "len {len}");
        }
        assert_eq!(pair(Vec::<f32>::new(), |a, b| a + b), None);
    }

    #[test]
    fn chain_is_left_to_right_from_positive_zero() {
        assert_eq!(chain([1e8, 1.0, -1e8]), 0.0);
        assert_eq!(chain([-0.0]).to_bits(), 0); // +0.0 + -0.0
    }
}
