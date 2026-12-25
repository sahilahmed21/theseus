//! SPEC DOT chain (GEMM), SUM8, PAIR and CHAIN.

use crate::{avx2, Kernel};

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
    // NT: repack B to k x n once. Packing moves values; it does not reorder any chain.
    let packed: Vec<f32>;
    let b = if layout == Layout::Nt {
        packed = (0..k * n).map(|i| b[(i % n) * k + i / n]).collect();
        &packed
    } else {
        b
    };
    let mut c = vec![0.0f32; m * n];
    let (rs, ks) = layout.a_strides(m, k);

    #[cfg(feature = "inject-splitk")]
    if threads > 1 {
        // NC-6: partial chains over slices of k, started at zero and then added.
        for part in 0..threads {
            let (k0, k1) = (part * k / threads, (part + 1) * k / threads);
            let mut partial = vec![0.0f32; m * n];
            if n > 0 && k1 > k0 {
                rows(&a[k0 * ks..], rs, ks, &b[k0 * n..], &mut partial, 0, k1 - k0, n, kernel);
            }
            c.iter_mut().zip(partial).for_each(|(c, p)| *c += p);
        }
        return c;
    }

    if m == 0 || n == 0 {
        return c;
    }
    if threads == 1 {
        rows(a, rs, ks, b, &mut c, 0, k, n, kernel);
        return c;
    }
    let per = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, chunk) in c.chunks_mut(per * n).enumerate() {
            s.spawn(move || rows(a, rs, ks, b, chunk, t * per, k, n, kernel));
        }
    });
    c
}

/// Computes the rows of `c`, which start at output row `r0`. `b` is k x n.
#[allow(clippy::too_many_arguments)]
fn rows(a: &[f32], rs: usize, ks: usize, b: &[f32], c: &mut [f32], r0: usize, k: usize, n: usize, kernel: Kernel) {
    let rows = c.len() / n;
    let mut i = 0;
    while i < rows {
        let wide = kernel == Kernel::Avx2 && i + 4 <= rows;
        let mut j = 0;
        if wide {
            while j + 16 <= n {
                avx2::tile_4x16(a, (r0 + i) * rs, rs, ks, b, c, i, j, k, n);
                j += 16;
            }
        }
        // Leftover columns (and everything for Scalar): the same chain, one element at a time.
        let height = if wide { 4 } else { 1 };
        for r in i..i + height {
            for jj in j..n {
                let mut acc = c[r * n + jj];
                for p in 0..k {
                    acc = a[(r0 + r) * rs + p * ks].mul_add(b[p * n + jj], acc);
                }
                c[r * n + jj] = acc;
            }
        }
        i += height;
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
