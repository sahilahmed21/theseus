//! The only module with `unsafe`. Every public function is safe: it checks its
//! own bounds, and AVX2 + FMA are guaranteed by the crate's compile_error gate.
//! SUM8 and exp/log are ports of research/experiments/m2_canon_kernels.

use crate::math::{C, L, LN2_HI, LN2_LO, LOG2E, MAGIC, QNAN, SQRT_HALF_BITS};
use std::arch::x86_64::*;

/// This thread's MXCSR.
pub fn mxcsr() -> u32 {
    let mut csr = 0u32;
    // SAFETY: stmxcsr writes 4 bytes to the given address, which is a live u32.
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack)) };
    csr
}

/// NC-14: turns flush-to-zero on for this thread.
#[cfg(feature = "inject-ftz")]
pub fn set_ftz() {
    let csr = mxcsr() | 0x8000;
    // SAFETY: ldmxcsr reads 4 bytes from the given address, which is a live u32.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack)) };
}

/// GEMM micro-tile shape: 12 accumulators, 2 for B, 1 broadcast.
pub const MR: usize = 6;
pub const NR: usize = 16;

/// Extends the DOT chains of an MR x NR tile of `c` (rows `stride` apart) by
/// `kc` terms. `pa[p * MR + r]` is A[r][p] and `pb[p * NR + j]` is B[p][j].
pub fn tile(pa: &[f32], pb: &[f32], c: &mut [f32], stride: usize, kc: usize) {
    assert!(pa.len() >= MR * kc && pb.len() >= NR * kc && stride >= NR && c.len() >= (MR - 1) * stride + NR);
    // SAFETY: the asserts above bound every load and store.
    unsafe { tile_v(pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr(), stride, kc) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile_v(pa: *const f32, pb: *const f32, c: *mut f32, stride: usize, kc: usize) {
    let mut acc = [[_mm256_setzero_ps(); 2]; MR];
    for (r, row) in acc.iter_mut().enumerate() {
        row[0] = _mm256_loadu_ps(c.add(r * stride));
        row[1] = _mm256_loadu_ps(c.add(r * stride + 8));
    }
    for p in 0..kc {
        let b0 = _mm256_loadu_ps(pb.add(p * NR));
        let b1 = _mm256_loadu_ps(pb.add(p * NR + 8));
        for (r, row) in acc.iter_mut().enumerate() {
            let av = _mm256_set1_ps(*pa.add(p * MR + r));
            row[0] = _mm256_fmadd_ps(av, b0, row[0]);
            row[1] = _mm256_fmadd_ps(av, b1, row[1]);
        }
    }
    for (r, row) in acc.iter().enumerate() {
        _mm256_storeu_ps(c.add(r * stride), row[0]);
        _mm256_storeu_ps(c.add(r * stride + 8), row[1]);
    }
}

/// The 8 lane sums of SUM8 for a slice whose length is a multiple of 8.
pub fn sum8_lanes(x: &[f32]) -> [f32; 8] {
    assert!(x.len().is_multiple_of(8));
    let mut out = [0.0f32; 8];
    // SAFETY: each chunk is exactly 8 floats; `out` holds 8.
    unsafe {
        let mut v = _mm256_setzero_ps();
        for c in x.as_chunks::<8>().0 {
            v = _mm256_add_ps(v, _mm256_loadu_ps(c.as_ptr()));
        }
        _mm256_storeu_ps(out.as_mut_ptr(), v);
    }
    out
}

pub fn exp8(x: &[f32; 8], out: &mut [f32; 8]) {
    // SAFETY: fixed-size arrays of 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), exp_v(_mm256_loadu_ps(x.as_ptr()))) }
}

pub fn log8(x: &[f32; 8], out: &mut [f32; 8]) {
    // SAFETY: fixed-size arrays of 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), log_v(_mm256_loadu_ps(x.as_ptr()))) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn exp_v(x: __m256) -> __m256 {
    let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let magic = _mm256_set1_ps(MAGIC);
    let t = _mm256_fmadd_ps(xc, _mm256_set1_ps(LOG2E), magic);
    let n = _mm256_sub_ps(t, magic);
    let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-LN2_HI), xc);
    let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-LN2_LO), r);
    let mut p = _mm256_set1_ps(C[7]);
    for &c in C[..7].iter().rev() {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let ni = _mm256_sub_epi32(_mm256_castps_si256(t), _mm256_set1_epi32(MAGIC.to_bits() as i32));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ni, _mm256_set1_epi32(127))));
    _mm256_blendv_ps(_mm256_mul_ps(p, scale), x, nan)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn log_v(x: __m256) -> __m256 {
    let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
    let neg = _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_setzero_ps());
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(f32::MIN_POSITIVE)), _mm256_set1_ps(f32::MAX));
    let bits = _mm256_castps_si256(xc);
    let e = _mm256_srai_epi32::<23>(_mm256_sub_epi32(bits, _mm256_set1_epi32(SQRT_HALF_BITS)));
    let m = _mm256_castsi256_ps(_mm256_sub_epi32(bits, _mm256_slli_epi32::<23>(e)));
    let one = _mm256_set1_ps(1.0);
    let s = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    let z = _mm256_mul_ps(s, s);
    let mut p = _mm256_set1_ps(L[4]);
    for &c in L[..4].iter().rev() {
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(c));
    }
    let p = _mm256_mul_ps(_mm256_add_ps(s, s), p);
    let ef = _mm256_cvtepi32_ps(e);
    let res = _mm256_fmadd_ps(ef, _mm256_set1_ps(LN2_HI), _mm256_fmadd_ps(ef, _mm256_set1_ps(LN2_LO), p));
    let res = _mm256_blendv_ps(res, _mm256_castsi256_ps(_mm256_set1_epi32(QNAN as i32)), neg);
    _mm256_blendv_ps(res, x, nan)
}

/// `acc[j] = fma(a, b[j], acc[j])`: one step of `acc.len()` DOT chains. Scalar tail.
pub fn fma_row(a: f32, b: &[f32], acc: &mut [f32]) {
    assert_eq!(b.len(), acc.len());
    // SAFETY: both slices have the same length, which bounds every load and store.
    unsafe { fma_row_v(a, b.as_ptr(), acc.as_mut_ptr(), acc.len()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fma_row_v(a: f32, b: *const f32, acc: *mut f32, n: usize) {
    let av = _mm256_set1_ps(a);
    let mut j = 0;
    while j + 8 <= n {
        _mm256_storeu_ps(acc.add(j), _mm256_fmadd_ps(av, _mm256_loadu_ps(b.add(j)), _mm256_loadu_ps(acc.add(j))));
        j += 8;
    }
    while j < n {
        *acc.add(j) = a.mul_add(*b.add(j), *acc.add(j));
        j += 1;
    }
}
