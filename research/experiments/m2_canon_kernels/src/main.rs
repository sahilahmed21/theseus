//! M2 (merge study): can a hand-written GEMM and sum be bitwise invariant to thread
//! count, kernel type (scalar vs AVX2), K-block size and batch size, and what does
//! that cost against OpenBLAS?
//!
//! Spec (the "canonical order"):
//!   GEMM: C[i][j] = fma chain over k = 0..K-1 in increasing order, starting at +0.0.
//!         Parallelism and SIMD only over i (rows) and j (columns), never over k.
//!   SUM:  fixed blocks of SUM_BLOCK elements; inside a block, 8 virtual lanes
//!         (element t goes to lane t % 8, plain add in order), lanes combined by a
//!         fixed tree; block partials combined by a fixed pairwise tree.
//!
//! Run: cargo run --release -- [test|bench]

use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum Kernel {
    Scalar,
    Avx2,
}

const SUM_BLOCK: usize = 4096;

/// Reference: the spec written as a triple loop.
fn gemm_ref(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc = a[i * k + p].mul_add(b[p * n + j], acc);
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// Blocked, threaded GEMM. `kc` is the K-block size: each block continues the chain
/// from the value already in C, so the per-element order is unchanged.
fn gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, threads: usize, kernel: Kernel, kc: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    let rows_per = m.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (t, chunk) in c.chunks_mut(rows_per * n).enumerate() {
            s.spawn(move || {
                let r0 = t * rows_per;
                let rows = chunk.len() / n;
                for k0 in (0..k).step_by(kc) {
                    let k1 = (k0 + kc).min(k);
                    block(a, b, chunk, r0, rows, k, n, k0, k1, kernel);
                }
            });
        }
    });
    c
}

#[allow(clippy::too_many_arguments)]
fn block(a: &[f32], b: &[f32], c: &mut [f32], r0: usize, rows: usize, k: usize, n: usize, k0: usize, k1: usize, kernel: Kernel) {
    let mut i = 0;
    while i < rows {
        let wide = matches!(kernel, Kernel::Avx2) && i + 4 <= rows;
        let mut j = 0;
        if wide {
            while j + 16 <= n {
                // SAFETY: main() checks avx2+fma before Kernel::Avx2 is used; loop guards keep
                // rows i..i+4 and cols j..j+16 inside this thread's chunk.
                unsafe { tile_avx2(a, b, c, r0 + i, i, k, n, j, k0, k1) };
                j += 16;
            }
        }
        // Leftover columns (and all columns for Scalar): same chain, scalar fma.
        let rr = if wide { 4 } else { 1 };
        for r in 0..rr {
            for jj in j..n {
                let mut acc = c[(i + r) * n + jj];
                for p in k0..k1 {
                    acc = a[(r0 + i + r) * k + p].mul_add(b[p * n + jj], acc);
                }
                c[(i + r) * n + jj] = acc;
            }
        }
        i += rr;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_avx2(a: &[f32], b: &[f32], c: &mut [f32], ga: usize, lc: usize, k: usize, n: usize, j: usize, k0: usize, k1: usize) {
    use std::arch::x86_64::*;
    let cp = c.as_mut_ptr();
    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
    for r in 0..4 {
        acc[r][0] = _mm256_loadu_ps(cp.add((lc + r) * n + j));
        acc[r][1] = _mm256_loadu_ps(cp.add((lc + r) * n + j + 8));
    }
    let bp = b.as_ptr();
    let ap = a.as_ptr();
    for p in k0..k1 {
        let b0 = _mm256_loadu_ps(bp.add(p * n + j));
        let b1 = _mm256_loadu_ps(bp.add(p * n + j + 8));
        for r in 0..4 {
            let av = _mm256_set1_ps(*ap.add((ga + r) * k + p));
            acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
        }
    }
    for r in 0..4 {
        _mm256_storeu_ps(cp.add((lc + r) * n + j), acc[r][0]);
        _mm256_storeu_ps(cp.add((lc + r) * n + j + 8), acc[r][1]);
    }
}

fn lanes_tree(l: [f32; 8]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

fn block_sum(x: &[f32], kernel: Kernel) -> f32 {
    let mut l = [0.0f32; 8];
    let full = x.len() / 8 * 8;
    match kernel {
        Kernel::Scalar => {
            for t in 0..full {
                l[t % 8] += x[t];
            }
        }
        // SAFETY: avx2 checked in main().
        Kernel::Avx2 => l = unsafe { sum8_avx2(&x[..full]) },
    }
    for t in full..x.len() {
        l[t % 8] += x[t];
    }
    lanes_tree(l)
}

#[target_feature(enable = "avx2")]
unsafe fn sum8_avx2(x: &[f32]) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut v = _mm256_setzero_ps();
    for c in x.chunks_exact(8) {
        v = _mm256_add_ps(v, _mm256_loadu_ps(c.as_ptr()));
    }
    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), v);
    out
}

fn pairwise(mut v: Vec<f32>) -> f32 {
    while v.len() > 1 {
        v = v.chunks(2).map(|p| if p.len() == 2 { p[0] + p[1] } else { p[0] }).collect();
    }
    v.first().copied().unwrap_or(0.0)
}

fn sum(x: &[f32], threads: usize, kernel: Kernel) -> f32 {
    let blocks: Vec<&[f32]> = x.chunks(SUM_BLOCK).collect();
    let per = blocks.len().div_ceil(threads).max(1);
    let mut partial = vec![0.0f32; blocks.len()];
    std::thread::scope(|s| {
        for (bs, out) in blocks.chunks(per).zip(partial.chunks_mut(per)) {
            s.spawn(move || {
                for (blk, o) in bs.iter().zip(out.iter_mut()) {
                    *o = block_sum(blk, kernel);
                }
            });
        }
    });
    pairwise(partial)
}

fn rng_vec(len: usize, mut seed: u64) -> Vec<f32> {
    // xorshift64* -> roughly uniform in [-1, 1)
    (0..len)
        .map(|_| {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            ((seed.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}

fn fnv(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3))
}

const SHAPES: [(usize, usize, usize); 11] = [
    (1, 4096, 4096), (8, 288, 288), (16, 768, 288), (64, 64, 64), (64, 4096, 256), (128, 128, 128),
    (256, 256, 256), (512, 512, 512), (1024, 1024, 1024), (256, 11008, 4096), (4096, 512, 64),
];

fn test() {
    let mut fails = 0;
    for &(m, k, n) in &SHAPES {
        let a = rng_vec(m * k, 1 + m as u64);
        let b = rng_vec(k * n, 2 + n as u64);
        let base = gemm(&a, &b, m, k, n, 1, Kernel::Avx2, k);
        let h0 = fnv(&base);
        let small = m * k * n <= 1 << 28; // scalar fma is a libm call: skip the huge shapes
        let mut variants = 0;
        let mut bad = vec![];
        for &kernel in &[Kernel::Avx2, Kernel::Scalar] {
            if matches!(kernel, Kernel::Scalar) && !small {
                continue;
            }
            for &t in &[1, 2, 3, 4, 8, 14] {
                for &kc in &[64, 256, k] {
                    variants += 1;
                    if fnv(&gemm(&a, &b, m, k, n, t, kernel, kc)) != h0 {
                        bad.push(format!("{kernel:?}/t{t}/kc{kc}"));
                    }
                }
            }
        }
        let ref_ok = if small { (gemm_ref(&a, &b, m, k, n) == base).to_string() } else { "skipped".into() };
        // batch invariance: row 0 alone vs inside the full batch
        let row0 = gemm(&a[..k], &b, 1, k, n, 1, Kernel::Avx2, 256);
        let batch_ok = row0[..] == base[..n];
        fails += bad.len() + (!batch_ok) as usize + (ref_ok == "false") as usize;
        println!(
            "gemm {m:4}x{k:5}x{n:4}: {}/{variants} variants bitwise equal; == spec ref: {ref_ok}; row0 batch-invariant: {batch_ok} {bad:?}",
            variants - bad.len()
        );
    }
    // Negative control: split-K (two zero-started halves, then added) must differ from the spec.
    let (m, k, n) = (256, 256, 256);
    let (a, b) = (rng_vec(m * k, 7), rng_vec(k * n, 8));
    let spec = gemm_ref(&a, &b, m, k, n);
    let mut differ = 0;
    for i in 0..m {
        for j in 0..n {
            let half = |r: std::ops::Range<usize>| r.fold(0.0f32, |acc, p| a[i * k + p].mul_add(b[p * n + j], acc));
            differ += ((half(0..k / 2) + half(k / 2..k)).to_bits() != spec[i * n + j].to_bits()) as usize;
        }
    }
    println!("negative control split-K 256^3: {differ}/{} elements differ from spec (must be > 0)", m * n);
    fails += (differ == 0) as usize;
    for &len in &[1usize, 7, 8, 9, 4095, 4096, 4097, 100_003, 1_000_000] {
        let x = rng_vec(len, len as u64);
        let s0 = sum(&x, 1, Kernel::Scalar);
        let ok = [1, 2, 3, 8, 14]
            .iter()
            .all(|&t| [Kernel::Scalar, Kernel::Avx2].iter().all(|&kn| sum(&x, t, kn).to_bits() == s0.to_bits()));
        fails += !ok as usize;
        println!("sum len {len:8}: threads 1/2/3/8/14 x scalar/avx2 bitwise equal: {ok}");
    }
    println!("TOTAL FAILURES: {fails}");
    assert_eq!(fails, 0);
}

fn bench() {
    for &(m, k, n) in &[(1024usize, 1024usize, 1024usize), (256, 4096, 4096), (4096, 512, 64), (64, 4096, 256)] {
        let a = rng_vec(m * k, 3);
        let b = rng_vec(k * n, 4);
        for &t in &[1usize, 14] {
            let _ = gemm(&a, &b, m, k, n, t, Kernel::Avx2, 256);
            let reps = 5;
            let t0 = Instant::now();
            for _ in 0..reps {
                std::hint::black_box(gemm(&a, &b, m, k, n, t, Kernel::Avx2, 256));
            }
            let s = t0.elapsed().as_secs_f64() / reps as f64;
            println!("bench canon-avx2 {m}x{k}x{n} threads={t:2}: {:7.2} GFLOP/s ({:.2} ms)", 2.0 * (m * k * n) as f64 / s / 1e9, s * 1e3);
        }
    }
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"), "needs avx2+fma");
    match std::env::args().nth(1).as_deref() {
        Some("bench") => bench(),
        _ => test(),
    }
}
