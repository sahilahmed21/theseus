//! PLAN M5 acceptance 4: single-thread GFLOP/s of the packed AVX2 GEMM.
//! Driven by tools/bench_gemm.py. Measured, not gated.

use std::time::Instant;

use theseus_bits::kernels::{gemm, Layout};
use theseus_bits::Kernel;

fn main() {
    let n = 1024;
    let fill = |k: usize| (0..n * n).map(|i| ((i * k % 1009) as f32 - 504.0) / 504.0).collect::<Vec<f32>>();
    let (a, b) = (fill(7), fill(13));
    let best = (0..5)
        .map(|_| {
            let started = Instant::now();
            std::hint::black_box(gemm(Layout::Nn, &a, &b, n, n, n, 1, Kernel::Avx2));
            started.elapsed().as_secs_f64()
        })
        .fold(f64::MAX, f64::min);
    println!("{}", 2.0 * (n as f64).powi(3) / best / 1e9);
}
