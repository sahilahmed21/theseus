//! L-bits (TESTING section 2, PLAN M1 acceptance 1): ref == scalar == AVX2 at
//! every thread count, bit for bit.

use theseus_bits::data::philox4x32;
use theseus_bits::kernels::{gemm, sum8, Layout};
use theseus_bits::math::{exp_slice, log_slice, tanh_slice};
use theseus_bits::Kernel;

const LAYOUTS: [Layout; 3] = [Layout::Nn, Layout::Nt, Layout::Tn];
const THREADS: [usize; 5] = [1, 2, 3, 4, 8];

/// Uniform-ish values in [-1, 1).
fn random(len: usize, stream: u32) -> Vec<f32> {
    (0..len)
        .map(|i| (philox4x32([stream, 0], [i as u32, 0, 0, 0])[0] >> 8) as f32 / (1u32 << 23) as f32 - 1.0)
        .collect()
}

fn differs(a: &[f32], b: &[f32]) -> bool {
    a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())
}

/// Every (m, k, n) in 1..=80 cubed, single-threaded.
#[test]
fn gemm_full_size_cube() {
    let (a, b) = (random(80 * 80, 1), random(80 * 80, 2));
    let workers = 8;
    let bad: usize = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (a, b) = (&a, &b);
                s.spawn(move || {
                    let mut bad = 0;
                    for m in (1 + w..=80).step_by(workers) {
                        for k in 1..=80 {
                            for n in 1..=80 {
                                for layout in LAYOUTS {
                                    let run = |kernel| gemm(layout, &a[..m * k], &b[..k * n], m, k, n, 1, kernel);
                                    let want = run(Kernel::Ref);
                                    bad += [Kernel::Scalar, Kernel::Avx2].iter().filter(|&&v| differs(&want, &run(v))).count();
                                }
                            }
                        }
                    }
                    bad
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    println!("gemm cube: 512000 shapes x 3 layouts x {{scalar, avx2}}: {bad} mismatches");
    assert_eq!(bad, 0);
}

/// Shapes past the packed block sizes (k > KC = 256, m > MC = 96), where a
/// chain continues from one k block into the next.
#[test]
fn gemm_past_block_boundaries() {
    let mut bad = 0;
    for (m, k, n) in [(97, 257, 17), (6, 512, 16), (193, 700, 33), (100, 1025, 1), (1, 300, 250)] {
        let (a, b) = (random(m * k, 5), random(k * n, 6));
        for layout in LAYOUTS {
            let want = gemm(layout, &a, &b, m, k, n, 1, Kernel::Ref);
            for threads in [1, 3] {
                for kernel in [Kernel::Scalar, Kernel::Avx2] {
                    bad += differs(&want, &gemm(layout, &a, &b, m, k, n, threads, kernel)) as usize;
                }
            }
        }
    }
    assert_eq!(bad, 0);
}

/// Each dimension over 1..=80 at every thread count, the other two at anchors.
#[test]
fn gemm_thread_sweep() {
    let (mut checked, mut bad) = (0, 0);
    for d in 1..=80 {
        for (x, y) in [(1, 1), (5, 19), (17, 33), (37, 64)] {
            for (m, k, n) in [(d, x, y), (x, d, y), (x, y, d)] {
                let (a, b) = (random(m * k, 3), random(k * n, 4));
                for layout in LAYOUTS {
                    let want = gemm(layout, &a, &b, m, k, n, 1, Kernel::Ref);
                    for threads in THREADS {
                        for kernel in [Kernel::Scalar, Kernel::Avx2] {
                            checked += 1;
                            bad += differs(&want, &gemm(layout, &a, &b, m, k, n, threads, kernel)) as usize;
                        }
                    }
                }
            }
        }
    }
    println!("gemm thread sweep: {checked} variants, {bad} mismatches");
    assert_eq!(bad, 0);
}

#[test]
fn gemm_m2_shapes() {
    const SHAPES: [(usize, usize, usize); 11] = [
        (1, 4096, 4096), (8, 288, 288), (16, 768, 288), (64, 64, 64), (64, 4096, 256), (128, 128, 128),
        (256, 256, 256), (512, 512, 512), (1024, 1024, 1024), (256, 11008, 4096), (4096, 512, 64),
    ];
    let mut total = 0;
    for (m, k, n) in SHAPES {
        let (a, b) = (random(m * k, 5), random(k * n, 6));
        // Like M2: the unblocked variants only run up to 2^28 multiply-adds.
        let small = m * k * n <= 1 << 28;
        for layout in LAYOUTS {
            let base = if small { Kernel::Ref } else { Kernel::Avx2 };
            let want = gemm(layout, &a, &b, m, k, n, 1, base);
            let (mut checked, mut bad) = (0, 0);
            for threads in THREADS {
                for kernel in [Kernel::Scalar, Kernel::Avx2] {
                    if kernel == Kernel::Scalar && !small {
                        continue;
                    }
                    checked += 1;
                    bad += differs(&want, &gemm(layout, &a, &b, m, k, n, threads, kernel)) as usize;
                }
            }
            println!("gemm {m}x{k}x{n} {layout:?} vs {base:?}/t1: {checked} variants, {bad} mismatches");
            total += bad;
        }
    }
    assert_eq!(total, 0);
}

#[test]
fn sum8_lengths() {
    let mut bad = 0;
    for len in [0, 1, 7, 8, 9, 4095, 4096, 4097, 3 * 4096 + 5] {
        let x = random(len, 7);
        let want = sum8(&x, Kernel::Ref).to_bits();
        bad += [Kernel::Scalar, Kernel::Avx2].iter().filter(|&&k| sum8(&x, k).to_bits() != want).count();
    }
    println!("sum8: {bad} mismatches");
    assert_eq!(bad, 0);
}

#[test]
fn elementwise_functions() {
    let mut bad = 0;
    for len in 1..=80 {
        let x: Vec<f32> = random(len, 8).iter().map(|v| v * 100.0).collect();
        for f in [exp_slice, log_slice, tanh_slice] {
            let run = |kernel| {
                let mut out = vec![0.0; len];
                f(&x, &mut out, kernel);
                out
            };
            let want = run(Kernel::Ref);
            bad += [Kernel::Scalar, Kernel::Avx2].iter().filter(|&&k| differs(&want, &run(k))).count();
        }
    }
    println!("exp/log/tanh: {bad} mismatches");
    assert_eq!(bad, 0);
}
