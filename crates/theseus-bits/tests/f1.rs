//! PLAN M1 acceptance 2: the ported exp/log over all 2^32 inputs.
//! Run: cargo test --release -p theseus-bits --test f1 -- --ignored --nocapture
#![allow(clippy::disallowed_methods)] // the f64 reference is the point

use theseus_bits::math::{exp_ref, exp_slice, log_ref, log_slice, softmax_exp};
use theseus_bits::Kernel;

#[derive(Default)]
struct Stats {
    exp_mismatch: u64,
    log_mismatch: u64,
    softmax_exp_mismatch: u64,
    exp_max_ulp: f64,
    log_max_ulp: f64,
}

/// Error in units of the f32 spacing just above |exact|.
fn ulps(got: f32, exact: f64) -> f64 {
    let r = (exact as f32).abs();
    (got as f64 - exact).abs() / (f32::from_bits(r.to_bits() + 1) - r) as f64
}

fn scan(lo: u64, hi: u64) -> Stats {
    const N: usize = 4096;
    let mut s = Stats::default();
    let (mut x, mut e, mut l, mut se) = ([0.0f32; N], [0.0f32; N], [0.0f32; N], [0.0f32; N]);
    for base in (lo..hi).step_by(N) {
        for (i, v) in x.iter_mut().enumerate() {
            *v = f32::from_bits((base + i as u64) as u32);
        }
        exp_slice(&x, &mut e, Kernel::Avx2);
        log_slice(&x, &mut l, Kernel::Avx2);
        softmax_exp(&x, &mut se, Kernel::Avx2);
        for i in 0..N {
            let v = x[i];
            let (es, ls) = (exp_ref(v), log_ref(v));
            s.exp_mismatch += (es.to_bits() != e[i].to_bits()) as u64;
            s.log_mismatch += (ls.to_bits() != l[i].to_bits()) as u64;
            s.softmax_exp_mismatch += (es.to_bits() != se[i].to_bits()) as u64;
            if (-87.0..=88.0).contains(&v) {
                s.exp_max_ulp = s.exp_max_ulp.max(ulps(es, (v as f64).exp()));
            }
            if v.is_normal() && v > 0.0 && v != 1.0 {
                s.log_max_ulp = s.log_max_ulp.max(ulps(ls, (v as f64).ln()));
            }
        }
    }
    s
}

#[test]
#[ignore = "exhaustive, minutes"]
fn exp_log_exhaustive() {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    let per = (1u64 << 32) / threads / 4096 * 4096;
    let s = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|t| sc.spawn(move || scan(t * per, if t == threads - 1 { 1 << 32 } else { (t + 1) * per })))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).fold(Stats::default(), |a, b| Stats {
            exp_mismatch: a.exp_mismatch + b.exp_mismatch,
            log_mismatch: a.log_mismatch + b.log_mismatch,
            softmax_exp_mismatch: a.softmax_exp_mismatch + b.softmax_exp_mismatch,
            exp_max_ulp: a.exp_max_ulp.max(b.exp_max_ulp),
            log_max_ulp: a.log_max_ulp.max(b.log_max_ulp),
        })
    });
    println!(
        "all 2^32: mismatches vs exp_ref/log_ref: exp {} log {} softmax_exp {}; max ULP exp {:.4} log {:.4}",
        s.exp_mismatch, s.log_mismatch, s.softmax_exp_mismatch, s.exp_max_ulp, s.log_max_ulp
    );
    assert_eq!((s.exp_mismatch, s.log_mismatch), (0, 0), "AVX2 differs from the scalar definition");
    assert_eq!(s.softmax_exp_mismatch, 0, "softmax does not use the SPEC exp");
    assert!(s.exp_max_ulp <= 0.94 && s.log_max_ulp <= 2.85, "ULP bound exceeded");
}
