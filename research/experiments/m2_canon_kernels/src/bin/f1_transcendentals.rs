//! F1: are spec-owned exp/log (built only from IEEE +, -, *, /, fma and bit ops)
//! bitwise identical between a scalar and an AVX2 implementation for ALL 2^32
//! inputs, and how accurate are they vs an f64 reference and vs system libm?
//!
//! Spec (v0):
//!   exp: NaN -> input unchanged; x clamped to [-87, 88]; n = rne(x*log2e) via
//!        fma(x, log2e, 1.5*2^23); r = x - n*ln2 (Cody-Waite, two fma); Taylor
//!        degree 7 by fma Horner; result = p * 2^n.
//!   log: NaN -> input; x < 0 -> canonical NaN 0x7fc00000; x clamped to
//!        [f32::MIN_POSITIVE, f32::MAX]; m in [sqrt(.5), sqrt(2)), s = (m-1)/(m+1),
//!        log m = 2 s (1 + z/3 + z^2/5 + z^3/7 + z^4/9), z = s^2; + e*ln2.
//! Run: cargo run --release --bin f1_transcendentals

use std::arch::x86_64::*;

const LOG2E: f32 = 1.442_695_04;
const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
const C: [f32; 8] = [1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0];
const L: [f32; 5] = [1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0];
const SQRT_HALF_BITS: i32 = 0x3f35_04f3;
const QNAN: u32 = 0x7fc0_0000;

fn exp_s(x: f32) -> f32 {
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

fn log_s(x: f32) -> f32 {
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

fn ulps(got: f32, exact: f64) -> f64 {
    let r = exact as f32;
    let ulp = (f32::from_bits(r.to_bits() + 1) - r) as f64;
    (got as f64 - exact).abs() / ulp
}

#[derive(Default)]
struct Stats {
    mismatch: u64,
    exp_n: u64,
    exp_max_ulp: f64,
    exp_cr: u64,
    libm_max_ulp: f64,
    libm_cr: u64,
    exp_ne_libm: u64,
    log_n: u64,
    log_max_ulp: f64,
    log_cr: u64,
}

fn scan(lo: u64, hi: u64) -> Stats {
    let mut s = Stats::default();
    let mut buf = [0f32; 8];
    let (mut ve, mut vl) = ([0f32; 8], [0f32; 8]);
    let mut i = lo;
    while i < hi {
        for (l, b) in buf.iter_mut().enumerate() {
            *b = f32::from_bits((i + l as u64) as u32);
        }
        // SAFETY: main() checks avx2+fma.
        unsafe {
            let v = _mm256_loadu_ps(buf.as_ptr());
            _mm256_storeu_ps(ve.as_mut_ptr(), exp_v(v));
            _mm256_storeu_ps(vl.as_mut_ptr(), log_v(v));
        }
        for l in 0..8 {
            let x = buf[l];
            let (es, ls) = (exp_s(x), log_s(x));
            s.mismatch += (es.to_bits() != ve[l].to_bits()) as u64 + (ls.to_bits() != vl[l].to_bits()) as u64;
            if (-87.0..=88.0).contains(&x) {
                let ex = (x as f64).exp();
                let u = ulps(es, ex);
                s.exp_n += 1;
                s.exp_max_ulp = s.exp_max_ulp.max(u);
                s.exp_cr += (es == ex as f32) as u64;
                let g = x.exp(); // system libm expf
                s.libm_max_ulp = s.libm_max_ulp.max(ulps(g, ex));
                s.libm_cr += (g == ex as f32) as u64;
                s.exp_ne_libm += (g.to_bits() != es.to_bits()) as u64;
            }
            if x.is_normal() && x > 0.0 && x != 1.0 {
                let lx = (x as f64).ln();
                s.log_n += 1;
                s.log_max_ulp = s.log_max_ulp.max(ulps(ls, lx));
                s.log_cr += (ls == lx as f32) as u64;
            }
        }
        i += 8;
    }
    s
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let threads = 12u64;
    let total = 1u64 << 32;
    let per = total / threads / 8 * 8;
    let parts: Vec<Stats> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let hi = if t == threads - 1 { total } else { (t + 1) * per };
                sc.spawn(move || scan(t * per, hi))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut a = Stats::default();
    for p in parts {
        a.mismatch += p.mismatch;
        a.exp_n += p.exp_n;
        a.exp_cr += p.exp_cr;
        a.libm_cr += p.libm_cr;
        a.exp_ne_libm += p.exp_ne_libm;
        a.log_n += p.log_n;
        a.log_cr += p.log_cr;
        a.exp_max_ulp = a.exp_max_ulp.max(p.exp_max_ulp);
        a.libm_max_ulp = a.libm_max_ulp.max(p.libm_max_ulp);
        a.log_max_ulp = a.log_max_ulp.max(p.log_max_ulp);
    }
    println!("all 2^32 inputs: scalar vs AVX2 bit mismatches (exp + log): {}", a.mismatch);
    println!(
        "exp on [-87,88] ({} inputs): max {:.3} ulp, correctly rounded {:.4}%",
        a.exp_n, a.exp_max_ulp, 100.0 * a.exp_cr as f64 / a.exp_n as f64
    );
    println!(
        "system libm expf same range: max {:.3} ulp, correctly rounded {:.4}%; differs from spec exp on {} inputs ({:.3}%)",
        a.libm_max_ulp,
        100.0 * a.libm_cr as f64 / a.exp_n as f64,
        a.exp_ne_libm,
        100.0 * a.exp_ne_libm as f64 / a.exp_n as f64
    );
    println!(
        "log on positive normals ({} inputs): max {:.3} ulp, correctly rounded {:.4}%",
        a.log_n, a.log_max_ulp, 100.0 * a.log_cr as f64 / a.log_n as f64
    );
    assert_eq!(a.mismatch, 0);
}
