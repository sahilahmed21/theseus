//! GPT ops and the GPT shard gradient (PLAN M5, SPEC section 5.2).
//!
//! Matrices are row-major. A "token row" matrix holds n samples of t tokens,
//! sample after sample. Every accumulation runs in ascending token order, the
//! causal mask is a loop bound, and threads split samples and outputs only.

use crate::data::{key, philox4x32};
use crate::kernels::{chain, gemm, sum8, Layout};
use crate::math::{softmax_exp, tanh_slice};
use crate::model::softmax_ce;
use crate::{assert_mxcsr, avx2, Kernel};

pub const RMS_EPS: f32 = f32::from_bits(0x3727_c5ac); // 1e-5
const GELU_K: f32 = f32::from_bits(0x3f4c_422a); // sqrt(2 / pi)
const GELU_C: f32 = f32::from_bits(0x3d37_2713); // 0.044715
const GELU_3C: f32 = f32::from_bits(0x3e09_5d4f); // 3 * 0.044715

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

// --- embedding -------------------------------------------------------------

/// `x[s, i] = wte[tokens[s, i]] + wpe[i]`; `tokens` holds rows of `t`.
pub fn embed(wte: &[f32], wpe: &[f32], tokens: &[u32], t: usize, d: usize) -> Vec<f32> {
    assert!(t * d <= wpe.len() && tokens.len().is_multiple_of(t));
    let mut x = Vec::with_capacity(tokens.len() * d);
    for (n, &tok) in tokens.iter().enumerate() {
        let row = &wte[tok as usize * d..][..d];
        x.extend(row.iter().zip(&wpe[(n % t) * d..][..d]).map(|(a, b)| a + b));
    }
    x
}

/// Scatter-add of `dx` into zeroed `dwte` and `dwpe`, in (sample, position) order.
pub fn embed_bwd(tokens: &[u32], t: usize, d: usize, dx: &[f32], vocab: usize, ctx: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(dx.len(), tokens.len() * d);
    let (mut dwte, mut dwpe) = (vec![0.0f32; vocab * d], vec![0.0f32; ctx * d]);
    for (n, (&tok, row)) in tokens.iter().zip(dx.chunks(d)).enumerate() {
        dwte[tok as usize * d..][..d].iter_mut().zip(row).for_each(|(g, v)| *g += v);
        dwpe[(n % t) * d..][..d].iter_mut().zip(row).for_each(|(g, v)| *g += v);
    }
    (dwte, dwpe)
}

// --- RMSNorm ---------------------------------------------------------------

/// `y = g * (x / sqrt(SUM8(x * x) / d + eps))`, row by row.
/// Returns `(y, x / s, s)`; the last two are for the backward pass.
pub fn rmsnorm(x: &[f32], g: &[f32], kernel: Kernel) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = g.len();
    assert!(d > 0 && x.len().is_multiple_of(d));
    let (mut y, mut xhat, mut s) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()), Vec::new());
    for row in x.chunks(d) {
        let sq: Vec<f32> = row.iter().map(|&v| v * v).collect();
        let norm = (sum8(&sq, kernel) / d as f32 + RMS_EPS).sqrt();
        for (&v, &g) in row.iter().zip(g) {
            let h = v / norm;
            xhat.push(h);
            y.push(g * h);
        }
        s.push(norm);
    }
    (y, xhat, s)
}

/// Returns `(dx, dg)`. `dg` is a DOT chain over the rows.
pub fn rmsnorm_bwd(xhat: &[f32], s: &[f32], g: &[f32], dy: &[f32], kernel: Kernel) -> (Vec<f32>, Vec<f32>) {
    let d = g.len();
    assert!(dy.len() == xhat.len() && xhat.len() == s.len() * d);
    let mut dg = vec![0.0f32; d];
    let mut dx = Vec::with_capacity(dy.len());
    for ((h, dy), &norm) in xhat.chunks(d).zip(dy.chunks(d)).zip(s) {
        let u: Vec<f32> = dy.iter().zip(g).map(|(a, b)| a * b).collect();
        let uh: Vec<f32> = u.iter().zip(h).map(|(a, b)| a * b).collect();
        let k = sum8(&uh, kernel) / d as f32;
        dx.extend(u.iter().zip(h).map(|(&u, &h)| (u - h * k) / norm));
        dg.iter_mut().zip(dy).zip(h).for_each(|((c, &dy), &h)| *c = dy.mul_add(h, *c));
    }
    (dx, dg)
}

// --- GELU (tanh form) ------------------------------------------------------

/// `y = (0.5 * x) * (1 + tanh(K * (x + C * (x * x * x))))`. Returns `(y, tanh)`.
pub fn gelu(x: &[f32], kernel: Kernel) -> (Vec<f32>, Vec<f32>) {
    let u: Vec<f32> = x.iter().map(|&v| GELU_K * (v + GELU_C * ((v * v) * v))).collect();
    let mut t = vec![0.0; x.len()];
    tanh_slice(&u, &mut t, kernel);
    let y = x.iter().zip(&t).map(|(&v, &t)| (0.5 * v) * (1.0 + t)).collect();
    (y, t)
}

pub fn gelu_bwd(x: &[f32], t: &[f32], dy: &[f32]) -> Vec<f32> {
    assert!(x.len() == t.len() && x.len() == dy.len());
    x.iter()
        .zip(t)
        .zip(dy)
        .map(|((&v, &t), &dy)| {
            let slope = (0.5 * v) * (1.0 - t * t);
            dy * (0.5 * (1.0 + t) + slope * (GELU_K * (1.0 + GELU_3C * (v * v))))
        })
        .collect()
}

// --- causal multi-head attention -------------------------------------------

/// The last key position that query position `i` of `t` attends to.
fn last(i: usize, t: usize) -> usize {
    // NC (PLAN M5 acceptance 5): position i also sees i + 1.
    #[cfg(feature = "inject-mask-off-by-one")]
    return (i + 1).min(t - 1);
    #[cfg(not(feature = "inject-mask-off-by-one"))]
    {
        let _ = t;
        i
    }
}

/// Softmax of one row of scores, in place. Same order as `softmax_ce`.
fn softmax_row(z: &mut [f32], kernel: Kernel) {
    let mu = z[1..].iter().fold(z[0], |mu, &v| if v > mu { v } else { mu });
    let shifted: Vec<f32> = z.iter().map(|&v| v - mu).collect();
    softmax_exp(&shifted, z, kernel);
    let sigma = sum8(z, kernel);
    z.iter_mut().for_each(|v| *v /= sigma);
}

/// `acc[j] = fma(a, b[j], acc[j])`: one step of many DOT chains.
fn fma_row(a: f32, b: &[f32], acc: &mut [f32], kernel: Kernel) {
    if kernel == Kernel::Avx2 {
        avx2::fma_row(a, b, acc);
    } else {
        acc.iter_mut().zip(b).for_each(|(c, &b)| *c = a.mul_add(b, *c));
    }
}

/// Copies head `h` of sample `s` out of a token-row matrix: t x dh.
fn take(m: &[f32], s: usize, h: usize, t: usize, d: usize, dh: usize) -> Vec<f32> {
    (0..t).flat_map(|i| &m[(s * t + i) * d + h * dh..][..dh]).copied().collect()
}

fn transpose(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|i| m[(i % rows) * cols + i / rows]).collect()
}

/// Reference: one head of one sample, forward. `q`, `k`, `v` are t x dh.
/// Returns `(o: t x dh, p: t x t)`; `p` is zero where the mask excludes.
fn head_ref(q: &[f32], k: &[f32], v: &[f32], t: usize, dh: usize) -> (Vec<f32>, Vec<f32>) {
    let scale = (dh as f32).sqrt();
    let (mut o, mut p) = (vec![0.0f32; t * dh], vec![0.0f32; t * t]);
    for i in 0..t {
        let row = &mut p[i * t..][..last(i, t) + 1];
        for (j, z) in row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for c in 0..dh {
                acc = q[i * dh + c].mul_add(k[j * dh + c], acc);
            }
            *z = acc / scale;
        }
        softmax_row(row, Kernel::Ref);
        for c in 0..dh {
            let mut acc = 0.0f32;
            for (j, &pj) in row.iter().enumerate() {
                acc = pj.mul_add(v[j * dh + c], acc);
            }
            o[i * dh + c] = acc;
        }
    }
    (o, p)
}

/// `head_ref` with the DOT chains run side by side.
fn head_fast(q: &[f32], k: &[f32], v: &[f32], t: usize, dh: usize, kernel: Kernel) -> (Vec<f32>, Vec<f32>) {
    let scale = (dh as f32).sqrt();
    let kt = transpose(k, t, dh);
    let (mut o, mut p) = (vec![0.0f32; t * dh], vec![0.0f32; t * t]);
    for i in 0..t {
        let row = &mut p[i * t..][..last(i, t) + 1];
        for c in 0..dh {
            fma_row(q[i * dh + c], &kt[c * t..][..row.len()], row, kernel);
        }
        row.iter_mut().for_each(|z| *z /= scale);
        softmax_row(row, kernel);
        for (j, &pj) in row.iter().enumerate() {
            fma_row(pj, &v[j * dh..][..dh], &mut o[i * dh..][..dh], kernel);
        }
    }
    (o, p)
}

/// The score gradient of one query row: `p * (dp - c) / scale`, `c = DOT(p, dp)`.
fn softmax_row_bwd(p: &[f32], dp: &[f32], scale: f32, ds: &mut [f32]) {
    let c = p.iter().zip(dp).fold(0.0f32, |c, (&p, &d)| p.mul_add(d, c));
    for ((s, &p), &d) in ds.iter_mut().zip(p).zip(dp) {
        *s = (p * (d - c)) / scale;
    }
}

type HeadGrad = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Reference: one head of one sample, backward. Returns `(dq, dk, dv)`.
fn head_bwd_ref(q: &[f32], k: &[f32], v: &[f32], p: &[f32], d_o: &[f32], t: usize, dh: usize) -> HeadGrad {
    let scale = (dh as f32).sqrt();
    let mut ds = vec![0.0f32; t * t];
    for i in 0..t {
        let len = last(i, t) + 1;
        let dp: Vec<f32> = (0..len)
            .map(|j| (0..dh).fold(0.0f32, |acc, c| d_o[i * dh + c].mul_add(v[j * dh + c], acc)))
            .collect();
        softmax_row_bwd(&p[i * t..][..len], &dp, scale, &mut ds[i * t..][..len]);
    }
    let (mut dq, mut dk, mut dv) = (vec![0.0f32; t * dh], vec![0.0f32; t * dh], vec![0.0f32; t * dh]);
    for x in 0..t {
        for c in 0..dh {
            for j in 0..=last(x, t) {
                dq[x * dh + c] = ds[x * t + j].mul_add(k[j * dh + c], dq[x * dh + c]);
            }
            for i in (0..t).filter(|&i| last(i, t) >= x) {
                dk[x * dh + c] = ds[i * t + x].mul_add(q[i * dh + c], dk[x * dh + c]);
                dv[x * dh + c] = p[i * t + x].mul_add(d_o[i * dh + c], dv[x * dh + c]);
            }
        }
    }
    (dq, dk, dv)
}

/// `head_bwd_ref` with the DOT chains run side by side.
#[allow(clippy::too_many_arguments)]
fn head_bwd_fast(q: &[f32], k: &[f32], v: &[f32], p: &[f32], d_o: &[f32], t: usize, dh: usize, kernel: Kernel) -> HeadGrad {
    let scale = (dh as f32).sqrt();
    let vt = transpose(v, t, dh);
    let (mut dq, mut dk, mut dv) = (vec![0.0f32; t * dh], vec![0.0f32; t * dh], vec![0.0f32; t * dh]);
    let (mut dp, mut ds) = (vec![0.0f32; t], vec![0.0f32; t]);
    for i in 0..t {
        let len = last(i, t) + 1;
        let (dp, ds, p) = (&mut dp[..len], &mut ds[..len], &p[i * t..][..len]);
        dp.fill(0.0);
        for c in 0..dh {
            fma_row(d_o[i * dh + c], &vt[c * t..][..len], dp, kernel);
        }
        softmax_row_bwd(p, dp, scale, ds);
        for j in 0..len {
            fma_row(ds[j], &k[j * dh..][..dh], &mut dq[i * dh..][..dh], kernel);
            fma_row(ds[j], &q[i * dh..][..dh], &mut dk[j * dh..][..dh], kernel);
            fma_row(p[j], &d_o[i * dh..][..dh], &mut dv[j * dh..][..dh], kernel);
        }
    }
    (dq, dk, dv)
}

/// `f(0..n)` on up to `threads` threads, results in index order.
fn par_map<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    assert!(threads >= 1);
    if threads == 1 || n < 2 {
        return (0..n).map(f).collect();
    }
    let per = n.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .step_by(per)
            .map(|start| scope.spawn(move || (start..n.min(start + per)).map(f).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("attention thread")).collect()
    })
}

/// Shape of a batch of attention inputs: n samples of t tokens, d wide.
#[derive(Clone, Copy, Debug)]
pub struct Attn {
    pub n: usize,
    pub t: usize,
    pub d: usize,
    pub heads: usize,
}

impl Attn {
    fn dh(self) -> usize {
        assert!(self.t > 0 && self.heads > 0 && self.d.is_multiple_of(self.heads));
        self.d / self.heads
    }

    fn put(self, out: &mut [f32], unit: usize, m: &[f32]) {
        let (s, h, dh) = (unit / self.heads, unit % self.heads, self.dh());
        for (i, row) in m.chunks(dh).enumerate() {
            out[(s * self.t + i) * self.d + h * dh..][..dh].copy_from_slice(row);
        }
    }

    /// Returns `(o, probs)`; `probs` is one t x t matrix per (sample, head).
    pub fn forward(self, q: &[f32], k: &[f32], v: &[f32], threads: usize, kernel: Kernel) -> (Vec<f32>, Vec<f32>) {
        let Attn { n, t, d, heads } = self;
        let dh = self.dh();
        assert!([q, k, v].iter().all(|m| m.len() == n * t * d));
        let units = par_map(n * heads, threads, |u| {
            let take = |m| take(m, u / heads, u % heads, t, d, dh);
            if kernel == Kernel::Ref {
                head_ref(&take(q), &take(k), &take(v), t, dh)
            } else {
                head_fast(&take(q), &take(k), &take(v), t, dh, kernel)
            }
        });
        let mut o = vec![0.0; n * t * d];
        let mut probs = Vec::with_capacity(n * heads * t * t);
        for (u, (head, p)) in units.into_iter().enumerate() {
            self.put(&mut o, u, &head);
            probs.extend(p);
        }
        (o, probs)
    }

    /// Returns `(dq, dk, dv)`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(self, q: &[f32], k: &[f32], v: &[f32], probs: &[f32], d_o: &[f32], threads: usize, kernel: Kernel) -> HeadGrad {
        let Attn { n, t, d, heads } = self;
        let dh = self.dh();
        assert!([q, k, v, d_o].iter().all(|m| m.len() == n * t * d) && probs.len() == n * heads * t * t);
        let units = par_map(n * heads, threads, |u| {
            let take = |m| take(m, u / heads, u % heads, t, d, dh);
            let (q, k, v, d_o, p) = (take(q), take(k), take(v), take(d_o), &probs[u * t * t..][..t * t]);
            if kernel == Kernel::Ref {
                head_bwd_ref(&q, &k, &v, p, &d_o, t, dh)
            } else {
                head_bwd_fast(&q, &k, &v, p, &d_o, t, dh, kernel)
            }
        });
        let zero = || vec![0.0; n * t * d];
        let (mut dq, mut dk, mut dv) = (zero(), zero(), zero());
        for (u, (a, b, c)) in units.iter().enumerate() {
            self.put(&mut dq, u, a);
            self.put(&mut dk, u, b);
            self.put(&mut dv, u, c);
        }
        (dq, dk, dv)
    }
}

// --- model -----------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub heads: usize,
    pub layers: usize,
    pub d_ff: usize,
}

/// Element counts of a block's tensors, in canonical order:
/// ln1, wq, wk, wv, wo, ln2, w1, w2.
fn block_lens(c: Config) -> [usize; 8] {
    let (d, f) = (c.d, c.d_ff);
    [d, d * d, d * d, d * d, d * d, d, d * f, f * d]
}

impl Config {
    pub fn block_params(self) -> usize {
        block_lens(self).iter().sum()
    }

    /// Canonical order: wte, wpe, the blocks, lnf. The head is wte.
    pub fn n_params(self) -> usize {
        (self.vocab + self.ctx) * self.d + self.layers * self.block_params() + self.d
    }
}

const BLOCK_NAMES: [&str; 8] = ["ln1", "wq", "wk", "wv", "wo", "ln2", "w1", "w2"];

impl Config {
    /// (name, shape) of every tensor, in canonical order (SPEC 5.2 item 2).
    pub fn tensors(self) -> Vec<(String, Vec<usize>)> {
        let (d, f) = (self.d, self.d_ff);
        let shapes: [&[usize]; 8] = [&[d], &[d, d], &[d, d], &[d, d], &[d, d], &[d], &[d, f], &[f, d]];
        let mut out = vec![("wte".into(), vec![self.vocab, d]), ("wpe".into(), vec![self.ctx, d])];
        for l in 0..self.layers {
            out.extend(BLOCK_NAMES.iter().zip(shapes).map(|(name, shape)| (format!("b{l}.{name}"), shape.to_vec())));
        }
        out.push(("lnf".into(), vec![d]));
        out
    }

    /// S0 (SPEC 5.2 item 12): RMSNorm gains 1; every other element uniform in
    /// [-a, a), a = 1/sqrt(rows) for a matrix and 1/sqrt(d) for `wte`, `wpe`.
    /// Philox counter (tensor index, element index, 0, 1), as in the MLP.
    pub fn init_params(self, seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_params());
        for (t, (_, shape)) in self.tensors().iter().enumerate() {
            if shape.len() == 1 {
                out.extend(std::iter::repeat_n(1.0, shape[0]));
                continue;
            }
            let fan_in = if t < 2 { self.d } else { shape[0] };
            let a = 1.0 / (fan_in as f32).sqrt();
            out.extend((0..shape[0] * shape[1]).map(|i| {
                let r = philox4x32(key(seed), [t as u32, i as u32, 0, 1])[0];
                let u = (r >> 8) as f32 / (1u32 << 24) as f32;
                (u + u - 1.0) * a
            }));
        }
        out
    }
}

fn split_block(c: Config, p: &[f32]) -> [&[f32]; 8] {
    assert_eq!(p.len(), c.block_params());
    let mut rest = p;
    block_lens(c).map(|len| {
        let (head, tail) = rest.split_at(len);
        rest = tail;
        head
    })
}

/// The threads and kernel of one call: physical choices.
#[derive(Clone, Copy, Debug)]
pub struct Exec {
    pub threads: usize,
    pub kernel: Kernel,
}

impl Exec {
    fn mul(self, layout: Layout, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        gemm(layout, a, b, m, k, n, self.threads, self.kernel)
    }
}

/// What a block's backward pass needs from its forward pass.
pub struct BlockCache {
    norm1: (Vec<f32>, Vec<f32>),
    h1: Vec<f32>,
    qkv: [Vec<f32>; 3],
    probs: Vec<f32>,
    o: Vec<f32>,
    norm2: (Vec<f32>, Vec<f32>),
    h2: Vec<f32>,
    z: Vec<f32>,
    tanh: Vec<f32>,
    g: Vec<f32>,
}

/// `x + attn(norm(x))`, then `x + ffn(norm(x))`, for n samples of t tokens.
pub fn block(c: Config, p: &[f32], x: &[f32], n: usize, t: usize, ex: Exec) -> (Vec<f32>, BlockCache) {
    let (d, f, rows) = (c.d, c.d_ff, n * t);
    let [ln1, wq, wk, wv, wo, ln2, w1, w2] = split_block(c, p);
    let a = Attn { n, t, d, heads: c.heads };
    let (h1, xhat1, s1) = rmsnorm(x, ln1, ex.kernel);
    let qkv = [wq, wk, wv].map(|w| ex.mul(Layout::Nn, &h1, w, rows, d, d));
    let (o, probs) = a.forward(&qkv[0], &qkv[1], &qkv[2], ex.threads, ex.kernel);
    let x = add(x, &ex.mul(Layout::Nn, &o, wo, rows, d, d));
    let (h2, xhat2, s2) = rmsnorm(&x, ln2, ex.kernel);
    let z = ex.mul(Layout::Nn, &h2, w1, rows, d, f);
    let (g, tanh) = gelu(&z, ex.kernel);
    let out = add(&x, &ex.mul(Layout::Nn, &g, w2, rows, f, d));
    (out, BlockCache { norm1: (xhat1, s1), h1, qkv, probs, o, norm2: (xhat2, s2), h2, z, tanh, g })
}

/// Returns `(dx, dparams)`, `dparams` flat in the block's canonical order.
pub fn block_bwd(c: Config, p: &[f32], cache: &BlockCache, d_out: &[f32], n: usize, t: usize, ex: Exec) -> (Vec<f32>, Vec<f32>) {
    let (d, f, rows) = (c.d, c.d_ff, n * t);
    let [ln1, wq, wk, wv, wo, ln2, w1, w2] = split_block(c, p);
    let a = Attn { n, t, d, heads: c.heads };

    let dg = ex.mul(Layout::Nt, d_out, w2, rows, d, f);
    let dw2 = ex.mul(Layout::Tn, &cache.g, d_out, f, rows, d);
    let dz = gelu_bwd(&cache.z, &cache.tanh, &dg);
    let dh2 = ex.mul(Layout::Nt, &dz, w1, rows, f, d);
    let dw1 = ex.mul(Layout::Tn, &cache.h2, &dz, d, rows, f);
    let (dn2, dln2) = rmsnorm_bwd(&cache.norm2.0, &cache.norm2.1, ln2, &dh2, ex.kernel);
    let dx = add(d_out, &dn2);

    let d_o = ex.mul(Layout::Nt, &dx, wo, rows, d, d);
    let dwo = ex.mul(Layout::Tn, &cache.o, &dx, d, rows, d);
    let [q, k, v] = &cache.qkv;
    let (dq, dk, dv) = a.backward(q, k, v, &cache.probs, &d_o, ex.threads, ex.kernel);
    let [dwq, dwk, dwv] = [&dq, &dk, &dv].map(|g| ex.mul(Layout::Tn, &cache.h1, g, d, rows, d));
    let [hq, hk, hv] = [(&dq, wq), (&dk, wk), (&dv, wv)].map(|(g, w)| ex.mul(Layout::Nt, g, w, rows, d, d));
    let dh1 = add(&add(&hq, &hk), &hv); // fixed order: q, k, v
    let (dn1, dln1) = rmsnorm_bwd(&cache.norm1.0, &cache.norm1.1, ln1, &dh1, ex.kernel);

    (add(&dx, &dn1), [dln1, dwq, dwk, dwv, dwo, dln2, dw1, dw2].concat())
}

/// The forward pass of the whole model, with what the backward pass needs.
struct Forward<'a> {
    wte: &'a [f32],
    lnf: &'a [f32],
    blocks: Vec<&'a [f32]>,
    caches: Vec<BlockCache>,
    xhat: Vec<f32>,
    s: Vec<f32>,
    h: Vec<f32>,
}

fn run<'a>(c: Config, params: &'a [f32], tokens: &[u32], t: usize, ex: Exec) -> Forward<'a> {
    assert_mxcsr();
    assert_eq!(params.len(), c.n_params());
    assert!(t > 0 && t <= c.ctx && tokens.len().is_multiple_of(t));
    let (d, rows) = (c.d, tokens.len());
    let n = rows / t;
    let (wte, rest) = params.split_at(c.vocab * d);
    let (wpe, rest) = rest.split_at(c.ctx * d);
    let (body, lnf) = rest.split_at(c.layers * c.block_params());
    let blocks: Vec<&[f32]> = body.chunks(c.block_params()).collect();

    let mut x = embed(wte, wpe, tokens, t, d);
    let mut caches = Vec::with_capacity(c.layers);
    for p in &blocks {
        let (out, cache) = block(c, p, &x, n, t, ex);
        x = out;
        caches.push(cache);
    }
    let (h, xhat, s) = rmsnorm(&x, lnf, ex.kernel);
    Forward { wte, lnf, blocks, caches, xhat, s, h }
}

/// Logits, `tokens.len()` rows of `vocab`.
pub fn logits(c: Config, params: &[f32], tokens: &[u32], t: usize, ex: Exec) -> Vec<f32> {
    let f = run(c, params, tokens, t, ex);
    ex.mul(Layout::Nt, &f.h, f.wte, tokens.len(), c.d, c.vocab)
}

/// The tied head and CE: `logits = h * wte^T`, one loss per token.
pub struct Head {
    pub logits: Vec<f32>,
    /// Per token, in (sample, position) order.
    pub losses: Vec<f32>,
    /// The head's part of the gradient of `wte`: a DOT chain over tokens.
    pub dwte: Vec<f32>,
    pub dh: Vec<f32>,
}

pub fn head(wte: &[f32], h: &[f32], targets: &[u32], d: usize, ex: Exec) -> Head {
    let (v, rows) = (wte.len() / d, targets.len());
    let logits = ex.mul(Layout::Nt, h, wte, rows, d, v);
    let mut dz = vec![0.0; rows * v];
    let losses = logits
        .chunks(v)
        .zip(dz.chunks_mut(v))
        .zip(targets)
        .map(|((z, dz), &y)| softmax_ce(z, y as usize, dz, ex.kernel))
        .collect();
    let dwte = ex.mul(Layout::Tn, &dz, h, v, rows, d);
    let dh = ex.mul(Layout::Nn, &dz, wte, rows, v, d);
    Head { logits, losses, dwte, dh }
}

/// Gradient, loss sum and token count of one shard. `tokens` and `targets` hold
/// rows of `t`, samples in order. As in the MLP, nothing is divided by N here.
pub fn shard_grad(c: Config, params: &[f32], tokens: &[u32], targets: &[u32], t: usize, ex: Exec) -> (Vec<f32>, f32, u32) {
    shard_grad_traced(c, params, tokens, targets, t, ex, &mut |_, _| {})
}

/// `shard_grad`, reporting every op output to `op` in program order.
#[allow(clippy::too_many_arguments)]
pub fn shard_grad_traced(
    c: Config,
    params: &[f32],
    tokens: &[u32],
    targets: &[u32],
    t: usize,
    ex: Exec,
    op: &mut dyn FnMut(&str, &[f32]),
) -> (Vec<f32>, f32, u32) {
    assert_eq!(tokens.len(), targets.len());
    let f = run(c, params, tokens, t, ex);
    for (l, b) in f.caches.iter().enumerate() {
        let [q, k, v] = &b.qkv;
        for (name, out) in [("h1", &b.h1), ("q", q), ("k", k), ("v", v), ("probs", &b.probs), ("o", &b.o), ("h2", &b.h2), ("z", &b.z), ("gelu", &b.g)] {
            op(&format!("fwd.b{l}.{name}"), out);
        }
    }
    op("fwd.lnf", &f.h);
    let (d, v, rows) = (c.d, c.vocab, tokens.len());
    let n = rows / t;

    let Head { losses, dwte: dhead, dh, .. } = head(f.wte, &f.h, targets, d, ex);
    op("fwd.loss", &losses);
    op("bwd.head.dwte", &dhead);
    op("bwd.head.dh", &dh);
    let (mut dx, dlnf) = rmsnorm_bwd(&f.xhat, &f.s, f.lnf, &dh, ex.kernel);
    let mut dblocks = vec![Vec::new(); c.layers];
    for l in (0..c.layers).rev() {
        (dx, dblocks[l]) = block_bwd(c, f.blocks[l], &f.caches[l], &dx, n, t, ex);
        op(&format!("bwd.b{l}.dx"), &dx);
        op(&format!("bwd.b{l}.dparams"), &dblocks[l]);
    }
    let (demb, dwpe) = embed_bwd(tokens, t, d, &dx, v, c.ctx);

    let grad = [add(&dhead, &demb), dwpe, dblocks.concat(), dlnf].concat();
    let loss_sum = chain(losses);
    op("loss_sum", &[loss_sum]);
    (grad, loss_sum, rows as u32)
}
