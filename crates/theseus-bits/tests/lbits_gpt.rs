//! L-bits for the GPT ops (PLAN M5 acceptance 1): every kernel and thread count
//! gives the bits of the reference, on shapes that are not multiples of 8.

use theseus_bits::data::philox4x32;
use theseus_bits::gpt::{self, Attn, Config, Exec};
use theseus_bits::kernels::{gemm, Layout};
use theseus_bits::Kernel;

const THREADS: [usize; 5] = [1, 2, 3, 4, 8];
const FAST: [Kernel; 2] = [Kernel::Scalar, Kernel::Avx2];
const REF: Exec = Exec { threads: 1, kernel: Kernel::Ref };

/// Uniform-ish values in [-1, 1).
fn random(len: usize, stream: u32) -> Vec<f32> {
    (0..len)
        .map(|i| (philox4x32([stream, 1], [i as u32, 0, 0, 0])[0] >> 8) as f32 / (1u32 << 23) as f32 - 1.0)
        .collect()
}

fn tokens(len: usize, vocab: usize, stream: u32) -> Vec<u32> {
    (0..len).map(|i| philox4x32([stream, 2], [i as u32, 0, 0, 0])[0] % vocab as u32).collect()
}

fn bits(parts: &[&[f32]]) -> Vec<u32> {
    parts.iter().flat_map(|p| p.iter().map(|v| v.to_bits())).collect()
}

fn execs() -> impl Iterator<Item = Exec> {
    THREADS.into_iter().flat_map(|threads| FAST.map(|kernel| Exec { threads, kernel }))
}

/// The embedding has one implementation. Its backward is checked against an
/// independent one: a one-hot GEMM, whose chains run over tokens in order.
#[test]
fn embedding_scatter_is_the_one_hot_chain() {
    let mut bad = 0;
    for (vocab, d, n, t) in [(1, 1, 1, 1), (5, 7, 3, 9), (13, 8, 4, 17), (257, 24, 2, 33), (3, 31, 5, 12)] {
        let rows = n * t;
        let ids = tokens(rows, vocab, 1);
        let dx: Vec<f32> = random(rows * d, 2).iter().enumerate().map(|(i, v)| v * [1.0, 1e7, 1e-7][i % 3]).collect();
        let (dwte, dwpe) = gpt::embed_bwd(&ids, t, d, &dx, vocab, t + 2);
        let hot = |len: usize, at: &dyn Fn(usize) -> usize| (0..rows * len).map(|i| (at(i / len) == i % len) as u32 as f32).collect::<Vec<_>>();
        let want_wte = gemm(Layout::Tn, &hot(vocab, &|r| ids[r] as usize), &dx, vocab, rows, d, 1, Kernel::Ref);
        let want_wpe = gemm(Layout::Tn, &hot(t + 2, &|r| r % t), &dx, t + 2, rows, d, 1, Kernel::Ref);
        bad += (bits(&[&dwte, &dwpe]) != bits(&[&want_wte, &want_wpe])) as usize;
    }
    println!("embedding scatter vs one-hot gemm: {bad} mismatches");
    assert_eq!(bad, 0);
}

#[test]
fn rmsnorm_and_gelu() {
    let (mut checked, mut bad) = (0, 0);
    for d in (1..=40).chain([4095, 4096, 4097]) {
        let rows = 3;
        let (g, x, dy) = (random(d, 3), random(rows * d, 4), random(rows * d, 5));
        let run = |kernel| {
            let (y, xhat, s) = gpt::rmsnorm(&x, &g, kernel);
            let (dx, dg) = gpt::rmsnorm_bwd(&xhat, &s, &g, &dy, kernel);
            let (gy, tanh) = gpt::gelu(&x, kernel);
            let gdx = gpt::gelu_bwd(&x, &tanh, &dy);
            bits(&[&y, &dx, &dg, &gy, &gdx])
        };
        let want = run(Kernel::Ref);
        for kernel in FAST {
            checked += 1;
            bad += (run(kernel) != want) as usize;
        }
    }
    println!("rmsnorm + gelu: {checked} variants, {bad} mismatches");
    assert_eq!(bad, 0);
}

#[test]
fn attention_forward_and_backward() {
    let (mut checked, mut bad) = (0, 0);
    let lengths = (1..=17).chain([31, 32, 33, 64, 65]);
    for t in lengths {
        for (n, heads, dh) in [(1, 1, 1), (2, 3, 3), (1, 2, 5), (3, 1, 8), (2, 2, 13), (5, 1, 16), (1, 4, 19)] {
            let a = Attn { n, t, d: heads * dh, heads };
            let len = n * t * a.d;
            let (q, k, v, d_o) = (random(len, 6), random(len, 7), random(len, 8), random(len, 9));
            let run = |ex: Exec| {
                let (o, p) = a.forward(&q, &k, &v, ex.threads, ex.kernel);
                let (dq, dk, dv) = a.backward(&q, &k, &v, &p, &d_o, ex.threads, ex.kernel);
                bits(&[&o, &p, &dq, &dk, &dv])
            };
            let want = run(REF);
            for ex in execs() {
                checked += 1;
                bad += (run(ex) != want) as usize;
            }
        }
    }
    println!("attention: {checked} variants, {bad} mismatches");
    assert_eq!(bad, 0);
}

/// The tied head with CE over vocabularies around the SUM8 lane and block sizes.
#[test]
fn head_and_cross_entropy() {
    let (mut checked, mut bad) = (0, 0);
    for v in (1..=40).chain([255, 256, 257, 4095, 4096, 4097]) {
        let (d, rows) = (11, 5);
        let (wte, h, y) = (random(v * d, 10), random(rows * d, 11), tokens(rows, v, 12));
        let run = |ex| {
            let f = gpt::head(&wte, &h, &y, d, ex);
            bits(&[&f.logits, &f.losses, &f.dwte, &f.dh])
        };
        let want = run(REF);
        for ex in execs() {
            checked += 1;
            bad += (run(ex) != want) as usize;
        }
    }
    println!("head + CE: {checked} variants, {bad} mismatches");
    assert_eq!(bad, 0);
}

#[test]
fn gpt_shard_grad() {
    let (mut checked, mut bad) = (0, 0);
    let cases = [
        (Config { vocab: 11, ctx: 8, d: 8, heads: 2, layers: 2, d_ff: 16 }, 3, 6),
        (Config { vocab: 257, ctx: 17, d: 20, heads: 4, layers: 2, d_ff: 35 }, 2, 17),
        (Config { vocab: 50, ctx: 33, d: 24, heads: 3, layers: 1, d_ff: 96 }, 5, 33),
    ];
    for (i, (c, n, t)) in cases.into_iter().enumerate() {
        let p: Vec<f32> = random(c.n_params(), 20 + i as u32).iter().map(|v| v * 0.5).collect();
        let (x, y) = (tokens(n * t, c.vocab, 30), tokens(n * t, c.vocab, 31));
        let run = |ex| {
            let (g, loss, count) = gpt::shard_grad(c, &p, &x, &y, t, ex);
            assert_eq!(count as usize, n * t);
            bits(&[&g, &[loss], &gpt::logits(c, &p, &x, t, ex)])
        };
        let want = run(REF);
        for ex in execs() {
            checked += 1;
            bad += (run(ex) != want) as usize;
        }
    }
    println!("gpt shard_grad: {checked} variants, {bad} mismatches");
    assert_eq!(bad, 0);
}
