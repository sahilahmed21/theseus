//! PLAN M5 acceptance 5: changing token i + 1 leaves the logits at positions
//! <= i bitwise unchanged. Must fail under `inject-mask-off-by-one`.

use theseus_bits::data::philox4x32;
use theseus_bits::gpt::{logits, Config, Exec};
use theseus_bits::Kernel;

#[test]
fn future_tokens_do_not_leak() {
    let c = Config { vocab: 61, ctx: 19, d: 24, heads: 3, layers: 2, d_ff: 48 };
    let t = c.ctx;
    let random = |i: usize, s: u32| philox4x32([s, 3], [i as u32, 0, 0, 0])[0];
    let params: Vec<f32> = (0..c.n_params()).map(|i| (random(i, 1) >> 8) as f32 / (1u32 << 23) as f32 - 1.0).collect();
    let tokens: Vec<u32> = (0..2 * t).map(|i| random(i, 2) % c.vocab as u32).collect();
    let ex = Exec { threads: 2, kernel: Kernel::Avx2 };
    let base = logits(c, &params, &tokens, t, ex);
    let mut leaks = 0;
    for i in 0..t - 1 {
        let mut changed = tokens.clone();
        changed[i + 1] = (changed[i + 1] + 1) % c.vocab as u32;
        let got = logits(c, &params, &changed, t, ex);
        let prefix = (i + 1) * c.vocab;
        leaks += base[..prefix].iter().zip(&got[..prefix]).any(|(a, b)| a.to_bits() != b.to_bits()) as usize;
        // The perturbation must reach the positions that may see it, or the test is vacuous.
        assert_ne!(base[prefix..][..c.vocab], got[prefix..][..c.vocab], "token {} has no effect", i + 1);
    }
    assert_eq!(leaks, 0, "future token leaked at {leaks} of {} positions", t - 1);
}
