//! O3 bridge (tools/oracle_gpt.py): runs one GPT op on arrays read from stdin and
//! writes its outputs and gradients to stdout. All values are 4-byte LE.
//! Header: op, vocab, ctx, d, heads, layers, d_ff, n, t.

use std::io::{Read, Write};
use theseus_bits::gpt::{self, Attn, Config, Exec};
use theseus_bits::Kernel;

fn main() {
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).expect("stdin");
    let mut words = bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w));
    let head: [usize; 9] = std::array::from_fn(|_| words.next().expect("header") as usize);
    let [op, vocab, ctx, d, heads, layers, d_ff, n, t] = head;
    let c = Config { vocab, ctx, d, heads, layers, d_ff };
    let ex = Exec { threads: 4, kernel: Kernel::Avx2 };
    let rows = n * t;
    let ints = |words: &mut dyn Iterator<Item = u32>, len: usize| -> Vec<u32> {
        let v: Vec<u32> = words.take(len).collect();
        assert_eq!(v.len(), len, "short input");
        v
    };
    let mut floats = |len: usize| -> Vec<f32> { ints(&mut words, len).into_iter().map(f32::from_bits).collect() };

    let out: Vec<Vec<f32>> = match op {
        0 => {
            let (wte, wpe) = (floats(vocab * d), floats(ctx * d));
            let tokens: Vec<u32> = floats(rows).iter().map(|v| v.to_bits()).collect();
            let dx = floats(rows * d);
            let x = gpt::embed(&wte, &wpe, &tokens, t, d);
            let (dwte, dwpe) = gpt::embed_bwd(&tokens, t, d, &dx, vocab, ctx);
            vec![x, dwte, dwpe]
        }
        1 => {
            let (g, x, dy) = (floats(d), floats(rows * d), floats(rows * d));
            let (y, xhat, s) = gpt::rmsnorm(&x, &g, ex.kernel);
            let (dx, dg) = gpt::rmsnorm_bwd(&xhat, &s, &g, &dy, ex.kernel);
            vec![y, dx, dg]
        }
        2 => {
            let a = Attn { n, t, d, heads };
            let [q, k, v, d_o] = std::array::from_fn(|_| floats(rows * d));
            let (o, probs) = a.forward(&q, &k, &v, ex.threads, ex.kernel);
            let (dq, dk, dv) = a.backward(&q, &k, &v, &probs, &d_o, ex.threads, ex.kernel);
            vec![o, dq, dk, dv]
        }
        3 => {
            let (x, dy) = (floats(rows * d), floats(rows * d));
            let (y, tanh) = gpt::gelu(&x, ex.kernel);
            let dx = gpt::gelu_bwd(&x, &tanh, &dy);
            vec![y, dx]
        }
        4 => {
            let (wte, h) = (floats(vocab * d), floats(rows * d));
            let targets: Vec<u32> = floats(rows).iter().map(|v| v.to_bits()).collect();
            let f = gpt::head(&wte, &h, &targets, d, ex);
            vec![f.logits, f.losses, f.dwte, f.dh]
        }
        5 => {
            let (p, x, dy) = (floats(c.block_params()), floats(rows * d), floats(rows * d));
            let (y, cache) = gpt::block(c, &p, &x, n, t, ex);
            let (dx, dp) = gpt::block_bwd(c, &p, &cache, &dy, n, t, ex);
            vec![y, dx, dp]
        }
        6 => {
            let p = floats(c.n_params());
            let tokens: Vec<u32> = floats(rows).iter().map(|v| v.to_bits()).collect();
            let targets: Vec<u32> = floats(rows).iter().map(|v| v.to_bits()).collect();
            let logits = gpt::logits(c, &p, &tokens, t, ex);
            let (grad, loss, _) = gpt::shard_grad(c, &p, &tokens, &targets, t, ex);
            vec![logits, vec![loss], grad]
        }
        _ => panic!("unknown op {op}"),
    };
    let bytes: Vec<u8> = out.concat().iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    std::io::stdout().write_all(&bytes).expect("stdout");
}
