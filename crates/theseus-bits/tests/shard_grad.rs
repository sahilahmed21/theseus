//! PLAN M1 acceptance 5: `shard_grad(S, D_R(t)[s])` does not depend on the thread
//! count or the kernel. Detects NC-6 (split-K) and NC-15 (split shard).

use theseus_bits::data::{philox4x32, plan, DataSpec};
use theseus_bits::model::{init_params, shard_grad, D_IN, D_OUT};
use theseus_bits::Kernel;

#[test]
fn shard_grad_is_invariant_to_threads_and_kernel() {
    let spec = DataSpec { seed: 11, records: 4000, batch: 64, shards: 8 };
    let random = |a: u32, b: u32| philox4x32([0x7e57, 0], [a, b, 0, 0])[0];
    // Stand-in dataset: record i has features and a label derived from i alone.
    let feature = |i: u32, j: u32| (random(i, j) >> 8) as f32 / (1u32 << 23) as f32 - 1.0;

    let (mut checked, mut bad) = (0, 0);
    for case in 0..20u32 {
        let params = init_params(random(case, 100) as u64);
        let (t, s) = (random(case, 101) % 300, random(case, 102) % 8);
        let ids = &plan(spec, t as u64)[s as usize];
        let x: Vec<f32> = ids.iter().flat_map(|&i| (0..D_IN as u32).map(move |j| feature(i as u32, j))).collect();
        let y: Vec<u32> = ids.iter().map(|&i| random(i as u32, 103) % D_OUT as u32).collect();

        let run = |kernel, threads| {
            let (g, loss, n) = shard_grad(&params, &x, &y, kernel, threads);
            (g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), loss.to_bits(), n)
        };
        let want = run(Kernel::Ref, 1);
        for kernel in [Kernel::Ref, Kernel::Scalar, Kernel::Avx2] {
            for threads in [1, 2, 3, 4, 8] {
                checked += 1;
                bad += (run(kernel, threads) != want) as usize;
            }
        }
    }
    println!("shard_grad: {checked} variants over 20 (S, t, s), {bad} mismatches");
    assert_eq!(bad, 0);
}
