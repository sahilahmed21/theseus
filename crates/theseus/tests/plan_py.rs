//! PLAN M1 acceptance 6: tools/plan.py and the Rust plan name the same samples.

use std::process::Command;
use theseus::sample_hash;
use theseus_bits::data::{plan, DataSpec};

#[test]
fn python_plan_matches_rust() {
    // A seed with both 32-bit halves non-zero exercises the Philox key split.
    let d = DataSpec { seed: 0x0123_4567_89ab_cdef, records: 4000, batch: 64, shards: 8 };
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/plan.py");
    let args = [("seed", d.seed), ("records", d.records), ("batch", d.batch), ("shards", d.shards), ("steps", 300)];
    let out = Command::new("python3")
        .arg("-I")
        .arg(script)
        .args(args.iter().flat_map(|(k, v)| [format!("--{k}"), v.to_string()]))
        .output()
        .expect("python3");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let mut want = Vec::new();
    for t in 0..300 {
        for (s, ids) in plan(d, t).iter().enumerate() {
            let hash: String = sample_hash(ids).iter().map(|b| format!("{b:02x}")).collect();
            let list: Vec<String> = ids.iter().map(u64::to_string).collect();
            want.push(format!("{t} {s} {hash} {}", list.join(",")));
        }
    }
    let got: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(got.len(), want.len());
    let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
    println!("plan.py vs Rust: {} shard lines ({} sample ids), {bad} differ", want.len(), 300 * d.batch);
    assert_eq!(bad, 0);
}
