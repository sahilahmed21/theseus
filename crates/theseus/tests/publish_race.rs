//! TESTING section 2, L-store: 8 processes x 200 rounds racing on one name
//! give exactly one `Published` and seven `Identical` (F3 H1 for Rust).
//! The children are this test binary, re-executed.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use theseus::store::{publish, Published};

const PROCS: usize = 8;
const ROUNDS: usize = 200;
const ENV: &str = "THESEUS_RACE_DIR";

#[test]
fn race_child() {
    let Some(dir) = std::env::var_os(ENV).map(PathBuf::from) else { return };
    let mut lines = std::io::stdin().lock().lines();
    for round in 0..ROUNDS {
        let tmp = dir.join(format!("tmp-{}-{round}", std::process::id()));
        std::fs::write(&tmp, format!("commit {round}")).unwrap();
        println!("@ready");
        lines.next().unwrap().unwrap();
        let outcome = publish(&tmp, &dir.join(format!("{round}.json")), "race.link", None).unwrap();
        println!("@{}", if outcome == Published::Published { "published" } else { "identical" });
    }
}

#[test]
fn exactly_one_publisher_wins_each_round() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("race-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut inputs = Vec::new();
    let mut children: Vec<_> = (0..PROCS)
        .map(|_| {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["race_child", "--exact", "--nocapture", "--test-threads=1"])
                .env(ENV, &dir)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let out = BufReader::new(child.stdout.take().unwrap()).lines();
            inputs.push(child.stdin.take().unwrap());
            (child, out)
        })
        .collect();
    let mut next = |i: usize| loop {
        let (_, out) = &mut children[i];
        let line = out.next().expect("child ended early").unwrap();
        // libtest prints its own text, sometimes on the same line.
        if let Some((_, word)) = line.split_once('@') {
            return word.to_owned();
        }
    };
    let mut wins = [0usize; PROCS];
    let mut identical = 0;
    for _ in 0..ROUNDS {
        (0..PROCS).for_each(|i| assert_eq!(next(i), "ready"));
        inputs.iter_mut().for_each(|w| w.write_all(b"go\n").unwrap());
        let mut published = 0;
        for (i, won) in wins.iter_mut().enumerate() {
            match next(i).as_str() {
                "published" => (published, *won) = (published + 1, *won + 1),
                "identical" => identical += 1,
                other => panic!("{other}"),
            }
        }
        assert_eq!(published, 1);
    }
    println!("race: {ROUNDS} rounds, 1 Published each, {identical} Identical, wins per process {wins:?}");
    for (mut child, _) in children {
        assert!(child.wait().unwrap().success());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
