//! Failpoints (FAILURE_MODEL section 2), compiled into every build.
//!
//! `THESEUS_FP=<role>:<n>` SIGKILLs the process at its n-th failpoint hit.
//! `THESEUS_FP=<role>:<n>,<m>:stop` SIGSTOPs it there instead (harness scenarios).
//! `THESEUS_FP_COUNT=1` appends `index name t pid` to `THESEUS_FP_LOG` per hit.

use std::io::Write;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::OnceLock;

static HITS: AtomicU64 = AtomicU64::new(0);
static STEP: AtomicI64 = AtomicI64::new(-1);
static CONFIG: OnceLock<Config> = OnceLock::new();

struct Config {
    at: Vec<u64>,
    signal: i32,
    log: Option<std::fs::File>,
}

/// Call once, with the role of this process (`init`, `coordinator` or `worker`).
pub fn set_role(role: &str) {
    let spec = std::env::var("THESEUS_FP").unwrap_or_default();
    let spec = spec.split_once(':').filter(|(r, _)| *r == role).map_or("", |(_, n)| n);
    let (hits, signal) = spec.strip_suffix(":stop").map_or((spec, libc::SIGKILL), |h| (h, libc::SIGSTOP));
    let at = hits.split(',').filter_map(|n| n.parse().ok()).collect();
    let count = std::env::var("THESEUS_FP_COUNT").is_ok_and(|v| v == "1");
    let log = std::env::var_os("THESEUS_FP_LOG")
        .filter(|_| count)
        .and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
    let _ = CONFIG.set(Config { at, signal, log });
}

/// The step being computed, for the count log.
pub fn set_step(t: u64) {
    STEP.store(t as i64, Ordering::Relaxed);
}

pub fn step() -> i64 {
    STEP.load(Ordering::Relaxed)
}

pub fn hit(name: &str) {
    let Some(config) = CONFIG.get() else { return };
    let n = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(mut log) = config.log.as_ref() {
        let t = STEP.load(Ordering::Relaxed);
        let _ = log.write_all(format!("{n} {name} {t} {}\n", std::process::id()).as_bytes());
    }
    if config.at.contains(&n) {
        // SAFETY: raise has no memory effects; it ends or stops the process here.
        unsafe { libc::raise(config.signal) };
    }
}

#[macro_export]
macro_rules! fp {
    ($name:expr) => {
        $crate::fp::hit($name)
    };
}
