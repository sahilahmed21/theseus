//! Failpoints (FAILURE_MODEL section 2), compiled into every build.
//!
//! `THESEUS_FP=<role>:<n>` SIGKILLs the process at its n-th failpoint hit.
//! `THESEUS_FP_COUNT=1` appends `index name t` to `THESEUS_FP_LOG` per hit.

use std::io::Write;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::OnceLock;

static HITS: AtomicU64 = AtomicU64::new(0);
static STEP: AtomicI64 = AtomicI64::new(-1);
static CONFIG: OnceLock<Config> = OnceLock::new();

struct Config {
    kill_at: u64,
    log: Option<std::fs::File>,
}

/// Call once, with the role of this process (`init` or `coordinator`).
pub fn set_role(role: &str) {
    let spec = std::env::var("THESEUS_FP").unwrap_or_default();
    let kill_at = spec.split_once(':').filter(|(r, _)| *r == role).and_then(|(_, n)| n.parse().ok()).unwrap_or(0);
    let count = std::env::var("THESEUS_FP_COUNT").is_ok_and(|v| v == "1");
    let log = std::env::var_os("THESEUS_FP_LOG")
        .filter(|_| count)
        .and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
    let _ = CONFIG.set(Config { kill_at, log });
}

/// The step being computed, for the count log.
pub fn set_step(t: u64) {
    STEP.store(t as i64, Ordering::Relaxed);
}

pub fn hit(name: &str) {
    let Some(config) = CONFIG.get() else { return };
    let n = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(mut log) = config.log.as_ref() {
        let t = STEP.load(Ordering::Relaxed);
        let _ = log.write_all(format!("{n} {name} {t}\n").as_bytes());
    }
    if n == config.kill_at {
        // SAFETY: raise has no memory effects; SIGKILL ends the process here.
        unsafe { libc::raise(libc::SIGKILL) };
    }
}

#[macro_export]
macro_rules! fp {
    ($name:expr) => {
        $crate::fp::hit($name)
    };
}
