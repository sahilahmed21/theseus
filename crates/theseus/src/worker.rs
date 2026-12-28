//! `theseus worker` and the pipe protocol (ARCHITECTURE 4.2). A worker holds
//! nothing durable: it reads (C, S) from the store and publishes scratch grads.
//! Messages are hints; the coordinator believes only the store.

use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use serde::{Deserialize, Serialize};
use theseus_bits::data::plan;
use theseus_bits::optim::State;
use theseus_bits::{assert_mxcsr, Kernel};

use crate::error::{Error, Result};
use crate::format::{Commit, Dataset, Genesis};
use crate::store::{Published, ScratchStore};
use crate::{coordinator, fp, hex, shard, Hash};

pub const SPEC: &str = "theseus-spec/1";
/// Longest protocol line, newline included.
pub const MAX_LINE: usize = 4096;

/// Coordinator to worker.
#[derive(Serialize, Deserialize)]
pub struct Task {
    pub task: u64,
    pub commit: String,
    pub t: u64,
    pub shards: Vec<u64>,
    /// Overrides the worker's kernel (`--dual-exec`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub struct Hello {
    pub pid: u32,
    pub kernel: String,
    pub threads: usize,
    pub spec: String,
    pub build: String,
}

/// Worker to coordinator.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub enum Message {
    Hello { hello: Hello },
    Done {
        task: u64,
        s: u64,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        err: Option<String>,
        /// SHA-256 of the grad that was published.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        h: Option<String>,
    },
}

pub fn kernel_name(k: Kernel) -> &'static str {
    if k == Kernel::Avx2 {
        "avx2"
    } else {
        "scalar"
    }
}

/// One line of at most `MAX_LINE` bytes; `None` at EOF, on error or if too long.
pub fn read_line(from: &mut impl BufRead) -> Option<Vec<u8>> {
    let mut line = Vec::new();
    from.by_ref().take(MAX_LINE as u64).read_until(b'\n', &mut line).ok()?;
    (line.pop() == Some(b'\n')).then_some(line)
}

/// False once the coordinator is gone (EPIPE).
fn send(message: &Message) -> bool {
    let mut line = serde_json::to_vec(message).expect("a message serializes");
    line.push(b'\n');
    let mut out = std::io::stdout().lock();
    out.write_all(&line).and_then(|()| out.flush()).is_ok()
}

/// Message fuzz (TESTING 4.3): drop 20%, duplicate 20%, delay 20% by 0-2 s,
/// and 5% of the time also claim a wrong shard.
#[cfg(feature = "inject-msgfuzz")]
fn send_done(task: u64, s: u64, h: String) -> bool {
    use std::sync::atomic::AtomicU64;
    static SEED: AtomicU64 = AtomicU64::new(0);
    let mut x = SEED.load(Ordering::Relaxed);
    if x == 0 {
        x = u64::from(std::process::id()).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    }
    let mut roll = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let done = move |s| Message::Done { task, s, ok: true, err: None, h: Some(h.clone()) };
    let (fate, wrong, delay) = (roll(100), roll(100), roll(2000));
    let other = roll(16);
    SEED.store(x, Ordering::Relaxed);
    if wrong < 5 {
        send(&done(other));
    }
    match fate {
        0..20 => true,
        20..40 => send(&done(s)) && send(&done(s)),
        40..60 => {
            let late = done(s);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(delay));
                send(&late);
            });
            true
        }
        _ => send(&done(s)),
    }
}

#[cfg(not(feature = "inject-msgfuzz"))]
fn send_done(task: u64, s: u64, h: String) -> bool {
    send(&Message::Done { task, s, ok: true, err: None, h: Some(h) })
}

struct Worker {
    store: ScratchStore,
    genesis: Genesis,
    data: Dataset,
    kernel: Kernel,
    threads: usize,
    /// The one cached S_t, keyed by commit hash.
    cache: Option<(Hash, State)>,
}

impl Worker {
    /// The state of commit `t`, which must hash to `want`.
    fn state(&mut self, t: u64, want: &str) -> Result<Hash> {
        if let Some((hash, _)) = self.cache.as_ref().filter(|(h, _)| hex(h) == want) {
            return Ok(*hash);
        }
        let bytes = self.store.scan_one(t)?;
        let hash = crate::sha256(&bytes);
        let commit: Option<Commit> = serde_json::from_slice(&bytes).ok();
        match commit.filter(|c| hex(&hash) == want && c.t == t && crate::is_hash(&c.state.object)) {
            Some(c) => self.cache = Some((hash, coordinator::load_dispatched(&self.store, self.data.arch(), &hash, &c)?)),
            None => return Err(Error::Corrupt(format!("commit {t} is not {want}"))),
        }
        fp!("w.state_loaded");
        Ok(hash)
    }

    /// Computes and publishes one shard. Returns the grad's hash (if published)
    /// and a protocol error code.
    fn shard(&mut self, t: u64, commit: &str, s: u64, ids: &[u64], kernel: Kernel) -> Result<(Option<String>, Option<&'static str>)> {
        assert_mxcsr();
        let hash = match self.state(t, commit) {
            Ok(hash) => hash,
            Err(Error::Missing(_)) => return Ok((None, Some("pruned"))),
            Err(Error::Corrupt(_)) => return Ok((None, Some("integrity"))),
            Err(_) => return Ok((None, Some("io"))),
        };
        let theta = &self.cache.as_ref().expect("just loaded").1.theta;
        match shard::compute_and_publish(&self.store, &hash, s, ids, theta, &self.data, kernel, self.threads) {
            Ok((outcome, finite, grad)) => {
                let event = if outcome == Published::Identical { "publish_identical" } else { "published" };
                let _ = writeln!(
                    std::io::stderr(),
                    "{{\"event\":\"{event}\",\"t\":{t},\"s\":{s},\"pid\":{},\"path\":\"{}\"}}",
                    std::process::id(),
                    self.store.grad_path(&hash, s).display()
                );
                Ok((Some(hex(&grad)), (!finite).then_some("nonfinite")))
            }
            // Two executions of one address differ: die with exit 4.
            Err(e @ Error::Alarm(_)) => Err(e),
            Err(e) => {
                let _ = writeln!(std::io::stderr(), "theseus worker: {e}");
                Ok((None, Some("io")))
            }
        }
    }
}

/// Exits after the current shard once stdin reaches EOF or stdout breaks.
pub fn run(run_dir: &Path, data: &Path, kernel: Kernel, threads: usize) -> Result<()> {
    assert_mxcsr();
    let store = ScratchStore::new(run_dir);
    let genesis = Genesis::parse(&crate::store::read(&store.genesis_path())?)?;
    let data = Dataset::load(data, genesis.model.arch()?)?;
    if data.sha256 != genesis.data.sha256 {
        return Err(Error::Refused("dataset does not match genesis.json".into()));
    }
    let hello = Hello {
        pid: std::process::id(),
        kernel: kernel_name(kernel).into(),
        threads,
        spec: SPEC.into(),
        build: env!("THESEUS_BUILD").into(),
    };
    if !send(&Message::Hello { hello }) {
        return Ok(());
    }
    fp!("w.hello");

    let eof = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = eof.clone();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        while let Some(line) = read_line(&mut stdin) {
            if tx.send(line).is_err() {
                break;
            }
        }
        flag.store(true, Ordering::Relaxed);
    });

    let spec = genesis.data_spec()?;
    let mut worker = Worker { store, genesis, data, kernel, threads, cache: None };
    for line in rx {
        if eof.load(Ordering::Relaxed) {
            break;
        }
        let Ok(task) = serde_json::from_slice::<Task>(&line) else {
            let _ = writeln!(std::io::stderr(), "theseus worker: bad task line");
            continue;
        };
        if task.t >= u64::from(worker.genesis.steps) {
            continue;
        }
        fp::set_step(task.t);
        let shards = plan(spec, task.t);
        for s in task.shards {
            let Some(ids) = shards.get(s as usize) else { continue };
            let kernel = task.kernel.as_deref().and_then(coordinator::kernel_of).unwrap_or(worker.kernel);
            let sent = match worker.shard(task.t, &task.commit, s, ids, kernel)? {
                (Some(h), None) => send_done(task.task, s, h),
                (h, code) => send(&Message::Done { task: task.task, s, ok: false, err: code.map(Into::into), h }),
            };
            fp!("w.done_sent");
            if !sent || eof.load(Ordering::Relaxed) {
                return Ok(());
            }
        }
    }
    Ok(())
}
