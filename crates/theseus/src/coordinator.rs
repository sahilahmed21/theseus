//! `init`, recovery R0-R8 (ARCHITECTURE 3.5), the step loop, `status`, `trace`.

use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use theseus_bits::data::{plan, DataSpec};
use theseus_bits::kernels::pair;
use theseus_bits::model::Arch;
use theseus_bits::optim::{adamw_step, all_finite, clip, lr_at, reduce, State};
use theseus_bits::{assert_mxcsr, Kernel};

use crate::error::{Error, Result};
use crate::format::{build_genesis, state_ref, Bits, Commit, Dataset, Genesis, ShardRef, Step, COMMIT_FORMAT};
use crate::pool::{Collected, Pool, Spec};
use crate::shard::Grad;
use crate::store::{open_log, write_output, Published, RunLock, ScratchStore, Store};
use crate::worker::kernel_name;
use crate::{f32_bytes, f32_from_bytes, fp, hex, is_hash, sample_hash, sha256, shard, Hash};

#[derive(Clone, Copy)]
pub struct Options {
    pub kernel: Kernel,
    pub threads: usize,
    /// Skip retention GC (the math oracle reads old states). Physical.
    pub keep_all_objects: bool,
    /// Worker processes to start with; `None` computes the shards in-process.
    pub workers: Option<usize>,
    /// Test only (inject-lock): no flock and, because of that, no GC.
    pub unsafe_lock: bool,
}

/// Publishes S0, genesis and C0. Idempotent; a different config is refused.
pub fn init(run: &Path, config: &Path, data: &Path) -> Result<Hash> {
    let (genesis, state0, data) = build_genesis(config, data)?;
    let bytes = genesis.to_bytes();
    let store = Store::new(run);
    // Checked before anything is written, so a refused init changes nothing.
    match crate::store::read(&store.genesis_path()) {
        Ok(old) if old != bytes => return Err(Error::Refused("genesis exists and differs (fork into a new run directory)".into())),
        Ok(_) | Err(Error::Missing(_)) => {}
        Err(e) => return Err(e),
    }
    store.create_dirs()?;
    let run_id = sha256(&bytes);
    let s0 = state_from(&state0, 1.0, 1.0);
    let (c0, object) = Commit::new(data.arch(), &run_id, 0, None, &s0, None);
    assert_eq!(object, state0);
    store.publish_init(&state0, &bytes, &c0.to_bytes())?;
    Ok(run_id)
}

fn state_from(object: &[u8], p1: f32, p2: f32) -> State {
    let mut theta = f32_from_bytes(object);
    let n = theta.len() / 3;
    let v = theta.split_off(2 * n);
    let m = theta.split_off(n);
    State { theta, m, v, p1, p2 }
}

pub struct Chain {
    pub genesis: Genesis,
    pub run_id: Hash,
    /// `commits[t]` and the hash of its bytes.
    pub commits: Vec<(Commit, Hash)>,
}

fn read_genesis(store: &Store) -> Result<(Genesis, Vec<u8>)> {
    let bytes = crate::store::read(&store.genesis_path()).map_err(|e| Error::Refused(format!("not a run: {e}")))?;
    Ok((Genesis::parse(&bytes)?, bytes))
}

/// R3-R4: a protocol read of the whole chain. Fails closed; never truncates.
pub fn read_chain(store: &Store) -> Result<Chain> {
    let (genesis, bytes) = read_genesis(store)?;
    let run_id = sha256(&bytes);
    let n_params = genesis.model.arch()?.n_params();
    let mut commits: Vec<(Commit, Hash)> = Vec::new();
    for (i, (t, bytes)) in store.scan()?.into_iter().enumerate() {
        let bad = |why: &str| Error::Corrupt(format!("commit {i} invalid: {why}"));
        if t != i as u64 {
            return Err(bad("gap in t"));
        }
        let c: Commit = serde_json::from_slice(&bytes).map_err(|e| bad(&e.to_string()))?;
        if c.format != COMMIT_FORMAT || c.to_bytes() != bytes {
            return Err(bad("unknown format or non-canonical bytes"));
        }
        if c.t != t || c.run != hex(&run_id) {
            return Err(bad("t or run id"));
        }
        if c.parent != commits.last().map(|(_, h)| hex(h)) {
            return Err(bad("parent hash"));
        }
        if !is_hash(&c.state.object) || c.state.bytes != 12 * n_params || c.step.is_some() != (t > 0) {
            return Err(bad("state reference or step record"));
        }
        if c.step.as_ref().is_some_and(|s| s.shards.len() as u64 != genesis.shards || s.shards.iter().zip(0..).any(|(h, s)| h.s != s)) {
            return Err(bad("shard list"));
        }
        commits.push((c, sha256(&bytes)));
    }
    if commits.is_empty() {
        return Err(Error::Missing("no commits (re-run `init`)".into()));
    }
    if commits.len() as u64 > u64::from(genesis.steps) + 1 {
        return Err(Error::Corrupt("more commits than steps".into()));
    }
    Ok(Chain { genesis, run_id, commits })
}

fn object_hash(c: &Commit) -> Hash {
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&c.state.object[2 * i..2 * i + 2], 16).expect("validated hex");
    }
    out
}

/// R5: the state named by a commit, verified object and segment hashes.
pub(crate) fn load_state(store: &ScratchStore, arch: Arch, c: &Commit) -> Result<State> {
    let object = store.read_object(&object_hash(c))?;
    if object.len() != c.state.bytes || state_ref(arch, &object).is_none_or(|r| r.tensors != c.state.tensors) {
        return Err(Error::Corrupt(format!("state of commit {} does not match its tensor hashes", c.t)));
    }
    Ok(state_from(&object, c.opt.p1.0, c.opt.p2.0))
}

/// `log/events.jsonl`: physical, untrusted, single writer.
pub struct Log(std::fs::File);

impl Log {
    fn open(store: &Store) -> Result<Log> {
        Ok(Log(open_log(store.root(), "events.jsonl")?))
    }

    /// Diagnostics are best effort: on a full disk a failed log write must not
    /// pre-empt the retry (FAILURE_MODEL rows 10-11).
    pub(crate) fn event(&mut self, body: String) {
        let _ = self.write(&body);
    }

    fn write(&mut self, body: &str) -> Result<()> {
        self.0.write_all(format!("{{{body}}}\n").as_bytes())?;
        Ok(())
    }

    /// The only side-effect sink (I7): call it for durable commits only.
    fn on_durable(&mut self, t: u64, commit: &Hash) -> Result<()> {
        self.write(&format!("\"event\":\"committed\",\"t\":{t},\"commit\":\"{}\"", hex(commit)))
    }
}

/// `control.json`: the physical settings, read at every step boundary.
#[derive(serde::Deserialize)]
struct Control {
    workers: Option<Vec<ControlWorker>>,
    coordinator_kernel: Option<String>,
}

#[derive(serde::Deserialize)]
struct ControlWorker {
    kernel: String,
    threads: usize,
}

fn kernel_of(name: &str) -> Option<Kernel> {
    match name {
        "scalar" => Some(Kernel::Scalar),
        "avx2" => Some(Kernel::Avx2),
        _ => None,
    }
}

/// The worker list and coordinator kernel in force. A missing file or an
/// invalid one changes nothing.
struct Physical {
    workers: Vec<Spec>,
    kernel: Kernel,
    seen: Vec<u8>,
}

impl Physical {
    fn new(opt: Options) -> Physical {
        let spec = Spec { kernel: opt.kernel, threads: opt.threads };
        Physical { workers: vec![spec; opt.workers.unwrap_or(0)], kernel: opt.kernel, seen: Vec::new() }
    }

    fn apply(&mut self, store: &Store, log: &mut Log, t: u64) {
        let Ok(bytes) = crate::store::read(&store.root().join("control.json")) else { return };
        if bytes == self.seen {
            return;
        }
        let parsed = serde_json::from_slice::<Control>(&bytes).ok().and_then(|c| {
            let kernel = c.coordinator_kernel.map_or(Some(self.kernel), |k| kernel_of(&k))?;
            let workers = match c.workers {
                None => self.workers.clone(),
                Some(list) if (1..=64).contains(&list.len()) => list
                    .iter()
                    .map(|w| Some(Spec { kernel: kernel_of(&w.kernel)?, threads: w.threads.clamp(1, 64) }))
                    .collect::<Option<Vec<_>>>()?,
                Some(_) => return None,
            };
            Some((workers, kernel))
        });
        self.seen = bytes;
        let Some((workers, kernel)) = parsed else {
            log.event(format!("\"event\":\"control_invalid\",\"t\":{t}"));
            return;
        };
        (self.workers, self.kernel) = (workers, kernel);
        let kernels: Vec<&str> = self.workers.iter().map(|w| kernel_name(w.kernel)).collect();
        log.event(format!(
            "\"event\":\"control\",\"t\":{t},\"workers\":{},\"kernels\":\"{}\",\"coordinator\":\"{}\"",
            self.workers.len(),
            kernels.join(","),
            kernel_name(self.kernel)
        ));
    }
}

/// G = PAIR(g_0..g_7) / N.
#[cfg(not(any(feature = "inject-worker-mean", feature = "inject-worker-order")))]
fn combine(grads: Vec<Vec<f32>>, tokens: u64, _workers: usize) -> Vec<f32> {
    reduce(grads, tokens)
}

/// NC-4: each worker takes the mean over its own shards; the means are averaged.
#[cfg(feature = "inject-worker-mean")]
fn combine(grads: Vec<Vec<f32>>, tokens: u64, workers: usize) -> Vec<f32> {
    let w = workers.clamp(1, grads.len());
    let per_shard = tokens / grads.len() as u64;
    let means = (0..w).map(|i| {
        let own: Vec<Vec<f32>> = grads.iter().skip(i).step_by(w).cloned().collect();
        let n = per_shard * own.len() as u64;
        reduce(own, n)
    });
    reduce(means.collect(), w as u64)
}

/// NC-5: each worker pre-sums its shards; the sums are added in worker order.
#[cfg(all(feature = "inject-worker-order", not(feature = "inject-worker-mean")))]
fn combine(grads: Vec<Vec<f32>>, tokens: u64, workers: usize) -> Vec<f32> {
    let w = workers.clamp(1, grads.len());
    let mut total = vec![0.0f32; grads[0].len()];
    for i in 0..w {
        let mut own = vec![0.0f32; grads[0].len()];
        for g in grads.iter().skip(i).step_by(w) {
            own.iter_mut().zip(g).for_each(|(a, b)| *a += b);
        }
        total.iter_mut().zip(own).for_each(|(a, b)| *a += b);
    }
    total.iter_mut().for_each(|g| *g /= tokens as f32);
    total
}

/// Everything that is fixed for the run.
struct Run {
    genesis: Genesis,
    run_id: Hash,
    data: Dataset,
    spec: DataSpec,
}

struct Next {
    state: State,
    manifest: Vec<u8>,
    object: Vec<u8>,
}

impl Run {
    /// Step t, from S_t and one gradient per shard to C_{t+1}: reduce, clip,
    /// AdamW, everything that decides bits, in SPEC order.
    #[allow(clippy::too_many_arguments)]
    fn next(
        &self,
        t: u64,
        parent: &Hash,
        state: &State,
        shards: &[Vec<u64>],
        grads: Vec<Grad>,
        extra: Vec<Vec<f32>>,
        kernel: Kernel,
        workers: usize,
    ) -> Result<Next> {
        let genesis = &self.genesis;
        let tokens = genesis.batch * genesis.data.tokens_per_sample;
        let shard_refs: Vec<ShardRef> = (0u64..)
            .zip(shards)
            .zip(&grads)
            .map(|((s, ids), g)| ShardRef { s, samples: hex(&sample_hash(ids)), grad: hex(&g.hash), loss_sum: Bits(g.loss_sum) })
            .collect();
        let losses: Vec<f32> = grads.iter().map(|g| g.loss_sum).collect();
        let loss_sum = pair(losses.clone(), |a, b| a + b).expect("L >= 1");
        let mut g = combine(grads.into_iter().map(|g| g.g).chain(extra).collect(), tokens, workers);
        let halt = |what: &str| Error::NonFinite(format!("{what} at step {t}"));
        if !(all_finite(&g) && all_finite(&losses) && loss_sum.is_finite()) {
            return Err(halt("loss or gradient"));
        }
        let (gnorm, kappa) = clip(&mut g, &self.data.arch().lens(), genesis.opt.clip.0, kernel);
        let lr = lr_at(genesis.opt.lr.0, t as u32, genesis.opt.warmup, genesis.steps);
        let mut state = state.clone();
        adamw_step(&mut state, &g, lr, &genesis.adamw());
        if !(all_finite(&state.theta) && all_finite(&state.m) && all_finite(&state.v)) {
            return Err(halt("updated state"));
        }
        let step = Step { lr: Bits(lr), tokens, loss_sum: Bits(loss_sum), gnorm: Bits(gnorm), kappa: Bits(kappa), shards: shard_refs };
        let (commit, object) = Commit::new(self.data.arch(), &self.run_id, t + 1, Some(parent), &state, Some(step));
        Ok(Next { state, manifest: commit.to_bytes(), object })
    }

    /// R5: the head record has no child binding it, so re-execute its step from
    /// the retained parent state and compare bytes.
    fn check_head(&self, store: &Store, chain: &Chain, opt: Options) -> Result<()> {
        let [.., (prev, prev_hash), (head, head_hash)] = chain.commits.as_slice() else { return Ok(()) };
        let state = match load_state(store, self.data.arch(), prev) {
            Ok(state) => state,
            Err(Error::Missing(_)) => return Ok(()),
            Err(e) => return Err(e),
        };
        let shards = plan(self.spec, prev.t);
        let grads = shards
            .iter()
            .map(|ids| {
                let (g, loss_sum, _) = self.data.shard_grad(&state.theta, ids, opt.kernel, opt.threads, &mut |_, _| {});
                let hash = sha256(&f32_bytes(&g));
                Grad { g, loss_sum, hash }
            })
            .collect();
        let again = self.next(prev.t, prev_hash, &state, &shards, grads, Vec::new(), opt.kernel, 1);
        if !again.is_ok_and(|n| sha256(&n.manifest) == *head_hash) {
            return Err(Error::Corrupt(format!("commit {} does not equal the re-execution of its step", head.t)));
        }
        Ok(())
    }

    /// One gradient per logical shard, from the address (parent, s) (I5):
    /// reused from scratch where valid, otherwise computed.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &self,
        store: &Store,
        log: &mut Log,
        pool: Option<&mut Pool>,
        t: u64,
        parent: &Hash,
        state: &State,
        shards: &[Vec<u64>],
        opt: Options,
        kernel: Kernel,
    ) -> Result<Collected> {
        let mut got = Collected { grads: Vec::with_capacity(shards.len()), extra: Vec::new() };
        for (s, ids) in (0u64..).zip(shards) {
            got.grads.push(match shard::read_grad(store, self.data.arch(), parent, s, ids) {
                Ok(grad) => {
                    log.event(format!("\"event\":\"grad_reused\",\"t\":{t},\"s\":{s}"));
                    Some(grad)
                }
                Err(e @ (Error::Missing(_) | Error::Corrupt(_))) => {
                    if matches!(e, Error::Corrupt(_)) {
                        log.event(format!("\"event\":\"grad_rejected\",\"t\":{t},\"s\":{s}"));
                        store.remove_grad(parent, s)?;
                    }
                    None
                }
                Err(e) => return Err(e),
            });
        }
        // NC-8 shifts the data plan in the coordinator only, so it computes the
        // shards itself; a worker would derive the correct samples from t.
        if let Some(pool) = pool.filter(|_| !cfg!(feature = "inject-physical-cursor")) {
            pool.collect(store, log, self.data.arch(), parent, t, shards, &mut got)?;
            return Ok(got);
        }
        for (s, ids) in (0u64..).zip(shards) {
            if got.grads[s as usize].is_some() {
                continue;
            }
            #[cfg(feature = "inject-ftz")]
            if t == 3 {
                theseus_bits::set_ftz(); // NC-14
            }
            let (outcome, _) =
                shard::compute_and_publish(store, parent, s, ids, &state.theta, &self.data, kernel, opt.threads)?;
            if outcome == Published::Identical {
                log.event(format!("\"event\":\"publish_identical\",\"t\":{t},\"s\":{s}"));
            }
            got.grads[s as usize] = Some(shard::read_grad(store, self.data.arch(), parent, s, ids)?);
        }
        Ok(got)
    }
}

/// Physical cleanup after a durable commit (and after a failed step).
fn gc(store: &Store, lock: &RunLock, head: &Hash, objects: &[Hash], opt: Options) -> Result<()> {
    if opt.unsafe_lock {
        return Ok(()); // GC is the one operation that needs the lock (AR-3)
    }
    store.gc_scratch(lock, head, None)?;
    fp!("step.scratch_gc");
    if !opt.keep_all_objects {
        store.gc_objects(lock, objects, None)?;
    }
    Ok(())
}

/// Recovers the run, then trains to T. Returns the head hash.
pub fn run(run_dir: &Path, config: &Path, data: &Path, opt: Options) -> Result<Hash> {
    let result = drive(run_dir, config, data, opt);
    if let Err(e) = &result {
        if matches!(e.code(), 4 | 5) {
            // Best effort: the exit code is the signal, the log is for people.
            if let Ok(mut log) = Log::open(&Store::new(run_dir)) {
                let why = e.to_string().replace(['"', '\\', '\n'], " ");
                log.event(format!("\"event\":\"alarm\",\"code\":{},\"error\":\"{why}\"", e.code()));
            }
        }
    }
    result
}

fn drive(run_dir: &Path, config: &Path, data_path: &Path, opt: Options) -> Result<Hash> {
    let started = Instant::now();
    let store = Store::new(run_dir);
    #[cfg(feature = "inject-lock")]
    let lock = if opt.unsafe_lock { store.lock_unsafe()? } else { store.lock()? };
    #[cfg(not(feature = "inject-lock"))]
    let lock = store.lock()?; // R0
    fp!("rec.locked");
    let (_, stored) = read_genesis(&store)?; // R1
    let (configured, _, data) = build_genesis(config, data_path)?; // R2 (G9)
    if configured.to_bytes() != stored && !cfg!(feature = "inject-no-g9") {
        return Err(Error::Refused(
            "configured R differs from genesis.json; changing B, L, lr, T, seed or data is a fork into a new run directory".into(),
        ));
    }
    let chain = read_chain(&store)?; // R3, R4
    let genesis = configured; // equal to the stored one, except under NC-11
    let run_id = sha256(&genesis.to_bytes());
    let spec = genesis.data_spec()?;
    let run = Run { genesis, run_id, data, spec };
    let (head, head_hash) = chain.commits.last().expect("read_chain rejects an empty chain");
    let (mut t, mut parent) = (head.t, *head_hash);
    let mut state = load_state(&store, run.data.arch(), head)?; // R5
    if !cfg!(feature = "inject-no-g9") {
        run.check_head(&store, &chain, opt)?;
    }
    if cfg!(feature = "inject-beta-reset") {
        (state.p1, state.p2) = (1.0, 1.0); // NC-9
    }
    let mut objects: Vec<Hash> = chain.commits.iter().map(|(c, _)| object_hash(c)).collect();
    fp!("rec.validated");
    if !opt.unsafe_lock {
        store.clean_tmp(&lock)?; // R6
        fp!("rec.tmp_cleaned");
        store.gc_scratch(&lock, &parent, Some("rec.scratch_gc"))?;
        if !opt.keep_all_objects {
            store.gc_objects(&lock, &objects, Some("rec.objects_gc"))?;
        }
    }
    let mut log = Log::open(&store)?;
    log.event(format!(
        "\"event\":\"recovered\",\"head\":{t},\"kernel\":\"{}\",\"threads\":{},\"pid\":{},\"recovery_ms\":{:.3}",
        kernel_name(opt.kernel),
        opt.threads,
        std::process::id(),
        started.elapsed().as_secs_f64() * 1e3
    ));
    log.on_durable(t, &parent)?; // R7: at least once, keyed by t
    fp!("rec.side_effects");

    let mut physical = Physical::new(opt);
    #[cfg(feature = "inject-physical-cursor")]
    let workers_before = last_workers(store.root());
    physical.apply(&store, &mut log, t);
    let mut pool = opt.workers.map(|_| Pool::new(run_dir.to_owned(), data_path.to_owned())); // R8
    // NC-8: the data position is taken from what today's workers "have done".
    #[cfg(feature = "inject-physical-cursor")]
    let data_offset = workers_before.map_or(0, |was| (t * physical.workers.len() as u64 / was) as i64 - t as i64);
    #[cfg(not(feature = "inject-physical-cursor"))]
    let data_offset = 0i64;

    let mut retries = 0;
    while t < u64::from(run.genesis.steps) {
        fp::set_step(t);
        assert_mxcsr();
        let step_started = Instant::now();
        let shards = plan(run.spec, t.saturating_add_signed(data_offset));
        if let Some(pool) = &mut pool {
            pool.target.clone_from(&physical.workers);
        }
        fp!("step.dispatched");
        let attempt = (|| -> Result<(Next, Published, Duration)> {
            let got = run.gather(&store, &mut log, pool.as_mut(), t, &parent, &state, &shards, opt, physical.kernel)?;
            fp!("step.grads_read");
            let grads = got.grads.into_iter().map(|g| g.expect("every shard was gathered")).collect();
            let next = run.next(t, &parent, &state, &shards, grads, got.extra, physical.kernel, physical.workers.len())?;
            fp!("step.reduced");
            let committing = Instant::now();
            let published = store.commit(&lock, t + 1, &next.manifest, &next.object)?; // returns once durable
            Ok((next, published, committing.elapsed()))
        })();
        let (next, published, commit_time) = match attempt {
            Ok(done) => done,
            // FAILURE_MODEL rows 10-11: no commit happened; clean up and redo the step.
            Err(Error::Io(why)) if retries < 3 => {
                retries += 1;
                log.event(format!("\"event\":\"io_retry\",\"t\":{t},\"attempt\":{retries}"));
                let _ = writeln!(std::io::stderr(), "theseus: {why}; retry {retries} of 3");
                if !opt.unsafe_lock {
                    store.clean_tmp(&lock)?;
                }
                gc(&store, &lock, &parent, &objects, opt)?;
                std::thread::sleep(Duration::from_millis(50 << retries));
                continue;
            }
            Err(e) => return Err(e),
        };
        retries = 0;
        t += 1;
        parent = sha256(&next.manifest);
        objects.push(sha256(&next.object));
        state = next.state;
        if published == Published::Identical {
            log.event(format!("\"event\":\"publish_identical\",\"t\":{t},\"commit\":true,\"pid\":{}", std::process::id()));
        }

        log.on_durable(t, &parent)?;
        fp!("step.side_effects");
        gc(&store, &lock, &parent, &objects, opt)?;
        physical.apply(&store, &mut log, t);
        fp!("step.control_applied");
        log.event(format!(
            "\"event\":\"step\",\"t\":{t},\"step_ms\":{:.3},\"commit_ms\":{:.3}",
            step_started.elapsed().as_secs_f64() * 1e3,
            commit_time.as_secs_f64() * 1e3
        ));
    }
    if let Some(pool) = &mut pool {
        pool.shutdown(&mut log)?;
    }
    Ok(parent)
}

/// NC-8 only: the worker count in force before this restart.
#[cfg(feature = "inject-physical-cursor")]
fn last_workers(root: &Path) -> Option<u64> {
    let log = String::from_utf8(crate::store::read(&root.join("log/events.jsonl")).ok()?).ok()?;
    let line = log.lines().rev().find(|l| l.contains("\"event\":\"control\""))?;
    line.split("\"workers\":").nth(1)?.split(',').next()?.parse().ok()
}

/// A protocol reader's one-line summary of the head.
pub fn status(run_dir: &Path) -> Result<String> {
    let chain = read_chain(&Store::new(run_dir))?;
    let (head, hash) = chain.commits.last().expect("non-empty");
    let loss = head.step.as_ref().map_or("none".into(), |s| format!("{}", s.loss_sum.0 / s.tokens as f32));
    Ok(format!("head t={} of {} hash={}\nrun_id={}\nloss={loss}", head.t, chain.genesis.steps, hex(hash), hex(&chain.run_id)))
}

/// Re-executes shard `s` of step `t` and prints the hash of every op output.
/// `dump` receives the grad itself (little-endian f32, the bytes a commit hashes).
pub fn trace(
    run_dir: &Path,
    data: &Path,
    t: u64,
    s: u64,
    kernel: Kernel,
    threads: usize,
    dump: Option<&Path>,
) -> Result<()> {
    let store = Store::new(run_dir);
    let chain = read_chain(&store)?;
    let data = Dataset::load(data, chain.genesis.model.arch()?)?;
    if data.sha256 != chain.genesis.data.sha256 {
        return Err(Error::Refused("dataset does not match genesis.json".into()));
    }
    let (commit, _) = chain.commits.get(t as usize).ok_or_else(|| Error::Missing(format!("commit {t}")))?;
    let state = load_state(&store, data.arch(), commit)?;
    let shards = plan(chain.genesis.data_spec()?, t);
    let ids = shards.get(s as usize).ok_or_else(|| Error::Other(format!("no shard {s}")))?;
    let (grad, ..) = data.shard_grad(&state.theta, ids, kernel, threads, &mut |name, out| {
        println!("{name} {}", hex(&sha256(&f32_bytes(out))));
    });
    println!("grad {}", hex(&sha256(&f32_bytes(&grad))));
    if let Some(file) = dump {
        write_output(file, &f32_bytes(&grad))?;
    }
    Ok(())
}

