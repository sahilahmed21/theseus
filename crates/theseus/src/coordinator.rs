//! `init`, recovery R0-R8 (ARCHITECTURE 3.5), the step loop, `status`, `trace`.

use std::collections::BTreeSet;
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
use crate::store::{open_log, retained, write_output, Published, RunLock, ScratchStore, Store};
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
    /// Persist the state object for every k-th step and the last (physical).
    pub snapshot_every: u64,
    /// Compute every shard with both kernels and the update twice.
    pub dual_exec: bool,
}

/// Whether the state of commit `t` is persisted at cadence `k`.
fn is_snapshot(t: u64, k: u64, steps: u64) -> bool {
    t.is_multiple_of(k) || t == steps
}

/// The bytes of a state object.
fn object_bytes(state: &State) -> Vec<u8> {
    f32_bytes(state.theta.iter().chain(&state.m).chain(&state.v))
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
    decode_state(arch, c, &store.read_object(&object_hash(c))?)
}

/// A worker's load: the snapshot, or the scratch copy of a step without one.
pub(crate) fn load_dispatched(store: &ScratchStore, arch: Arch, commit: &Hash, c: &Commit) -> Result<State> {
    match load_state(store, arch, c) {
        Err(Error::Missing(_)) => decode_state(arch, c, &store.read_scratch_state(commit, &object_hash(c))?),
        other => other,
    }
}

fn decode_state(arch: Arch, c: &Commit, object: &[u8]) -> Result<State> {
    if object.len() != c.state.bytes || state_ref(arch, object).is_none_or(|r| r.tensors != c.state.tensors) {
        return Err(Error::Corrupt(format!("state of commit {} does not match its tensor hashes", c.t)));
    }
    Ok(state_from(object, c.opt.p1.0, c.opt.p2.0))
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

pub(crate) fn kernel_of(name: &str) -> Option<Kernel> {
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
        dual: bool,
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
        let grads: Vec<Vec<f32>> = grads.into_iter().map(|g| g.g).chain(extra).collect();
        let halt = |what: &str| Error::NonFinite(format!("{what} at step {t}"));
        let lr = lr_at(genesis.opt.lr.0, t as u32, genesis.opt.warmup, genesis.steps);
        // Reduce, clip and AdamW from S_t. Only `clip` has two kernels: for the
        // rest the second execution catches transient faults, not code faults.
        let update = |grads: Vec<Vec<f32>>, kernel: Kernel, _first: bool| -> Result<(State, f32, f32)> {
            let mut g = combine(grads, tokens, workers);
            if !(all_finite(&g) && all_finite(&losses) && loss_sum.is_finite()) {
                return Err(halt("loss or gradient"));
            }
            let (gnorm, kappa) = clip(&mut g, &self.data.arch().lens(), genesis.opt.clip.0, kernel);
            let mut state = state.clone();
            adamw_step(&mut state, &g, lr, &genesis.adamw());
            #[cfg(feature = "inject-flip-update")] // a value fault in the coordinator
            if _first && t == 3 {
                state.theta[0] = f32::from_bits(state.theta[0].to_bits() ^ (1 << 22));
            }
            if !(all_finite(&state.theta) && all_finite(&state.m) && all_finite(&state.v)) {
                return Err(halt("updated state"));
            }
            Ok((state, gnorm, kappa))
        };
        let (state, gnorm, kappa) = if dual {
            let one = update(grads.clone(), Kernel::Scalar, true)?;
            let two = update(grads, Kernel::Avx2, false)?;
            let bits = |u: &(State, f32, f32)| (object_bytes(&u.0), u.1.to_bits(), u.2.to_bits());
            if bits(&one) != bits(&two) {
                return Err(Error::Alarm(format!("two executions of the update of step {t} differ")));
            }
            one
        } else {
            update(grads, kernel, true)?
        };
        let step = Step { lr: Bits(lr), tokens, loss_sum: Bits(loss_sum), gnorm: Bits(gnorm), kappa: Bits(kappa), shards: shard_refs };
        let (commit, object) = Commit::new(self.data.arch(), &self.run_id, t + 1, Some(parent), &state, Some(step));
        Ok(Next { state, manifest: commit.to_bytes(), object })
    }

    /// Re-executes steps `from..to` from S_from, comparing every commit record
    /// with the stored one. Writes nothing.
    fn replay(&self, chain: &Chain, mut state: State, from: u64, to: u64, opt: Options) -> Result<State> {
        for t in from..to {
            fp::set_step(t);
            let shards = plan(self.spec, t);
            let grads = shards
                .iter()
                .map(|ids| {
                    let (g, loss_sum, _) = self.data.shard_grad(&state.theta, ids, opt.kernel, opt.threads, &mut |_, _| {});
                    let hash = sha256(&f32_bytes(&g));
                    Grad { g, loss_sum, hash }
                })
                .collect();
            let prev = &chain.commits[t as usize].1;
            let differs = || Error::Corrupt(format!("commit {} does not equal the re-execution of its step", t + 1));
            let again = self.next(t, prev, &state, &shards, grads, Vec::new(), opt.kernel, 1, false).map_err(|_| differs())?;
            if sha256(&again.manifest) != chain.commits[t as usize + 1].1 && !cfg!(feature = "inject-no-replay-check") {
                return Err(differs());
            }
            state = again.state;
            fp!("rec.replayed");
        }
        Ok(state)
    }

    /// S_t: its snapshot, or the replay from the newest snapshot below it.
    fn state_at(&self, store: &Store, chain: &Chain, t: u64, opt: Options) -> Result<State> {
        let c = &chain.commits[t as usize].0;
        if store.has_object(&object_hash(c)) {
            return load_state(store, self.data.arch(), c);
        }
        let base = chain.commits[..t as usize].iter().rev().find(|(c, _)| store.has_object(&object_hash(c)));
        let (base, _) = base.ok_or_else(|| Error::Missing(format!("no snapshot at or below commit {t}")))?;
        self.replay(chain, load_state(store, self.data.arch(), base)?, base.t, t, opt)
    }

    /// R5: the head record has no child binding it, so re-execute up to it from
    /// the newest snapshot below it and compare bytes. A head snapshot that is
    /// there must also verify.
    fn recover_state(&self, store: &Store, chain: &Chain, opt: Options) -> Result<State> {
        let n = chain.commits.len() - 1;
        let head = &chain.commits[n].0;
        let has = |c: &Commit| store.has_object(&object_hash(c));
        let own = if has(head) { Some(load_state(store, self.data.arch(), head)?) } else { None };
        let base = chain.commits[..n].iter().rev().find(|(c, _)| has(c));
        match (own, base) {
            (Some(state), None) => Ok(state),
            (Some(state), Some(_)) if cfg!(feature = "inject-no-g9") => Ok(state),
            (_, Some((base, _))) => self.replay(chain, load_state(store, self.data.arch(), base)?, base.t, head.t, opt),
            (None, None) => Err(Error::Missing(format!("no snapshot at or below the head t={n}"))),
        }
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
                // One file is one execution: the new ones are compared with it.
                Ok(_) if opt.dual_exec => None,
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
            let run = |kernel| shard::compute_and_publish(store, parent, s, ids, &state.theta, &self.data, kernel, opt.threads);
            let outcome = if opt.dual_exec {
                run(Kernel::Scalar)?;
                run(Kernel::Avx2)?; // the publish byte compare is the check
                Published::Published
            } else {
                run(kernel)?.0
            };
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

/// R0-R4: the lock, the G9 comparison and a protocol read of the chain.
fn open_run(store: &Store, config: &Path, data_path: &Path, unsafe_lock: bool) -> Result<(RunLock, Chain, Run)> {
    #[cfg(feature = "inject-lock")]
    let lock = if unsafe_lock { store.lock_unsafe()? } else { store.lock()? };
    #[cfg(not(feature = "inject-lock"))]
    let lock = {
        let _ = unsafe_lock;
        store.lock()? // R0
    };
    fp!("rec.locked");
    let (_, stored) = read_genesis(store)?; // R1
    let (configured, _, data) = build_genesis(config, data_path)?; // R2 (G9)
    if configured.to_bytes() != stored && !cfg!(feature = "inject-no-g9") {
        return Err(Error::Refused(
            "configured R differs from genesis.json; changing B, L, lr, T, seed or data is a fork into a new run directory".into(),
        ));
    }
    let chain = read_chain(store)?; // R3, R4
    let genesis = configured; // equal to the stored one, except under NC-11
    let run_id = sha256(&genesis.to_bytes());
    let spec = genesis.data_spec()?;
    Ok((lock, chain, Run { genesis, run_id, data, spec }))
}

fn drive(run_dir: &Path, config: &Path, data_path: &Path, opt: Options) -> Result<Hash> {
    let started = Instant::now();
    let store = Store::new(run_dir);
    let (lock, chain, run) = open_run(&store, config, data_path, opt.unsafe_lock)?;
    let (head, head_hash) = chain.commits.last().expect("read_chain rejects an empty chain");
    let (mut t, mut parent) = (head.t, *head_hash);
    let steps = u64::from(run.genesis.steps);
    let mut state = run.recover_state(&store, &chain, opt)?; // R5
    if cfg!(feature = "inject-beta-reset") {
        (state.p1, state.p2) = (1.0, 1.0); // NC-9
    }
    // A snapshot the cadence asks for and the store does not have (e.g. a new k).
    if is_snapshot(t, opt.snapshot_every, steps) && !store.has_object(&object_hash(head)) {
        store.put_object(&lock, &object_bytes(&state))?;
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
    let mut pool = opt.workers.map(|_| Pool::new(run_dir.to_owned(), data_path.to_owned(), opt.dual_exec)); // R8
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
            // Workers load S_t from the store: hand them the one without a snapshot.
            if pool.is_some() && !store.has_object(objects.last().expect("non-empty")) {
                store.publish_scratch_state(&parent, &object_bytes(&state))?;
            }
            let got = run.gather(&store, &mut log, pool.as_mut(), t, &parent, &state, &shards, opt, physical.kernel)?;
            fp!("step.grads_read");
            let grads = got.grads.into_iter().map(|g| g.expect("every shard was gathered")).collect();
            let next = run.next(t, &parent, &state, &shards, grads, got.extra, physical.kernel, physical.workers.len(), opt.dual_exec)?;
            fp!("step.reduced");
            let committing = Instant::now();
            let snapshot = is_snapshot(t + 1, opt.snapshot_every, steps).then_some(next.object.as_slice());
            let published = store.commit(&lock, t + 1, &next.manifest, snapshot)?; // returns once durable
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
            Err(e) => {
                if opt.dual_exec && matches!(e, Error::Alarm(_)) {
                    store.quarantine_scratch(&parent);
                }
                return Err(e);
            }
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

/// Recomputes missing or corrupt snapshots by replay (FAILURE_MODEL row 13).
/// Every one is computed and verified before the first is published, so a
/// failure changes nothing. Returns the repaired t.
pub fn repair(run_dir: &Path, config: &Path, data: &Path, opt: Options) -> Result<Vec<u64>> {
    let store = Store::new(run_dir);
    let (lock, chain, run) = open_run(&store, config, data, false)?;
    let head = chain.commits.len() as u64 - 1;
    let (k, steps) = (opt.snapshot_every, u64::from(run.genesis.steps));
    // The snapshots retention keeps at this cadence.
    let needed: BTreeSet<u64> = (0..=head)
        .filter(|t| retained(*t, head))
        .map(|t| if is_snapshot(t, k, steps) { t } else { t - t % k })
        .collect();
    let load = |t: u64| load_state(&store, run.data.arch(), &chain.commits[t as usize].0);
    let mut planned = Vec::new();
    for t in 0..=head {
        match load(t) {
            Ok(_) => continue,
            Err(Error::Missing(_)) if !needed.contains(&t) => continue,
            Err(Error::Missing(_) | Error::Corrupt(_)) => {}
            Err(e) => return Err(e),
        }
        let (base, state) = (0..t)
            .rev()
            .find_map(|j| load(j).ok().map(|s| (j, s)))
            .ok_or_else(|| Error::Missing(format!("no intact snapshot below commit {t}: nothing changed")))?;
        let bytes = object_bytes(&run.replay(&chain, state, base, t, opt)?);
        let want = object_hash(&chain.commits[t as usize].0);
        if sha256(&bytes) != want && !cfg!(feature = "inject-no-replay-check") {
            return Err(Error::Corrupt(format!("the replay of commit {t} does not match its state hash: nothing changed")));
        }
        planned.push((t, want, bytes));
    }
    fp!("repair.planned");
    for (_, want, bytes) in &planned {
        store.restore_object(&lock, want, bytes)?;
    }
    Ok(planned.into_iter().map(|p| p.0).collect())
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
    (t, s): (u64, u64),
    opt: Options,
    dump: Option<&Path>,
    dump_state: Option<&Path>,
) -> Result<()> {
    let store = Store::new(run_dir);
    let chain = read_chain(&store)?;
    let data = Dataset::load(data, chain.genesis.model.arch()?)?;
    if data.sha256 != chain.genesis.data.sha256 {
        return Err(Error::Refused("dataset does not match genesis.json".into()));
    }
    if chain.commits.get(t as usize).is_none() {
        return Err(Error::Missing(format!("commit {t}")));
    }
    let spec = chain.genesis.data_spec()?;
    let (genesis, _) = read_genesis(&store)?;
    let run = Run { genesis, run_id: chain.run_id, data, spec };
    let state = run.state_at(&store, &chain, t, opt)?;
    if let Some(file) = dump_state {
        write_output(file, &object_bytes(&state))?;
    }
    let shards = plan(run.spec, t);
    let ids = shards.get(s as usize).ok_or_else(|| Error::Other(format!("no shard {s}")))?;
    let (grad, ..) = run.data.shard_grad(&state.theta, ids, opt.kernel, opt.threads, &mut |name, out| {
        println!("{name} {}", hex(&sha256(&f32_bytes(out))));
    });
    println!("grad {}", hex(&sha256(&f32_bytes(&grad))));
    if let Some(file) = dump {
        write_output(file, &f32_bytes(&grad))?;
    }
    Ok(())
}
