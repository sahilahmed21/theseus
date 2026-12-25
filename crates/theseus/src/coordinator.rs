//! `init`, recovery R0-R8 (ARCHITECTURE 3.5), the step loop, `status`, `trace`.

use std::io::Write;
use std::path::Path;

use theseus_bits::data::plan;
use theseus_bits::kernels::pair;
use theseus_bits::model::{shard_grad_traced, N_PARAMS};
use theseus_bits::optim::{adamw_step, all_finite, clip, lr_at, reduce, State};
use theseus_bits::{assert_mxcsr, Kernel};

use crate::error::{Error, Result};
use crate::format::{build_genesis, state_ref, Bits, Commit, Dataset, Genesis, ShardRef, Step, COMMIT_FORMAT};
use crate::store::{Published, Store};
use crate::{f32_bytes, f32_from_bytes, fp, hex, is_hash, sample_hash, sha256, shard, Hash};

#[derive(Clone, Copy)]
pub struct Options {
    pub kernel: Kernel,
    pub threads: usize,
    /// Skip retention GC (the math oracle reads old states). Physical.
    pub keep_all_objects: bool,
}

/// Publishes S0, genesis and C0. Idempotent; a different config is refused.
pub fn init(run: &Path, config: &Path, data: &Path) -> Result<Hash> {
    let data = Dataset::load(data)?;
    let (genesis, state0) = build_genesis(config, &data)?;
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
    let (c0, object) = Commit::new(&run_id, 0, None, &s0, None);
    assert_eq!(object, state0);
    store.publish_init(&state0, &bytes, &c0.to_bytes())?;
    Ok(run_id)
}

fn state_from(object: &[u8], p1: f32, p2: f32) -> State {
    let mut theta = f32_from_bytes(object);
    let v = theta.split_off(2 * N_PARAMS);
    let m = theta.split_off(N_PARAMS);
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
        if !is_hash(&c.state.object) || c.state.bytes != 12 * N_PARAMS || c.step.is_some() != (t > 0) {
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
fn load_state(store: &Store, c: &Commit) -> Result<State> {
    let object = store.read_object(&object_hash(c))?;
    if object.len() != c.state.bytes || state_ref(&object).tensors != c.state.tensors {
        return Err(Error::Corrupt(format!("state of commit {} does not match its tensor hashes", c.t)));
    }
    Ok(state_from(&object, c.opt.p1.0, c.opt.p2.0))
}

/// `log/events.jsonl`: physical, untrusted, single writer.
struct Log(std::fs::File);

impl Log {
    fn open(store: &Store) -> Result<Log> {
        let path = store.root().join("log/events.jsonl");
        Ok(Log(std::fs::OpenOptions::new().create(true).append(true).open(path)?))
    }

    fn event(&mut self, body: String) -> Result<()> {
        self.0.write_all(format!("{{{body}}}\n").as_bytes())?;
        Ok(())
    }

    /// The only side-effect sink (I7): call it for durable commits only.
    fn on_durable(&mut self, t: u64, commit: &Hash) -> Result<()> {
        self.event(format!("\"event\":\"committed\",\"t\":{t},\"commit\":\"{}\"", hex(commit)))
    }
}

/// Recovers the run, then trains to T. Returns the head hash.
pub fn run(run_dir: &Path, config: &Path, data: &Path, opt: Options) -> Result<Hash> {
    let store = Store::new(run_dir);
    let lock = store.lock()?; // R0
    fp!("rec.locked");
    let (_, stored) = read_genesis(&store)?; // R1
    let data = Dataset::load(data)?;
    let (configured, _) = build_genesis(config, &data)?; // R2 (G9)
    if configured.to_bytes() != stored && !cfg!(feature = "inject-no-g9") {
        return Err(Error::Refused(
            "configured R differs from genesis.json; changing B, L, lr, T, seed or data is a fork into a new run directory".into(),
        ));
    }
    let chain = read_chain(&store)?; // R3, R4
    let genesis = configured; // equal to the stored one, except under NC-11
    let run_id = sha256(&genesis.to_bytes());
    let (head, head_hash) = chain.commits.last().expect("read_chain rejects an empty chain");
    let (mut t, mut parent) = (head.t, *head_hash);
    let mut state = load_state(&store, head)?; // R5
    if cfg!(feature = "inject-beta-reset") {
        (state.p1, state.p2) = (1.0, 1.0); // NC-9
    }
    let mut objects: Vec<Hash> = chain.commits.iter().map(|(c, _)| object_hash(c)).collect();
    fp!("rec.validated");
    store.clean_tmp(&lock)?; // R6
    fp!("rec.tmp_cleaned");
    store.gc_scratch(&lock, &parent, Some("rec.scratch_gc"))?;
    if !opt.keep_all_objects {
        store.gc_objects(&lock, &objects, Some("rec.objects_gc"))?;
    }
    let mut log = Log::open(&store)?;
    let kernel = if opt.kernel == Kernel::Avx2 { "avx2" } else { "scalar" };
    log.event(format!(
        "\"event\":\"recovered\",\"head\":{t},\"kernel\":\"{kernel}\",\"threads\":{},\"pid\":{}",
        opt.threads,
        std::process::id()
    ))?;
    log.on_durable(t, &parent)?; // R7: at least once, keyed by t
    fp!("rec.side_effects");

    let spec = genesis.data_spec()?;
    let hyper = genesis.adamw();
    while t < u64::from(genesis.steps) {
        fp::set_step(t);
        assert_mxcsr();
        let shards = plan(spec, t);
        fp!("step.dispatched");

        // One gradient per logical shard, from the address (parent, s) (I5).
        let mut grads = Vec::with_capacity(shards.len());
        for (s, ids) in (0u64..).zip(&shards) {
            let grad = match shard::read_grad(&store, &parent, s, ids) {
                Ok(grad) => {
                    log.event(format!("\"event\":\"grad_reused\",\"t\":{t},\"s\":{s}"))?;
                    grad
                }
                Err(e @ (Error::Missing(_) | Error::Corrupt(_))) => {
                    if matches!(e, Error::Corrupt(_)) {
                        log.event(format!("\"event\":\"grad_rejected\",\"t\":{t},\"s\":{s}"))?;
                        store.remove_grad(&parent, s)?;
                    }
                    #[cfg(feature = "inject-ftz")]
                    if t == 3 {
                        theseus_bits::set_ftz(); // NC-14
                    }
                    let outcome =
                        shard::compute_and_publish(&store, &parent, s, ids, &state.theta, &data, opt.kernel, opt.threads)?;
                    if outcome == Published::Identical {
                        log.event(format!("\"event\":\"publish_identical\",\"t\":{t},\"s\":{s}"))?;
                    }
                    shard::read_grad(&store, &parent, s, ids)?
                }
                Err(e) => return Err(e),
            };
            grads.push(grad);
        }
        fp!("step.grads_read");

        // Reduce, clip, AdamW: everything that decides bits, in SPEC order.
        let tokens = genesis.batch * genesis.data.tokens_per_sample;
        let shard_refs: Vec<ShardRef> = (0u64..)
            .zip(&shards)
            .zip(&grads)
            .map(|((s, ids), g)| ShardRef { s, samples: hex(&sample_hash(ids)), grad: hex(&g.hash), loss_sum: Bits(g.loss_sum) })
            .collect();
        let losses: Vec<f32> = grads.iter().map(|g| g.loss_sum).collect();
        let loss_sum = pair(losses.clone(), |a, b| a + b).expect("L >= 1");
        let mut g = reduce(grads.into_iter().map(|g| g.g).collect(), tokens);
        let halt = |what: &str| Error::NonFinite(format!("{what} at step {t}"));
        if !(all_finite(&g) && all_finite(&losses) && loss_sum.is_finite()) {
            return Err(halt("loss or gradient"));
        }
        let (gnorm, kappa) = clip(&mut g, genesis.opt.clip.0, opt.kernel);
        let lr = lr_at(genesis.opt.lr.0, t as u32, genesis.opt.warmup, genesis.steps);
        adamw_step(&mut state, &g, lr, &hyper);
        if !(all_finite(&state.theta) && all_finite(&state.m) && all_finite(&state.v)) {
            return Err(halt("updated state"));
        }
        fp!("step.reduced");

        let step = Step { lr: Bits(lr), tokens, loss_sum: Bits(loss_sum), gnorm: Bits(gnorm), kappa: Bits(kappa), shards: shard_refs };
        let (commit, object) = Commit::new(&run_id, t + 1, Some(&parent), &state, Some(step));
        let manifest = commit.to_bytes();
        store.commit(&lock, t + 1, &manifest, &object)?; // returns once durable
        t += 1;
        parent = sha256(&manifest);
        objects.push(sha256(&object));

        log.on_durable(t, &parent)?;
        fp!("step.side_effects");
        store.gc_scratch(&lock, &parent, None)?;
        fp!("step.scratch_gc");
        if !opt.keep_all_objects {
            store.gc_objects(&lock, &objects, None)?;
        }
        // control.json is applied here from M3 on.
        fp!("step.control_applied");
    }
    Ok(parent)
}

/// A protocol reader's one-line summary of the head.
pub fn status(run_dir: &Path) -> Result<String> {
    let chain = read_chain(&Store::new(run_dir))?;
    let (head, hash) = chain.commits.last().expect("non-empty");
    let loss = head.step.as_ref().map_or("none".into(), |s| format!("{}", s.loss_sum.0 / s.tokens as f32));
    Ok(format!("head t={} of {} hash={}\nrun_id={}\nloss={loss}", head.t, chain.genesis.steps, hex(hash), hex(&chain.run_id)))
}

/// Re-executes shard `s` of step `t` and prints the hash of every op output.
pub fn trace(run_dir: &Path, data: &Path, t: u64, s: u64, kernel: Kernel, threads: usize) -> Result<()> {
    let store = Store::new(run_dir);
    let chain = read_chain(&store)?;
    let data = Dataset::load(data)?;
    if data.sha256 != chain.genesis.data.sha256 {
        return Err(Error::Refused("dataset does not match genesis.json".into()));
    }
    let (commit, _) = chain.commits.get(t as usize).ok_or_else(|| Error::Missing(format!("commit {t}")))?;
    let state = load_state(&store, commit)?;
    let shards = plan(chain.genesis.data_spec()?, t);
    let ids = shards.get(s as usize).ok_or_else(|| Error::Other(format!("no shard {s}")))?;
    let (x, y) = data.batch(ids);
    let (grad, ..) = shard_grad_traced(&state.theta, &x, &y, kernel, threads, &mut |name, out| {
        println!("{name} {}", hex(&sha256(&f32_bytes(out))));
    });
    println!("grad {}", hex(&sha256(&f32_bytes(&grad))));
    Ok(())
}

