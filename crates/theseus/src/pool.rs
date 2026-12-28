//! The coordinator's side of the protocol: spawn, dispatch, liveness
//! (ARCHITECTURE 4.2-4.3). One reader and one writer thread per worker; all
//! decisions are taken on the calling thread.

use std::collections::BTreeMap;
use std::io::{BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use theseus_bits::model::Arch;
use theseus_bits::Kernel;

use crate::coordinator::Log;
use crate::error::{Error, Result};
use crate::shard::{self, Grad};
use crate::store::{open_log, Store};
use crate::worker::{kernel_name, read_line, Message, Task, MAX_LINE, SPEC};
use crate::{hex, Hash};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Spec {
    pub kernel: Kernel,
    pub threads: usize,
}

/// Shards per (worker, forced kernel: `true` is AVX2, `None` the worker's own).
type Batches = BTreeMap<(u64, Option<bool>), Vec<u64>>;

struct Worker {
    spec: Spec,
    child: Child,
    lines: Sender<Vec<u8>>,
}

/// A needed shard: who was asked, and when last.
#[derive(Default)]
struct Pending {
    holders: Vec<u64>,
    sent: Option<Instant>,
    dups: u32,
    /// Kernels that reported the grad now at the address (`--dual-exec`).
    confirmed: Vec<Kernel>,
}

fn other_kernel(k: Kernel) -> Kernel {
    if k == Kernel::Avx2 {
        Kernel::Scalar
    } else {
        Kernel::Avx2
    }
}

/// One gradient per shard, plus (NC-10 only) the ones counted a second time.
pub struct Collected {
    pub grads: Vec<Option<Grad>>,
    pub extra: Vec<Vec<f32>>,
}

/// Forced duplicate dispatch (inject-dup): one duplicate per shard, at once.
const FORCE_DUP: bool = cfg!(feature = "inject-dup");
const STALL: Duration = Duration::from_secs(60);

pub struct Pool {
    run: PathBuf,
    data: PathBuf,
    pub target: Vec<Spec>,
    /// Both kernels must publish the same bytes before a shard counts.
    dual: bool,
    workers: BTreeMap<u64, Worker>,
    closing: Vec<Child>,
    tx: Sender<(u64, Option<Vec<u8>>)>,
    rx: Receiver<(u64, Option<Vec<u8>>)>,
    next_id: u64,
    next_task: u64,
    spawned: u64,
    /// Recent shard times, for the timeout.
    times: Vec<Duration>,
    deaths: u32,
    respawn_at: Instant,
}

/// Exit status 4 of a worker is its publish byte compare failing (G1).
fn alarm_status(status: std::process::ExitStatus) -> Result<()> {
    match status.code() {
        Some(4) => Err(Error::Alarm("a worker found different bytes at its grad address (see log/)".into())),
        _ => Ok(()),
    }
}

impl Pool {
    pub fn new(run: PathBuf, data: PathBuf, dual: bool) -> Pool {
        let (tx, rx) = mpsc::channel();
        Pool {
            run,
            data,
            target: Vec::new(),
            dual,
            workers: BTreeMap::new(),
            closing: Vec::new(),
            tx,
            rx,
            next_id: 0,
            next_task: 0,
            spawned: 0,
            times: Vec::new(),
            deaths: 0,
            respawn_at: Instant::now(),
        }
    }

    fn spawn(&mut self, spec: Spec) -> Result<Worker> {
        let exe = std::env::current_exe()?;
        let mut command = Command::new(exe);
        command.arg("worker").arg(&self.run).arg("--data").arg(&self.data);
        command.args(["--kernel", kernel_name(spec.kernel), "--threads", &spec.threads.to_string()]);
        let stderr = open_log(&self.run, &format!("workers-{}.log", std::process::id()))?;
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(stderr);
        // A failpoint aimed at workers hits the first one only, so that its
        // replacement can finish (TESTING 4.1).
        if self.spawned > 0 {
            command.env_remove("THESEUS_FP");
        }
        let mut child = command.spawn()?;
        self.spawned += 1;
        let id = self.next_id;
        self.next_id += 1;
        let mut stdin = child.stdin.take().expect("piped");
        let (lines, queue) = mpsc::channel::<Vec<u8>>();
        // Writes never block the state machine; dropping `lines` is the EOF.
        std::thread::spawn(move || {
            for line in queue {
                if stdin.write_all(&line).is_err() {
                    break;
                }
            }
        });
        let mut stdout = BufReader::new(child.stdout.take().expect("piped"));
        let tx = self.tx.clone();
        std::thread::spawn(move || loop {
            let line = read_line(&mut stdout);
            let end = line.is_none();
            if tx.send((id, line)).is_err() || end {
                break;
            }
        });
        Ok(Worker { spec, child, lines })
    }

    /// Makes the live workers match `target`: closes the surplus, spawns the rest.
    fn ensure(&mut self, log: &mut Log) -> Result<()> {
        let mut missing = self.target.clone();
        let surplus: Vec<u64> = self
            .workers
            .iter()
            .filter(|(_, w)| match missing.iter().position(|s| *s == w.spec) {
                Some(i) => {
                    missing.remove(i);
                    false
                }
                None => true,
            })
            .map(|(id, _)| *id)
            .collect();
        for id in surplus {
            let worker = self.workers.remove(&id).expect("listed");
            self.closing.push(worker.child); // dropping `lines` closes its stdin
        }
        self.reap(log)?;
        if Instant::now() < self.respawn_at {
            return Ok(());
        }
        for spec in missing {
            match self.spawn(spec) {
                Ok(worker) => {
                    log.event(format!(
                        "\"event\":\"spawn\",\"pid\":{},\"kernel\":\"{}\",\"threads\":{}",
                        worker.child.id(),
                        kernel_name(spec.kernel),
                        spec.threads
                    ));
                    self.workers.insert(self.next_id - 1, worker);
                }
                Err(e) => {
                    log.event(format!("\"event\":\"spawn_failed\",\"error\":\"{}\"", e.to_string().replace(['"', '\\'], " ")));
                    self.back_off();
                    break;
                }
            }
        }
        Ok(())
    }

    fn back_off(&mut self) {
        self.deaths += 1;
        // The first death respawns at once; a crash loop backs off to 5 s.
        if self.deaths > 1 {
            let wait = Duration::from_millis(50 << self.deaths.min(7)).min(Duration::from_secs(5));
            self.respawn_at = Instant::now() + wait;
        }
    }

    fn reap(&mut self, log: &mut Log) -> Result<()> {
        let mut exited = Vec::new();
        self.closing.retain_mut(|child| match child.try_wait() {
            Ok(Some(status)) => {
                exited.push((child.id(), status));
                false
            }
            _ => true,
        });
        exited.into_iter().try_for_each(|(pid, status)| {
            if !status.success() {
                log.event(format!("\"event\":\"worker_exit\",\"pid\":{pid},\"status\":\"{status}\""));
            }
            alarm_status(status)
        })
    }

    /// Closes every worker; one that does not leave within 2 s is killed.
    pub fn shutdown(&mut self, log: &mut Log) -> Result<()> {
        self.target.clear();
        for (_, worker) in std::mem::take(&mut self.workers) {
            self.closing.push(worker.child);
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.closing.is_empty() && Instant::now() < deadline {
            self.reap(log)?;
            std::thread::sleep(Duration::from_millis(1));
        }
        for child in &mut self.closing {
            let _ = child.kill();
            let _ = child.wait();
        }
        Ok(())
    }

    fn timeout(&self) -> Duration {
        if FORCE_DUP {
            return Duration::ZERO;
        }
        let mut times = self.times.clone();
        times.sort_unstable();
        times.get(times.len() / 2).map_or(Duration::ZERO, |m| *m * 20).max(Duration::from_secs(1))
    }

    /// Sends each worker its shards, in lines of at most `MAX_LINE` bytes.
    fn send(&mut self, batches: Batches, commit: &Hash, t: u64, tasks: &mut BTreeMap<u64, Kernel>) {
        for ((id, forced), shards) in batches {
            let Some(worker) = self.workers.get(&id) else { continue };
            for chunk in shards.chunks(256) {
                self.next_task += 1;
                let forced = forced.map(|avx2| if avx2 { Kernel::Avx2 } else { Kernel::Scalar });
                tasks.insert(self.next_task, forced.unwrap_or(worker.spec.kernel));
                let kernel = forced.map(|k| kernel_name(k).to_owned());
                let task = Task { task: self.next_task, commit: hex(commit), t, shards: chunk.to_vec(), kernel };
                let mut line = serde_json::to_vec(&task).expect("a task serializes");
                line.push(b'\n');
                assert!(line.len() <= MAX_LINE);
                let _ = worker.lines.send(line); // a dead worker shows up as EOF
            }
        }
    }

    /// The least-loaded worker not already asked, preferring another kernel.
    fn other_worker(&self, holders: &[u64], need: &BTreeMap<u64, Pending>) -> Option<u64> {
        let kernels: Vec<Kernel> = holders.iter().filter_map(|h| self.workers.get(h)).map(|w| w.spec.kernel).collect();
        let load = |id: u64| need.values().filter(|p| p.holders.contains(&id)).count();
        let fresh = self.workers.iter().filter(|(id, _)| !holders.contains(id));
        fresh
            .min_by_key(|(id, w)| (kernels.contains(&w.spec.kernel), load(**id)))
            .map(|(id, _)| *id)
            .or_else(|| self.workers.keys().next().copied())
    }

    fn accept(&mut self, need: &mut BTreeMap<u64, Pending>, got: &mut Collected, s: u64, grad: Grad) {
        if let Some(at) = need.remove(&s).and_then(|p| p.sent) {
            self.times.push(at.elapsed());
            if self.times.len() > 64 {
                self.times.remove(0);
            }
        }
        got.grads[s as usize] = Some(grad);
    }

    /// Fills every `None` in `got.grads` from the address (commit, s), with the
    /// workers' help. A `done` only prompts a verified read.
    #[allow(clippy::too_many_arguments)]
    pub fn collect(
        &mut self,
        store: &Store,
        log: &mut Log,
        arch: Arch,
        commit: &Hash,
        t: u64,
        shards: &[Vec<u64>],
        got: &mut Collected,
    ) -> Result<()> {
        let mut need: BTreeMap<u64, Pending> =
            (0u64..).zip(&got.grads).filter(|(_, g)| g.is_none()).map(|(s, _)| (s, Pending::default())).collect();
        let mut tasks = BTreeMap::new();
        let mut progress = Instant::now();
        let mut refused = 0;
        while !need.is_empty() {
            self.ensure(log)?;
            // Round-robin over live workers for shards nobody holds.
            let ids: Vec<u64> = self.workers.keys().copied().collect();
            let mut batches = Batches::new();
            if !ids.is_empty() {
                for (i, (s, p)) in need.iter_mut().filter(|(_, p)| p.holders.is_empty()).enumerate() {
                    let id = ids[i % ids.len()];
                    p.holders.push(id);
                    p.sent = Some(Instant::now());
                    batches.entry((id, None)).or_default().push(*s);
                    if self.dual {
                        // The next worker (itself if alone) with the other kernel.
                        let second = ids[(i + 1) % ids.len()];
                        let forced = other_kernel(self.workers[&id].spec.kernel) == Kernel::Avx2;
                        p.holders.push(second);
                        batches.entry((second, Some(forced))).or_default().push(*s);
                    }
                }
            }
            self.send(batches, commit, t, &mut tasks);

            // Duplicate dispatch of the overdue.
            let timeout = self.timeout();
            let due: Vec<u64> = need
                .iter()
                .filter(|(_, p)| p.sent.is_some_and(|at| at.elapsed() >= timeout) && !(FORCE_DUP && p.dups > 0))
                .map(|(s, _)| *s)
                .collect();
            let mut batches = Batches::new();
            for s in due {
                let Some(id) = self.other_worker(&need[&s].holders, &need) else { continue };
                let p = need.get_mut(&s).expect("listed");
                p.holders.push(id);
                p.sent = Some(Instant::now());
                p.dups += 1;
                // The kernel still unconfirmed; alternate while neither is.
                let forced = self.dual.then(|| match p.confirmed.first() {
                    Some(k) => other_kernel(*k) == Kernel::Avx2,
                    None => p.dups.is_multiple_of(2),
                });
                log.event(format!("\"event\":\"dup_dispatch\",\"t\":{t},\"s\":{s}"));
                batches.entry((id, forced)).or_default().push(s);
            }
            self.send(batches, commit, t, &mut tasks);

            if progress.elapsed() > STALL {
                return Err(Error::Other(format!("no worker progress for {} s", STALL.as_secs())));
            }
            let mut next = match self.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(m) => Some(m),
                // A quiet tick: ask the store, so a lost `done` costs one tick
                // and not the shard timeout (ARCHITECTURE 3.3).
                // Not with dual execution: one file says nothing about two.
                Err(RecvTimeoutError::Timeout) => {
                    let asked: Vec<u64> = if self.dual { Vec::new() } else { need.keys().copied().collect() };
                    for s in asked {
                        if let Ok(grad) = shard::read_grad(store, arch, commit, s, &shards[s as usize]) {
                            self.accept(&mut need, got, s, grad);
                            progress = Instant::now();
                        }
                    }
                    None
                }
                Err(RecvTimeoutError::Disconnected) => unreachable!("the pool holds a sender"),
            };
            while let Some((id, line)) = next.take() {
                let Some(line) = line else {
                    // EOF. A worker we closed ourselves is no longer listed.
                    if let Some(mut worker) = self.workers.remove(&id) {
                        let status = worker.child.wait()?;
                        log.event(format!("\"event\":\"worker_exit\",\"pid\":{},\"status\":\"{status}\"", worker.child.id()));
                        alarm_status(status)?;
                        need.values_mut().for_each(|p| p.holders.retain(|h| *h != id));
                        self.back_off();
                    }
                    next = self.rx.try_recv().ok();
                    continue;
                };
                match serde_json::from_slice::<Message>(&line) {
                    Ok(Message::Hello { hello }) => {
                        if hello.spec != SPEC {
                            if let Some(w) = self.workers.get_mut(&id) {
                                let _ = w.child.kill(); // FAILURE_MODEL row 16
                            }
                        }
                        progress = Instant::now();
                    }
                    Ok(Message::Done { task, s, ok, err, h }) if tasks.contains_key(&task) => {
                        (progress, self.deaths) = (Instant::now(), 0);
                        if need.contains_key(&s) {
                            match shard::read_grad(store, arch, commit, s, &shards[s as usize]) {
                                Ok(grad) if !self.dual => self.accept(&mut need, got, s, grad),
                                // A `done` counts only if it names the bytes at the address.
                                Ok(grad) => {
                                    let p = need.get_mut(&s).expect("still needed");
                                    let kernel = tasks[&task];
                                    if h.as_deref() == Some(hex(&grad.hash).as_str()) && !p.confirmed.contains(&kernel) {
                                        p.confirmed.push(kernel);
                                    }
                                    if p.confirmed.len() == 2 {
                                        self.accept(&mut need, got, s, grad);
                                    }
                                }
                                Err(e @ (Error::Missing(_) | Error::Corrupt(_))) => {
                                    if matches!(e, Error::Corrupt(_)) {
                                        log.event(format!("\"event\":\"grad_rejected\",\"t\":{t},\"s\":{s}"));
                                        store.remove_grad(commit, s)?;
                                    }
                                    if err.as_deref() == Some("io") {
                                        return Err(Error::Io(format!("a worker could not publish shard {s}")));
                                    }
                                    // An `ok` with nothing there is a stray hint: the timeout covers it.
                                    if !ok || matches!(e, Error::Corrupt(_)) {
                                        refused += 1;
                                        if refused > 16 {
                                            return Err(Error::Corrupt(format!("shard {s} of step {t}: {e}")));
                                        }
                                        need.get_mut(&s).expect("still needed").holders.retain(|h| *h != id);
                                    }
                                }
                                Err(e) => return Err(e),
                            }
                        } else if cfg!(feature = "inject-msg-dedupe") && ok {
                            // NC-10: every `done` adds its gradient again.
                            if let Some(Some(g)) = got.grads.get(s as usize) {
                                got.extra.push(g.g.clone());
                            }
                        }
                    }
                    Ok(Message::Done { .. }) => {} // another step's commit
                    Err(_) => log.event("\"event\":\"bad_message\"".into()),
                }
                next = self.rx.try_recv().ok();
            }
        }
        self.reap(log)
    }
}
