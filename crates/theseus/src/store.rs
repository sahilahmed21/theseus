//! The only code that creates or deletes names in the store (SPEC section 6).
//! Every durable file is written to a fresh temp file and published with `link`.

use std::collections::BTreeSet;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::{fp, hex, is_hash, sha256, Hash};

const CHUNK: usize = 64 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum Published {
    Published,
    /// The name already held these exact bytes.
    Identical,
}

/// Whose state retention keeps reachable (ARCHITECTURE 4.5).
pub fn retained(t: u64, head: u64) -> bool {
    t + 4 > head || t.is_multiple_of(50)
}

/// The exclusive flock on genesis.json; deleting anything requires it (I6).
pub struct RunLock(#[allow(dead_code)] File);

/// What a worker may do (I10): read, and publish scratch gradients. It has no
/// way to write objects/ or commits/.
pub struct ScratchStore {
    root: PathBuf,
}

/// The coordinator's store: everything a `ScratchStore` can do, plus commit and GC.
pub struct Store {
    scratch: ScratchStore,
}

impl std::ops::Deref for Store {
    type Target = ScratchStore;
    fn deref(&self) -> &ScratchStore {
        &self.scratch
    }
}

/// Writes a new file (O_EXCL), one failpoint per 64 KiB write(2).
fn write_new(path: &Path, data: &[u8], written: &str) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
    for chunk in data.chunks(CHUNK) {
        file.write_all(chunk)?;
        fp!(written);
    }
    Ok(())
}

fn ignore_missing(r: std::io::Result<()>) -> Result<()> {
    match r {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

pub fn fsync_dir(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

/// A failed create, write or link. No space and media errors are retryable
/// (FAILURE_MODEL row 10); a failed fsync is not, and is never mapped here.
fn write_error(path: &Path, e: std::io::Error) -> Error {
    let msg = format!("{}: {e}", path.display());
    match e.raw_os_error() {
        Some(libc::ENOSPC | libc::EIO | libc::EDQUOT | libc::EFBIG) => Error::Io(msg),
        _ => Error::Other(msg),
    }
}

/// An append-only diagnostic log under log/. Physical; not part of the store.
pub fn open_log(root: &Path, name: &str) -> Result<File> {
    Ok(OpenOptions::new().create(true).append(true).open(root.join("log").join(name))?)
}

/// A plain output file outside any run directory (`gen-data`).
pub fn write_output(path: &Path, data: &[u8]) -> Result<()> {
    fs::write(path, data)?;
    Ok(())
}

pub fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| match e.kind() {
        ErrorKind::NotFound => Error::Missing(path.display().to_string()),
        _ => Error::Other(format!("{}: {e}", path.display())),
    })
}

/// `publish(tmp, final)`: link, then unlink the temp file. An existing name must
/// hold the same bytes; otherwise both files are kept and the run halts.
pub fn publish(tmp: &Path, dst: &Path, linked: &str, unlinked: Option<&str>) -> Result<Published> {
    let outcome = match fs::hard_link(tmp, dst) {
        Ok(()) => Published::Published,
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            let (ours, theirs) = (read(tmp)?, read(dst)?);
            if ours != theirs {
                let mut kept = dst.as_os_str().to_owned();
                kept.push(format!(".conflict.{}", std::process::id()));
                fs::rename(tmp, &kept)?;
                return Err(Error::Alarm(format!(
                    "{}: existing sha256 {}, ours {}",
                    dst.display(),
                    hex(&sha256(&theirs)),
                    hex(&sha256(&ours))
                )));
            }
            Published::Identical
        }
        Err(e) => return Err(write_error(dst, e)),
    };
    fp!(linked);
    fs::remove_file(tmp)?;
    if let Some(name) = unlinked {
        fp!(name);
    }
    Ok(outcome)
}

impl ScratchStore {
    pub fn new(root: &Path) -> ScratchStore {
        ScratchStore { root: root.to_owned() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn genesis_path(&self) -> PathBuf {
        self.root.join("genesis.json")
    }

    fn object_path(&self, hash: &Hash) -> PathBuf {
        self.root.join("objects").join(hex(hash))
    }

    pub fn commit_path(&self, t: u64) -> PathBuf {
        self.root.join("commits").join(format!("{t:010}.json"))
    }

    pub fn grad_path(&self, commit: &Hash, shard: u64) -> PathBuf {
        #[cfg(feature = "inject-addr-t")]
        {
            let _ = commit; // NC-3: the address forgets which state it was computed from.
            self.root.join("scratch").join(format!("t{}", fp::step())).join(format!("{shard:04}.grad"))
        }
        #[cfg(not(feature = "inject-addr-t"))]
        self.root.join("scratch").join(hex(commit)).join(format!("{shard:04}.grad"))
    }

    /// The protocol read of one commit (SPEC 3.2): fsync commits/, then read.
    pub fn scan_one(&self, t: u64) -> Result<Vec<u8>> {
        #[cfg(not(feature = "inject-reader-no-fsync"))] // NC-16
        fsync_dir(&self.root.join("commits"))?;
        read(&self.commit_path(t))
    }

    /// The one read path for state objects (I3).
    pub fn read_object(&self, expect: &Hash) -> Result<Vec<u8>> {
        let bytes = read(&self.object_path(expect))?;
        if sha256(&bytes) != *expect {
            return Err(Error::Corrupt(format!("object {} does not hash to its name", hex(expect))));
        }
        Ok(bytes)
    }

    pub fn has_object(&self, hash: &Hash) -> bool {
        self.object_path(hash).exists()
    }

    fn scratch_state_path(&self, commit: &Hash) -> PathBuf {
        self.root.join("scratch").join(hex(commit)).join("state")
    }

    /// The state of a commit that has no snapshot, as the coordinator handed it
    /// to its workers. Hash-verified like an object (I3).
    pub fn read_scratch_state(&self, commit: &Hash, expect: &Hash) -> Result<Vec<u8>> {
        let bytes = read(&self.scratch_state_path(commit))?;
        if sha256(&bytes) != *expect {
            return Err(Error::Corrupt(format!("scratch state of {} does not hash to {}", hex(commit), hex(expect))));
        }
        Ok(bytes)
    }

    /// Ephemeral, never fsynced: a torn or stale file is replaced.
    pub fn publish_scratch_state(&self, commit: &Hash, data: &[u8]) -> Result<()> {
        if self.read_scratch_state(commit, &sha256(data)).is_ok() {
            return Ok(());
        }
        let dst = self.scratch_state_path(commit);
        let dir = dst.parent().expect("state path has a parent");
        DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(|e| write_error(dir, e))?;
        ignore_missing(fs::remove_file(&dst))?;
        let tmp = self.tmp("scratch/tmp", "state", data, "step.state_scratch")?;
        publish(&tmp, &dst, "step.state_scratch_link", None)?;
        Ok(())
    }

    /// Publishes a scratch file. Ephemeral: never fsynced.
    pub fn publish_scratch(&self, commit: &Hash, shard: u64, data: &[u8]) -> Result<Published> {
        let dst = self.grad_path(commit, shard);
        let dir = dst.parent().expect("grad path has a parent");
        DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(|e| write_error(dir, e))?;
        let tmp = self.tmp("scratch/tmp", "grad", data, "w.grad_written")?;
        publish(&tmp, &dst, "w.grad_link", None)
    }

    /// A fresh O_EXCL temp file `<role>-<pid>-<n>` holding `data`.
    fn tmp(&self, dir: &str, role: &str, data: &[u8], written: &str) -> Result<PathBuf> {
        static N: AtomicU64 = AtomicU64::new(0);
        loop {
            let n = N.fetch_add(1, Ordering::Relaxed);
            let path = self.root.join(dir).join(format!("{role}-{}-{n}", std::process::id()));
            match write_new(&path, data, written) {
                Ok(()) => return Ok(path),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(write_error(&path, e)),
            }
        }
    }
}

impl Store {
    pub fn new(root: &Path) -> Store {
        Store { scratch: ScratchStore::new(root) }
    }

    pub fn create_dirs(&self) -> Result<()> {
        for dir in ["", "objects", "commits", "tmp", "scratch", "scratch/tmp", "log"] {
            DirBuilder::new().recursive(true).mode(0o700).create(self.root.join(dir))?;
        }
        // `run` does not recreate directories, so the nested entry must be durable too.
        fsync_dir(&self.root.join("scratch"))?;
        fsync_dir(&self.root)?;
        match self.root.parent() {
            Some(p) if !p.as_os_str().is_empty() => fsync_dir(p),
            _ => fsync_dir(Path::new(".")),
        }
    }

    pub fn lock(&self) -> Result<RunLock> {
        let file = File::open(self.genesis_path())
            .map_err(|e| Error::Refused(format!("{}: {e} (run `init` first)", self.genesis_path().display())))?;
        file.try_lock().map_err(|e| Error::Refused(format!("cannot take the run lock: {e}")))?;
        Ok(RunLock(file))
    }

    fn durable_tmp(&self, role: &str, data: &[u8], written: &str, synced: &str) -> Result<PathBuf> {
        let tmp = self.tmp("tmp", role, data, written)?;
        File::open(&tmp)?.sync_all()?;
        fp!(synced);
        Ok(tmp)
    }

    /// The publish-once half of `init`: S0 object, genesis, C0, in that order.
    pub fn publish_init(&self, state: &[u8], genesis: &[u8], c0: &[u8]) -> Result<()> {
        let tmp = self.durable_tmp("init", state, "init.s0_written", "init.s0_fsync")?;
        publish(&tmp, &self.object_path(&sha256(state)), "init.s0_link", None)?;
        fsync_dir(&self.root.join("objects"))?;
        fp!("init.objects_fsync");
        let tmp = self.durable_tmp("init", genesis, "init.genesis_written", "init.genesis_fsync")?;
        publish(&tmp, &self.genesis_path(), "init.genesis_link", None).map_err(|e| match e {
            Error::Alarm(m) => Error::Refused(format!("genesis exists and differs: {m}")),
            e => e,
        })?;
        fsync_dir(&self.root)?;
        let tmp = self.durable_tmp("init", c0, "init.c0_written", "init.c0_fsync")?;
        publish(&tmp, &self.commit_path(0), "init.c0_link", None)?;
        fsync_dir(&self.root.join("commits"))?;
        fp!("init.commits_fsync");
        Ok(())
    }

    /// Publishes a snapshot outside a commit (recovery) and makes it durable.
    pub fn put_object(&self, _lock: &RunLock, state: &[u8]) -> Result<()> {
        let tmp = self.durable_tmp("commit", state, "rec.state_written", "rec.state_fsync")?;
        publish(&tmp, &self.object_path(&sha256(state)), "rec.state_link", None)?;
        fsync_dir(&self.root.join("objects"))?;
        fp!("rec.objects_fsync");
        Ok(())
    }

    /// `repair`: publishes `state` under `name`. A file already there that does
    /// not hash to `name` is kept as `<name>.corrupt[.n]`, never overwritten.
    pub fn restore_object(&self, _lock: &RunLock, name: &Hash, state: &[u8]) -> Result<()> {
        let dst = self.object_path(name);
        match self.read_object(name) {
            Ok(_) => return Ok(()),
            Err(Error::Missing(_)) => {}
            Err(Error::Corrupt(_)) => {
                for n in 0u32.. {
                    let mut kept = dst.as_os_str().to_owned();
                    kept.push(if n == 0 { ".corrupt".to_owned() } else { format!(".corrupt.{n}") });
                    match fs::hard_link(&dst, &kept) {
                        Ok(()) => break,
                        Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                        Err(e) => return Err(e.into()),
                    }
                }
                fp!("repair.kept");
                fsync_dir(&self.root.join("objects"))?;
                fs::remove_file(&dst)?;
                fp!("repair.removed");
            }
            Err(e) => return Err(e),
        }
        let tmp = self.durable_tmp("repair", state, "repair.state_written", "repair.state_fsync")?;
        publish(&tmp, &dst, "repair.state_link", None)?;
        fsync_dir(&self.root.join("objects"))?;
        fp!("repair.objects_fsync");
        Ok(())
    }

    /// Sets the grads of a step that raised the alarm aside (evidence), so that
    /// a restart computes them again instead of taking one of them.
    pub fn quarantine_scratch(&self, commit: &Hash) {
        let dir = self.root.join("scratch").join(hex(commit));
        let _ = fs::rename(&dir, dir.with_extension("alarm"));
    }

    /// Commit t, in the order of I1. Returns only once the commit is durable.
    /// `state` is `None` for a step between two snapshots.
    #[cfg(not(feature = "inject-inplace-commit"))]
    pub fn commit(&self, _lock: &RunLock, t: u64, manifest: &[u8], state: Option<&[u8]>) -> Result<Published> {
        if let Some(state) = state {
            let tmp = self.durable_tmp("commit", state, "commit.state_written", "commit.state_fsync")?;
            publish(&tmp, &self.object_path(&sha256(state)), "commit.state_link", None)?;
            #[cfg(not(feature = "inject-no-objects-fsync"))] // NC-13
            fsync_dir(&self.root.join("objects"))?;
            fp!("commit.objects_fsync");
        }
        #[cfg(not(feature = "inject-no-manifest-fsync"))]
        let tmp = self.durable_tmp("commit", manifest, "commit.manifest_written", "commit.manifest_fsync")?;
        #[cfg(feature = "inject-no-manifest-fsync")] // NC-13
        let tmp = self.tmp("tmp", "commit", manifest, "commit.manifest_written")?;
        #[cfg(not(feature = "inject-rename"))]
        let linked = publish(&tmp, &self.commit_path(t), "commit.link", Some("commit.tmp_unlink"))?; // COMMIT POINT
        #[cfg(feature = "inject-rename")]
        let linked = {
            fs::rename(&tmp, self.commit_path(t))?; // NC-2: silently overwrites
            Published::Published
        };
        #[cfg(feature = "inject-early-side-effect")] // NC-12: the side effect precedes durability
        {
            let line = format!("{{\"event\":\"committed\",\"t\":{t},\"commit\":\"{}\"}}\n", hex(&sha256(manifest)));
            open_log(&self.root, "events.jsonl")?.write_all(line.as_bytes())?;
        }
        fsync_dir(&self.root.join("commits"))?; // DURABLE
        fp!("commit.commits_fsync");
        Ok(linked) // `Identical` means another coordinator committed t first.
    }

    /// NC-1: the manifest gets its final name before the state exists.
    #[cfg(feature = "inject-inplace-commit")]
    pub fn commit(&self, _lock: &RunLock, t: u64, manifest: &[u8], state: Option<&[u8]>) -> Result<Published> {
        let state = state.expect("NC-1 runs with a snapshot every step");
        write_new(&self.commit_path(t), manifest, "commit.manifest_written")?;
        fp!("commit.link");
        let object = self.object_path(&sha256(state));
        write_new(&object, state, "commit.state_written")?;
        File::open(&object)?.sync_all()?;
        fp!("commit.state_fsync");
        fsync_dir(&self.root.join("objects"))?;
        File::open(self.commit_path(t))?.sync_all()?;
        fsync_dir(&self.root.join("commits"))?;
        fp!("commit.commits_fsync");
        Ok(Published::Published)
    }

    /// Deletes one rejected scratch grad before it is recomputed.
    pub fn remove_grad(&self, commit: &Hash, shard: u64) -> Result<()> {
        ignore_missing(fs::remove_file(self.grad_path(commit, shard)))
    }

    /// Bypasses the flock (two-coordinator tests). The caller must not GC.
    #[cfg(feature = "inject-lock")]
    pub fn lock_unsafe(&self) -> Result<RunLock> {
        Ok(RunLock(File::open(self.genesis_path())?))
    }

    /// The protocol reader (SPEC 3.2): fsync commits/, then list and read, in
    /// order of t. Names that are not `<10 digits>.json` are never joined.
    pub fn scan(&self) -> Result<Vec<(u64, Vec<u8>)>> {
        let dir = self.root.join("commits");
        #[cfg(not(feature = "inject-reader-no-fsync"))] // NC-16
        fsync_dir(&dir).map_err(|e| Error::Corrupt(format!("{}: {e}", dir.display())))?;
        fp!("rec.commits_fsynced");
        let mut ts = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let name = entry?.file_name();
            let t = name
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .filter(|d| d.len() == 10 && d.bytes().all(|b| b.is_ascii_digit()));
            if let Some(t) = t {
                ts.push(t.parse::<u64>().expect("ten digits"));
            }
        }
        ts.sort_unstable();
        ts.into_iter().map(|t| Ok((t, read(&self.commit_path(t))?))).collect()
    }

    fn remove_files(dir: &Path, failpoint: Option<&str>, keep: impl Fn(&str) -> bool) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if !entry.file_name().to_str().is_some_and(&keep) {
                fs::remove_file(entry.path())?;
                if let Some(name) = failpoint {
                    fp!(name);
                }
            }
        }
        Ok(())
    }

    pub fn clean_tmp(&self, _lock: &RunLock) -> Result<()> {
        for dir in ["tmp", "scratch/tmp"] {
            for entry in fs::read_dir(self.root.join(dir))? {
                ignore_missing(fs::remove_file(entry?.path()))?;
            }
        }
        Ok(())
    }

    /// Deletes every scratch directory except the head's.
    pub fn gc_scratch(&self, _lock: &RunLock, head: &Hash, failpoint: Option<&str>) -> Result<()> {
        let head = hex(head);
        for entry in fs::read_dir(self.root.join("scratch"))? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_str().is_some_and(|n| is_hash(n) && n != head) {
                Self::remove_files(&entry.path(), failpoint, |_| false)?;
                // A late worker can publish into it meanwhile: the next GC gets it.
                match fs::remove_dir(entry.path()) {
                    Err(e) if !matches!(e.kind(), ErrorKind::NotFound | ErrorKind::DirectoryNotEmpty) => return Err(e.into()),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Retention (ARCHITECTURE 4.5). `objects[t]` is the state of commit t. For
    /// the last 4 commits and every 50th, the newest snapshot at or below it is
    /// kept (with a snapshot every step, itself); every other object is deleted.
    pub fn gc_objects(&self, _lock: &RunLock, objects: &[Hash], failpoint: Option<&str>) -> Result<()> {
        let head = objects.len().saturating_sub(1);
        let keep: BTreeSet<String> = (0..objects.len())
            .filter(|t| retained(*t as u64, head as u64))
            .filter_map(|t| {
                if cfg!(feature = "inject-gc-no-anchor") {
                    return Some(&objects[t]);
                }
                objects[..=t].iter().rev().find(|h| self.has_object(h))
            })
            .map(hex)
            .collect();
        let dir = self.root.join("objects");
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            if entry.file_name().to_str().is_some_and(|n| is_hash(n) && !keep.contains(n)) {
                fs::remove_file(entry.path())?;
                if let Some(name) = failpoint {
                    fp!(name);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publish_once_compares_bytes_and_keeps_the_loser() {
        let dir = std::env::temp_dir().join(format!("theseus-publish-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::new(&dir);
        store.create_dirs().unwrap();
        let commit = sha256(b"c");
        assert_eq!(store.publish_scratch(&commit, 3, b"one").unwrap(), Published::Published);
        assert_eq!(store.publish_scratch(&commit, 3, b"one").unwrap(), Published::Identical);
        assert_eq!(store.publish_scratch(&commit, 3, b"two").unwrap_err().code(), 4);
        assert_eq!(fs::read(store.grad_path(&commit, 3)).unwrap(), b"one");
        let kept = format!("0003.grad.conflict.{}", std::process::id());
        assert_eq!(fs::read(store.grad_path(&commit, 3).with_file_name(kept)).unwrap(), b"two");
        fs::remove_dir_all(&dir).unwrap();
    }
}
