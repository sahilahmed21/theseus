//! Shard gradients: compute, publish to scratch and read back (SPEC 3.3, 6.5).
//! Used by the workers, the in-process coordinator and the R5 head check.

use theseus_bits::model::Arch;
use theseus_bits::optim::all_finite;
use theseus_bits::Kernel;

use crate::error::{Error, Result};
use crate::format::Dataset;
use crate::store::{Published, ScratchStore};
use crate::{f32_bytes, f32_from_bytes, fp, sample_hash, sha256, Hash};

pub const HEADER: usize = 132;
const MAGIC: &[u8; 4] = b"THSG";

pub struct Grad {
    pub g: Vec<f32>,
    pub loss_sum: f32,
    /// SHA-256 of the payload.
    pub hash: Hash,
}

/// Computes shard `s` of the step that starts at `commit` and publishes it.
/// Also says whether every value was finite, and the payload hash.
#[allow(clippy::too_many_arguments)]
pub fn compute_and_publish(
    store: &ScratchStore,
    commit: &Hash,
    s: u64,
    ids: &[u64],
    params: &[f32],
    data: &Dataset,
    kernel: Kernel,
    threads: usize,
) -> Result<(Published, bool, Hash)> {
    #[allow(unused_mut)]
    let (mut g, loss_sum, tokens) = data.shard_grad(params, ids, kernel, threads, &mut |_, _| {});
    #[cfg(feature = "inject-flip-grad")] // a value fault in one execution of one shard
    if kernel == Kernel::Avx2 && fp::step() == 3 && s == 2 {
        g[0] = f32::from_bits(g[0].to_bits() ^ (1 << 22));
    }
    fp!("w.shard_computed");
    let payload = f32_bytes(&g);
    let flags = u32::from(!(all_finite(&g) && loss_sum.is_finite()));
    let mut file = Vec::with_capacity(HEADER + payload.len());
    file.extend(MAGIC);
    file.extend(1u32.to_le_bytes());
    file.extend(commit);
    file.extend((s as u32).to_le_bytes());
    file.extend((g.len() as u64).to_le_bytes());
    file.extend(tokens.to_le_bytes());
    file.extend(loss_sum.to_bits().to_le_bytes());
    file.extend(sample_hash(ids));
    file.extend(flags.to_le_bytes());
    file.extend(0u32.to_le_bytes());
    let hash = sha256(&payload);
    file.extend(hash);
    assert_eq!(file.len(), HEADER);
    file.extend(payload);
    Ok((store.publish_scratch(commit, s, &file)?, flags == 0, hash))
}

/// `Missing` or `Corrupt` mean the shard has to be (re)computed.
pub fn read_grad(store: &ScratchStore, arch: Arch, commit: &Hash, s: u64, ids: &[u64]) -> Result<Grad> {
    let n_params = arch.n_params();
    // A record is one sample; the token count is per sample times samples.
    let tokens = ids.len() as u64
        * match arch {
            Arch::Mlp => 1,
            Arch::Gpt(c) => c.ctx as u64,
        };
    let path = store.grad_path(commit, s);
    let file = crate::store::read(&path)?;
    let reject = |what: &str| Err(Error::Corrupt(format!("{}: {what}", path.display())));
    if file.len() != HEADER + 4 * n_params {
        return reject("wrong length");
    }
    let u32_at = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().expect("4 bytes"));
    if &file[..4] != MAGIC || u32_at(4) != 1 {
        return reject("magic or version");
    }
    if (!cfg!(feature = "inject-addr-t") && file[8..40] != *commit) || u64::from(u32_at(40)) != s {
        return reject("header does not match the path");
    }
    if file[44..52] != (n_params as u64).to_le_bytes() || u64::from(u32_at(52)) != tokens || u32_at(96) != 0 {
        return reject("float count, token count or reserved word");
    }
    if !cfg!(feature = "inject-addr-t") && file[60..92] != sample_hash(ids) {
        return reject("samples hash");
    }
    let hash = sha256(&file[HEADER..]);
    if file[100..HEADER] != hash {
        return reject("payload hash");
    }
    Ok(Grad { g: f32_from_bytes(&file[HEADER..]), loss_sum: f32::from_bits(u32_at(56)), hash })
}
