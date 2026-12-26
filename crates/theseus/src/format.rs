//! Canonical JSON for genesis and commit records (SPEC 6.2-6.3), the config
//! file, the dataset and the state object. serde parses; bytes are written by
//! hand, and a record is canonical iff re-serializing it gives the same bytes.

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use theseus_bits::data::{philox4x32, DataSpec};
use theseus_bits::model::{shard_grad_traced, Arch, D_HIDDEN, D_IN, D_OUT};
use theseus_bits::optim::{AdamW, State};
use theseus_bits::{gpt, Kernel};

use crate::error::{Error, Result};
use crate::{f32_bytes, f32_from_bytes, hex, sha256, Hash};

pub const GENESIS_FORMAT: &str = "theseus.genesis/1";
pub const COMMIT_FORMAT: &str = "theseus.commit/1";
pub const SPEC: &str = "theseus-spec/1";
/// An MLP record: `D_IN` f32 features and a u32 label.
pub const MLP_RECORD_BYTES: usize = D_IN * 4 + 4;

/// An f32 carried as its bit pattern, `"0x%08x"`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bits(pub f32);

impl<'de> Deserialize<'de> for Bits {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        s.strip_prefix("0x")
            .filter(|h| h.len() == 8)
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .map(|b| Bits(f32::from_bits(b)))
            .ok_or_else(|| serde::de::Error::custom("not a 0x%08x f32"))
    }
}

impl std::fmt::Display for Bits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "\"0x{:08x}\"", self.0.to_bits())
    }
}

#[derive(Deserialize, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Model {
    Mlp { d_in: usize, d_hidden: usize, d_out: usize, act: String },
    Gpt { vocab: usize, ctx: usize, d: usize, heads: usize, layers: usize, d_ff: usize },
}

/// Bytes are tokens: the only GPT vocabulary.
const BYTE_VOCAB: usize = 256;

impl Model {
    /// The implemented model this names, or why there is none.
    pub fn arch(&self) -> Result<Arch> {
        let refuse = |m: &str| Error::Refused(format!("model: {m}"));
        match *self {
            Model::Mlp { d_in, d_hidden, d_out, ref act } => {
                if (d_in, d_hidden, d_out, act.as_str()) != (D_IN, D_HIDDEN, D_OUT, "tanh") {
                    return Err(refuse(&format!("only the {D_IN}-{D_HIDDEN}-{D_OUT} tanh mlp is implemented")));
                }
                Ok(Arch::Mlp)
            }
            Model::Gpt { vocab, ctx, d, heads, layers, d_ff } => {
                let sizes = [ctx, d, heads, layers, d_ff];
                if vocab != BYTE_VOCAB || sizes.iter().any(|&v| !(1..=4096).contains(&v)) || layers > 64 || !d.is_multiple_of(heads) {
                    return Err(refuse("gpt needs vocab 256, sizes in 1..=4096, layers <= 64 and heads | d"));
                }
                let config = gpt::Config { vocab, ctx, d, heads, layers, d_ff };
                if config.n_params() > 1 << 26 {
                    return Err(refuse("more than 2^26 parameters"));
                }
                Ok(Arch::Gpt(config))
            }
        }
    }

    fn to_json(&self) -> String {
        match self {
            Model::Mlp { d_in, d_hidden, d_out, act } => {
                format!("{{\"kind\":\"mlp\",\"d_in\":{d_in},\"d_hidden\":{d_hidden},\"d_out\":{d_out},\"act\":\"{act}\"}}")
            }
            Model::Gpt { vocab, ctx, d, heads, layers, d_ff } => format!(
                "{{\"kind\":\"gpt\",\"vocab\":{vocab},\"ctx\":{ctx},\"d\":{d},\"heads\":{heads},\"layers\":{layers},\"d_ff\":{d_ff}}}"
            ),
        }
    }
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Opt {
    pub lr: Bits,
    pub beta1: Bits,
    pub beta2: Bits,
    pub c1: Bits,
    pub c2: Bits,
    pub eps: Bits,
    pub wd: Bits,
    pub clip: Bits,
    pub warmup: u32,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Data {
    pub sha256: String,
    pub records: u64,
    pub record_bytes: u64,
    pub tokens_per_sample: u64,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Genesis {
    pub format: String,
    pub spec: String,
    pub model: Model,
    pub opt: Opt,
    pub steps: u32,
    pub batch: u64,
    pub shards: u64,
    pub seed: String,
    pub data: Data,
    pub init: String,
    /// Fork parent. Forking is not implemented: always null.
    pub parent: Option<serde_json::Value>,
}

impl Genesis {
    pub fn to_bytes(&self) -> Vec<u8> {
        let (m, o, d) = (&self.model, &self.opt, &self.data);
        format!(
            "{{\"format\":\"{}\",\"spec\":\"{}\",\"model\":{},\
\"opt\":{{\"lr\":{},\"beta1\":{},\"beta2\":{},\"c1\":{},\"c2\":{},\"eps\":{},\"wd\":{},\"clip\":{},\"warmup\":{}}},\
\"steps\":{},\"batch\":{},\"shards\":{},\"seed\":\"{}\",\
\"data\":{{\"sha256\":\"{}\",\"records\":{},\"record_bytes\":{},\"tokens_per_sample\":{}}},\"init\":\"{}\",\"parent\":null}}",
            self.format, self.spec, m.to_json(),
            o.lr, o.beta1, o.beta2, o.c1, o.c2, o.eps, o.wd, o.clip, o.warmup,
            self.steps, self.batch, self.shards, self.seed,
            d.sha256, d.records, d.record_bytes, d.tokens_per_sample, self.init
        )
        .into_bytes()
    }

    /// Parses stored bytes; unknown versions and non-canonical bytes are refused (G9).
    pub fn parse(bytes: &[u8]) -> Result<Genesis> {
        let g: Genesis = serde_json::from_slice(bytes).map_err(|e| Error::Refused(format!("genesis.json: {e}")))?;
        if g.format != GENESIS_FORMAT || g.spec != SPEC {
            return Err(Error::Refused(format!("unknown format {} or spec {}", g.format, g.spec)));
        }
        if g.to_bytes() != bytes {
            return Err(Error::Refused("genesis.json is not canonical".into()));
        }
        Ok(g)
    }

    pub fn data_spec(&self) -> Result<DataSpec> {
        let seed = self.seed.parse().map_err(|_| Error::Refused("genesis seed is not a u64".into()))?;
        Ok(DataSpec { seed, records: self.data.records, batch: self.batch, shards: self.shards })
    }

    pub fn adamw(&self) -> AdamW {
        let o = &self.opt;
        AdamW { beta1: o.beta1.0, beta2: o.beta2.0, c1: o.c1.0, c2: o.c2.0, eps: o.eps.0, wd: o.wd.0 }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: Model,
    opt: ConfigOpt,
    steps: u32,
    batch: u64,
    shards: u64,
    seed: u64,
}

/// Decimal hyperparameters are read as text so that `f32::from_str` rounds once.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigOpt {
    lr: Box<RawValue>,
    beta1: Box<RawValue>,
    beta2: Box<RawValue>,
    eps: Box<RawValue>,
    wd: Box<RawValue>,
    clip: Box<RawValue>,
    warmup: u32,
}

pub struct Dataset {
    arch: Arch,
    bytes: Vec<u8>,
    pub records: u64,
    pub sha256: String,
}

impl Dataset {
    /// Reads a file of fixed-size records of the shape `arch` consumes.
    pub fn load(path: &Path, arch: Arch) -> Result<Dataset> {
        let bytes = crate::store::read(path).map_err(|e| Error::Refused(format!("dataset: {e}")))?;
        let size = record_bytes(arch);
        if bytes.is_empty() || bytes.len() % size != 0 {
            return Err(Error::Refused(format!("dataset length {} is not a multiple of {size}", bytes.len())));
        }
        if arch == Arch::Mlp {
            for record in bytes.chunks(size) {
                let label = label_of(record);
                if label as usize >= D_OUT {
                    return Err(Error::Refused(format!("dataset label {label} is out of range")));
                }
            }
        }
        let records = (bytes.len() / size) as u64;
        let sha256 = hex(&sha256(&bytes));
        Ok(Dataset { arch, bytes, records, sha256 })
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    /// Gradient, loss sum and token count of the samples `ids`, in that order,
    /// reporting every op output to `op`.
    pub fn shard_grad(&self, params: &[f32], ids: &[u64], kernel: Kernel, threads: usize, op: &mut dyn FnMut(&str, &[f32])) -> (Vec<f32>, f32, u32) {
        let size = record_bytes(self.arch);
        let records = ids.iter().map(|&i| &self.bytes[i as usize * size..][..size]);
        match self.arch {
            Arch::Mlp => {
                let x: Vec<f32> = records.clone().flat_map(|r| f32_from_bytes(&r[..D_IN * 4])).collect();
                let y: Vec<u32> = records.map(label_of).collect();
                shard_grad_traced(params, &x, &y, kernel, threads, op)
            }
            Arch::Gpt(c) => {
                // A record is ctx + 1 bytes: inputs are all but the last, targets all but the first.
                let tokens = |from: usize| records.clone().flat_map(|r| &r[from..from + c.ctx]).map(|&b| u32::from(b)).collect::<Vec<_>>();
                let ex = gpt::Exec { threads, kernel };
                gpt::shard_grad_traced(c, params, &tokens(0), &tokens(1), c.ctx, ex, op)
            }
        }
    }
}

fn label_of(record: &[u8]) -> u32 {
    u32::from_le_bytes(record[D_IN * 4..].try_into().expect("4 bytes"))
}

pub fn record_bytes(arch: Arch) -> usize {
    match arch {
        Arch::Mlp => MLP_RECORD_BYTES,
        Arch::Gpt(c) => c.ctx + 1,
    }
}

fn tokens_per_sample(arch: Arch) -> u64 {
    match arch {
        Arch::Mlp => 1,
        Arch::Gpt(c) => c.ctx as u64,
    }
}

/// A byte-level corpus: the files concatenated in the sorted order of their
/// paths as given. `ctx + 1` bytes make a record; the remainder is dropped.
pub fn gen_corpus(paths: &[&str], ctx: usize) -> Result<Vec<u8>> {
    let mut paths = paths.to_vec();
    paths.sort_unstable();
    let mut out = Vec::new();
    for path in paths {
        out.extend(crate::store::read(Path::new(path)).map_err(|e| Error::Other(format!("{path}: {e}")))?);
    }
    out.truncate(out.len() / (ctx + 1) * (ctx + 1));
    Ok(out)
}

/// Deterministic synthetic data: uniform features in [-1, 1), label = argmax of
/// a fixed linear teacher (its weights do not depend on `seed`).
pub fn gen_data(records: u64, seed: u64) -> Vec<u8> {
    let uniform = |key: [u32; 2], a: u64, b: usize| {
        let r = philox4x32(key, [a as u32, (a >> 32) as u32, b as u32, 2])[0];
        (r >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    let teacher: Vec<f32> = (0..D_IN * D_OUT).map(|i| uniform([0x7ea, 0xc4e], i as u64, 0)).collect();
    let mut out = Vec::new();
    for n in 0..records {
        let x: Vec<f32> = (0..D_IN).map(|j| uniform([seed as u32, (seed >> 32) as u32], n, j)).collect();
        let score = |k: usize| x.iter().enumerate().fold(0.0f32, |s, (j, v)| s + v * teacher[j * D_OUT + k]);
        let label = (1..D_OUT).fold(0, |best, k| if score(k) > score(best) { k } else { best });
        out.extend(f32_bytes(&x));
        out.extend((label as u32).to_le_bytes());
    }
    out
}

/// R as configured, the S0 object it names and the dataset it hashes.
pub fn build_genesis(config: &Path, data_path: &Path) -> Result<(Genesis, Vec<u8>, Dataset)> {
    let refuse = |m: String| Error::Refused(format!("config: {m}"));
    let text = crate::store::read(config).map_err(|e| refuse(e.to_string()))?;
    let c: Config = serde_json::from_slice(&text).map_err(|e| refuse(e.to_string()))?;
    let num = |v: &RawValue| match v.get().parse::<f32>() {
        Ok(f) if f.is_finite() => Ok(Bits(f)),
        _ => Err(refuse(format!("{} is not a finite number", v.get()))),
    };
    let o = &c.opt;
    let (beta1, beta2) = (num(&o.beta1)?, num(&o.beta2)?);
    let arch = c.model.arch()?;
    let data = Dataset::load(data_path, arch)?;
    let (records, per_sample) = (data.records, tokens_per_sample(arch));
    let tokens = c.batch.saturating_mul(per_sample);
    if !(1..=4096).contains(&c.shards) || c.batch == 0 || !c.batch.is_multiple_of(c.shards) || tokens >= 1 << 24 {
        return Err(refuse("need 1 <= shards <= 4096, shards | batch and fewer than 2^24 tokens per step".into()));
    }
    if c.opt.warmup > c.steps || (c.steps as u64 * c.batch) / records >= 1 << 32 {
        return Err(refuse("need warmup <= steps and fewer than 2^32 epochs".into()));
    }

    let state0 = state_bytes(&State::new(arch.init(c.seed)));
    let genesis = Genesis {
        format: GENESIS_FORMAT.into(),
        spec: SPEC.into(),
        model: c.model,
        opt: Opt {
            lr: num(&o.lr)?,
            beta1,
            beta2,
            c1: Bits(1.0 - beta1.0),
            c2: Bits(1.0 - beta2.0),
            eps: num(&o.eps)?,
            wd: num(&o.wd)?,
            clip: num(&o.clip)?,
            warmup: o.warmup,
        },
        steps: c.steps,
        batch: c.batch,
        shards: c.shards,
        seed: c.seed.to_string(),
        data: Data { sha256: data.sha256.clone(), records, record_bytes: record_bytes(arch) as u64, tokens_per_sample: per_sample },
        init: hex(&sha256(&state0)),
        parent: None,
    };
    Ok((genesis, state0, data))
}

/// theta, then m, then v, each in canonical tensor order (SPEC 6.4).
pub fn state_bytes(s: &State) -> Vec<u8> {
    f32_bytes(s.theta.iter().chain(&s.m).chain(&s.v))
}

#[derive(Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TensorRef {
    pub name: String,
    pub shape: Vec<usize>,
    pub param: String,
    pub m: String,
    pub v: String,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct StateRef {
    pub object: String,
    pub bytes: usize,
    pub tensors: Vec<TensorRef>,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Powers {
    pub p1: Bits,
    pub p2: Bits,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct ShardRef {
    pub s: u64,
    pub samples: String,
    pub grad: String,
    pub loss_sum: Bits,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub lr: Bits,
    pub tokens: u64,
    pub loss_sum: Bits,
    pub gnorm: Bits,
    pub kappa: Bits,
    pub shards: Vec<ShardRef>,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Commit {
    pub format: String,
    pub run: String,
    pub t: u64,
    pub parent: Option<String>,
    pub state: StateRef,
    pub opt: Powers,
    pub step: Option<Step>,
}

/// The per-tensor segment hashes of a state object; `None` if it is not three
/// vectors of this model's size.
pub fn state_ref(arch: Arch, object: &[u8]) -> Option<StateRef> {
    let n = arch.n_params();
    if object.len() != 12 * n {
        return None;
    }
    let [theta, m, v] = [0, 1, 2].map(|i| &object[i * 4 * n..][..4 * n]);
    let mut at = 0;
    let tensors = arch
        .tensors()
        .into_iter()
        .map(|(name, shape)| {
            let range = at..at + 4 * shape.iter().product::<usize>();
            at = range.end;
            let hash = |x: &[u8]| hex(&sha256(&x[range.clone()]));
            TensorRef { name, shape, param: hash(theta), m: hash(m), v: hash(v) }
        })
        .collect();
    Some(StateRef { object: hex(&sha256(object)), bytes: object.len(), tensors })
}

impl Commit {
    pub fn new(arch: Arch, run: &Hash, t: u64, parent: Option<&Hash>, state: &State, step: Option<Step>) -> (Commit, Vec<u8>) {
        let object = state_bytes(state);
        let commit = Commit {
            format: COMMIT_FORMAT.into(),
            run: hex(run),
            t,
            parent: parent.map(hex),
            state: state_ref(arch, &object).expect("a state of this model"),
            opt: Powers { p1: Bits(state.p1), p2: Bits(state.p2) },
            step,
        };
        (commit, object)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = format!("{{\"format\":\"{}\",\"run\":\"{}\",\"t\":{},\"parent\":", self.format, self.run, self.t);
        match &self.parent {
            Some(p) => write!(out, "\"{p}\"").unwrap(),
            None => out.push_str("null"),
        }
        write!(out, ",\"state\":{{\"object\":\"{}\",\"bytes\":{},\"tensors\":[", self.state.object, self.state.bytes).unwrap();
        for (i, t) in self.state.tensors.iter().enumerate() {
            let comma = if i > 0 { "," } else { "" };
            let shape: Vec<String> = t.shape.iter().map(usize::to_string).collect();
            let shape = shape.join(",");
            write!(out, "{comma}{{\"name\":\"{}\",\"shape\":[{shape}],\"param\":\"{}\",\"m\":\"{}\",\"v\":\"{}\"}}", t.name, t.param, t.m, t.v)
                .unwrap();
        }
        write!(out, "]}},\"opt\":{{\"p1\":{},\"p2\":{}}},\"step\":", self.opt.p1, self.opt.p2).unwrap();
        match &self.step {
            None => out.push_str("null"),
            Some(s) => {
                write!(out, "{{\"lr\":{},\"tokens\":{},\"loss_sum\":{},\"gnorm\":{},\"kappa\":{},\"shards\":[", s.lr, s.tokens, s.loss_sum, s.gnorm, s.kappa)
                    .unwrap();
                for (i, h) in s.shards.iter().enumerate() {
                    let comma = if i > 0 { "," } else { "" };
                    write!(out, "{comma}{{\"s\":{},\"samples\":\"{}\",\"grad\":\"{}\",\"loss_sum\":{}}}", h.s, h.samples, h.grad, h.loss_sum)
                        .unwrap();
                }
                out.push_str("]}");
            }
        }
        out.push('}');
        out.into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_bytes_round_trip_and_only_canonical_bytes_do() {
        let state = State::new(Arch::Mlp.init(1));
        let step = Step {
            lr: Bits(0.01),
            tokens: 64,
            loss_sum: Bits(1.5),
            gnorm: Bits(2.0),
            kappa: Bits(0.5),
            shards: vec![ShardRef { s: 0, samples: "a".repeat(64), grad: "b".repeat(64), loss_sum: Bits(1.5) }],
        };
        let (commit, object) = Commit::new(Arch::Mlp, &[7; 32], 5, Some(&[9; 32]), &state, Some(step));
        let bytes = commit.to_bytes();
        let back: Commit = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back.to_bytes(), bytes);
        assert_eq!(back.state.tensors, state_ref(Arch::Mlp, &object).unwrap().tensors);
        assert!(serde_json::from_slice::<Commit>(&bytes).is_ok());
        let spaced = String::from_utf8(bytes).unwrap().replacen(",", ", ", 1);
        assert_ne!(serde_json::from_str::<Commit>(&spaced).unwrap().to_bytes(), spaced.into_bytes());
    }
}
