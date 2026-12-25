//! Canonical JSON for genesis and commit records (SPEC 6.2-6.3), the config
//! file, the dataset and the state object. serde parses; bytes are written by
//! hand, and a record is canonical iff re-serializing it gives the same bytes.

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use theseus_bits::data::{philox4x32, DataSpec};
use theseus_bits::model::{init_params, tensors, D_HIDDEN, D_IN, D_OUT, N_PARAMS, TENSORS};
use theseus_bits::optim::{AdamW, State};

use crate::error::{Error, Result};
use crate::{f32_bytes, f32_from_bytes, hex, sha256, Hash};

pub const GENESIS_FORMAT: &str = "theseus.genesis/1";
pub const COMMIT_FORMAT: &str = "theseus.commit/1";
pub const SPEC: &str = "theseus-spec/1";
pub const RECORD_BYTES: usize = D_IN * 4 + 4;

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
#[serde(deny_unknown_fields)]
pub struct Model {
    pub kind: String,
    pub d_in: usize,
    pub d_hidden: usize,
    pub d_out: usize,
    pub act: String,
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
            "{{\"format\":\"{}\",\"spec\":\"{}\",\"model\":{{\"kind\":\"{}\",\"d_in\":{},\"d_hidden\":{},\"d_out\":{},\"act\":\"{}\"}},\
\"opt\":{{\"lr\":{},\"beta1\":{},\"beta2\":{},\"c1\":{},\"c2\":{},\"eps\":{},\"wd\":{},\"clip\":{},\"warmup\":{}}},\
\"steps\":{},\"batch\":{},\"shards\":{},\"seed\":\"{}\",\
\"data\":{{\"sha256\":\"{}\",\"records\":{},\"record_bytes\":{},\"tokens_per_sample\":{}}},\"init\":\"{}\",\"parent\":null}}",
            self.format, self.spec, m.kind, m.d_in, m.d_hidden, m.d_out, m.act,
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
    pub x: Vec<f32>,
    pub y: Vec<u32>,
    pub sha256: String,
}

impl Dataset {
    pub fn load(path: &Path) -> Result<Dataset> {
        let bytes = crate::store::read(path).map_err(|e| Error::Refused(format!("dataset: {e}")))?;
        if bytes.is_empty() || bytes.len() % RECORD_BYTES != 0 {
            return Err(Error::Refused(format!("dataset length {} is not a multiple of {RECORD_BYTES}", bytes.len())));
        }
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for record in bytes.chunks(RECORD_BYTES) {
            x.extend(f32_from_bytes(&record[..D_IN * 4]));
            let label = u32::from_le_bytes(record[D_IN * 4..].try_into().expect("4 bytes"));
            if label as usize >= D_OUT {
                return Err(Error::Refused(format!("dataset label {label} is out of range")));
            }
            y.push(label);
        }
        Ok(Dataset { x, y, sha256: hex(&sha256(&bytes)) })
    }

    /// The samples `ids`, in that order.
    pub fn batch(&self, ids: &[u64]) -> (Vec<f32>, Vec<u32>) {
        let x = ids.iter().flat_map(|&i| &self.x[i as usize * D_IN..][..D_IN]).copied().collect();
        (x, ids.iter().map(|&i| self.y[i as usize]).collect())
    }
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

/// R as configured, plus the S0 object it names.
pub fn build_genesis(config: &Path, data: &Dataset) -> Result<(Genesis, Vec<u8>)> {
    let refuse = |m: String| Error::Refused(format!("config: {m}"));
    let text = crate::store::read(config).map_err(|e| refuse(e.to_string()))?;
    let c: Config = serde_json::from_slice(&text).map_err(|e| refuse(e.to_string()))?;
    let num = |v: &RawValue| match v.get().parse::<f32>() {
        Ok(f) if f.is_finite() => Ok(Bits(f)),
        _ => Err(refuse(format!("{} is not a finite number", v.get()))),
    };
    let o = &c.opt;
    let (beta1, beta2) = (num(&o.beta1)?, num(&o.beta2)?);
    let records = data.y.len() as u64;

    let mlp = Model { kind: "mlp".into(), d_in: D_IN, d_hidden: D_HIDDEN, d_out: D_OUT, act: "tanh".into() };
    if c.model != mlp {
        return Err(refuse(format!("only the {D_IN}-{D_HIDDEN}-{D_OUT} tanh mlp is implemented")));
    }
    if !(1..=4096).contains(&c.shards) || c.batch == 0 || !c.batch.is_multiple_of(c.shards) || c.batch >= 1 << 24 {
        return Err(refuse("need 1 <= shards <= 4096, shards | batch and batch < 2^24".into()));
    }
    if c.opt.warmup > c.steps || (c.steps as u64 * c.batch) / records >= 1 << 32 {
        return Err(refuse("need warmup <= steps and fewer than 2^32 epochs".into()));
    }

    let state0 = state_bytes(&State::new(init_params(c.seed)));
    let genesis = Genesis {
        format: GENESIS_FORMAT.into(),
        spec: SPEC.into(),
        model: mlp,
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
        data: Data { sha256: data.sha256.clone(), records, record_bytes: RECORD_BYTES as u64, tokens_per_sample: 1 },
        init: hex(&sha256(&state0)),
        parent: None,
    };
    Ok((genesis, state0))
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

/// The per-tensor segment hashes of a state object.
pub fn state_ref(object: &[u8]) -> StateRef {
    let flat = f32_from_bytes(object);
    assert_eq!(flat.len(), 3 * N_PARAMS);
    let [theta, m, v] = [0, 1, 2].map(|i| tensors(&flat[i * N_PARAMS..][..N_PARAMS]));
    let shapes = [vec![D_IN, D_HIDDEN], vec![D_HIDDEN], vec![D_HIDDEN, D_OUT], vec![D_OUT]];
    let hash = |x: &[f32]| hex(&sha256(&f32_bytes(x)));
    let tensors = shapes
        .into_iter()
        .enumerate()
        .map(|(i, shape)| TensorRef { name: TENSORS[i].0.into(), shape, param: hash(theta[i]), m: hash(m[i]), v: hash(v[i]) })
        .collect();
    StateRef { object: hex(&sha256(object)), bytes: object.len(), tensors }
}

impl Commit {
    pub fn new(run: &Hash, t: u64, parent: Option<&Hash>, state: &State, step: Option<Step>) -> (Commit, Vec<u8>) {
        let object = state_bytes(state);
        let commit = Commit {
            format: COMMIT_FORMAT.into(),
            run: hex(run),
            t,
            parent: parent.map(hex),
            state: state_ref(&object),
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
        let state = State::new(init_params(1));
        let step = Step {
            lr: Bits(0.01),
            tokens: 64,
            loss_sum: Bits(1.5),
            gnorm: Bits(2.0),
            kappa: Bits(0.5),
            shards: vec![ShardRef { s: 0, samples: "a".repeat(64), grad: "b".repeat(64), loss_sum: Bits(1.5) }],
        };
        let (commit, object) = Commit::new(&[7; 32], 5, Some(&[9; 32]), &state, Some(step));
        let bytes = commit.to_bytes();
        let back: Commit = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back.to_bytes(), bytes);
        assert_eq!(back.state.tensors, state_ref(&object).tensors);
        assert!(serde_json::from_slice::<Commit>(&bytes).is_ok());
        let spaced = String::from_utf8(bytes).unwrap().replacen(",", ", ", 1);
        assert_ne!(serde_json::from_str::<Commit>(&spaced).unwrap().to_bytes(), spaced.into_bytes());
    }
}
