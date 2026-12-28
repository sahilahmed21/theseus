//! The `theseus` command (ARCHITECTURE 4.1).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use theseus::coordinator::{self, Options};
use theseus::error::{Error, Result};
use theseus::{format, fp, hex, store, worker};
use theseus_bits::Kernel;

const USAGE: &str = "usage:
  theseus gen-data <out> --records N --seed S
  theseus gen-data <out> --text <file,file,...> [--ctx 128]   (byte corpus for gpt)
  theseus init <run> --config cfg.json --data <file>
  theseus run <run> --config cfg.json --data <file> [--workers N | --inprocess] [--kernel scalar|avx2] [--threads n] [--keep-all-objects]
              [--snapshot-every k] [--dual-exec]
  theseus repair <run> --config cfg.json --data <file> [--snapshot-every k]
  theseus worker <run> --data <file> [--kernel scalar|avx2] [--threads n]   (internal)
  theseus status <run>
  theseus trace <run> --data <file> --t T --shard s [--kernel scalar|avx2] [--threads n] [--dump <file>] [--dump-state <file>]";

struct Args(BTreeMap<String, String>);

impl Args {
    fn take(&mut self, name: &str) -> Result<String> {
        self.0.remove(name).ok_or_else(|| Error::Other(format!("missing --{name}\n{USAGE}")))
    }

    fn number<T: std::str::FromStr>(&mut self, name: &str, default: Option<T>) -> Result<T> {
        match (self.take(name), default) {
            (Ok(v), _) => v.parse().map_err(|_| Error::Other(format!("--{name}: bad number {v}"))),
            (Err(_), Some(d)) => Ok(d),
            (Err(e), None) => Err(e),
        }
    }

    fn cadence(&mut self) -> Result<u64> {
        match self.number("snapshot-every", Some(1))? {
            0 => Err(Error::Other("--snapshot-every must be at least 1".into())),
            k => Ok(k),
        }
    }

    fn kernel(&mut self) -> Result<Kernel> {
        match self.take("kernel").as_deref() {
            Ok("scalar") => Ok(Kernel::Scalar),
            Ok("avx2") | Err(_) => Ok(Kernel::Avx2),
            Ok(k) => Err(Error::Other(format!("unknown kernel {k}"))),
        }
    }
}

fn defaults(kernel: Kernel, threads: usize) -> Options {
    Options { kernel, threads, keep_all_objects: false, workers: None, unsafe_lock: false, snapshot_every: 1, dual_exec: false }
}

fn command() -> Result<()> {
    let mut argv = std::env::args().skip(1);
    let (Some(command), Some(path)) = (argv.next(), argv.next()) else {
        return Err(Error::Other(USAGE.into()));
    };
    let path = PathBuf::from(path);
    let mut args = Args(BTreeMap::new());
    while let Some(flag) = argv.next() {
        let name = flag.strip_prefix("--").ok_or_else(|| Error::Other(USAGE.into()))?.to_owned();
        let value = match name.as_str() {
            "inprocess" | "keep-all-objects" | "dual-exec" => String::new(),
            "no-lock-unsafe" if cfg!(feature = "inject-lock") => String::new(),
            _ => argv.next().ok_or_else(|| Error::Other(USAGE.into()))?,
        };
        args.0.insert(name, value);
    }
    let unknown = |args: &Args| match args.0.keys().next() {
        Some(k) => Err(Error::Other(format!("unknown flag --{k}\n{USAGE}"))),
        None => Ok(()),
    };

    match command.as_str() {
        "gen-data" => {
            let bytes = match args.0.remove("text") {
                Some(files) => {
                    let ctx = args.number("ctx", Some(128))?;
                    unknown(&args)?;
                    format::gen_corpus(&files.split(',').collect::<Vec<_>>(), ctx)?
                }
                None => {
                    let (records, seed) = (args.number("records", None)?, args.number("seed", None)?);
                    unknown(&args)?;
                    format::gen_data(records, seed)
                }
            };
            store::write_output(&path, &bytes)?;
        }
        "init" => {
            let (config, data) = (args.take("config")?, args.take("data")?);
            unknown(&args)?;
            fp::set_role("init");
            let run_id = coordinator::init(&path, config.as_ref(), data.as_ref())?;
            println!("run_id={}", hex(&run_id));
        }
        "run" => {
            let (config, data) = (args.take("config")?, args.take("data")?);
            let workers = match args.0.remove("inprocess") {
                Some(_) => None,
                None => Some(args.number("workers", Some(4))?),
            };
            if workers.is_some_and(|w| !(1..=64).contains(&w)) {
                return Err(Error::Other("--workers must be 1..=64".into()));
            }
            let options = Options {
                kernel: args.kernel()?,
                threads: args.number("threads", Some(1))?,
                keep_all_objects: args.0.remove("keep-all-objects").is_some(),
                workers,
                unsafe_lock: args.0.remove("no-lock-unsafe").is_some(),
                snapshot_every: args.cadence()?,
                dual_exec: args.0.remove("dual-exec").is_some(),
            };
            unknown(&args)?;
            fp::set_role("coordinator");
            let head = coordinator::run(&path, config.as_ref(), data.as_ref(), options)?;
            println!("head={}", hex(&head));
        }
        "repair" => {
            let (config, data) = (args.take("config")?, args.take("data")?);
            let options = Options { snapshot_every: args.cadence()?, ..defaults(Kernel::Avx2, 1) };
            unknown(&args)?;
            fp::set_role("coordinator");
            match coordinator::repair(&path, config.as_ref(), data.as_ref(), options)?.as_slice() {
                [] => println!("nothing to repair"),
                t => println!("repaired t={t:?}"),
            }
        }
        "worker" => {
            let data = args.take("data")?;
            let (kernel, threads) = (args.kernel()?, args.number("threads", Some(1))?);
            unknown(&args)?;
            fp::set_role("worker");
            worker::run(&path, data.as_ref(), kernel, threads)?;
        }
        "status" => {
            unknown(&args)?;
            println!("{}", coordinator::status(&path)?);
        }
        "trace" => {
            let data = args.take("data")?;
            let (t, s) = (args.number("t", None)?, args.number("shard", None)?);
            let (kernel, threads) = (args.kernel()?, args.number("threads", Some(1))?);
            let dump = args.0.remove("dump").map(PathBuf::from);
            let state = args.0.remove("dump-state").map(PathBuf::from);
            unknown(&args)?;
            coordinator::trace(&path, data.as_ref(), (t, s), defaults(kernel, threads), dump.as_deref(), state.as_deref())?;
        }
        _ => return Err(Error::Other(USAGE.into())),
    }
    Ok(())
}

fn main() -> ExitCode {
    theseus_bits::assert_mxcsr();
    match command() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("theseus: {e}");
            ExitCode::from(e.code())
        }
    }
}
