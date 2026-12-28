#!/usr/bin/env bash
# Build, lint, test, and the two greps clippy cannot express (PLAN M0).
#   ci.sh         the default run: under 6 minutes on a 14-thread laptop
#   ci.sh full    the default plus the slow suites (about 20 minutes)
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in "" | full) ;; *) echo "usage: ci.sh [full]" >&2; exit 2 ;; esac
for flag in avx2 fma; do
  if ! grep -qw "$flag" /proc/cpuinfo; then
    echo "ci: this CPU lacks $flag; x86-64 with AVX2 and FMA is required" >&2
    exit 1
  fi
done

cargo build --release
cargo clippy --release --all-targets -- -D warnings
cargo clippy --release --all-targets -p theseus-bits --features inject -- -D warnings
cargo clippy --release --all-targets -p theseus --features inject -- -D warnings
cargo test --release

# fp.rs needs one unsafe call: libc::raise(SIGKILL) (PLAN, dependency budget).
# (the CLI flag --no-lock-unsafe is a name, not a block)
if grep -rnw --include='*.rs' unsafe crates | grep -v -e '^crates/theseus-bits/src/avx2' -e '^crates/theseus/src/fp\.rs:' |
  sed 's/no-lock-unsafe//g' | grep -w unsafe; then
  echo "ci: unsafe outside crates/theseus-bits/src/avx2* and crates/theseus/src/fp.rs" >&2
  exit 1
fi
if grep -rnE --include='*.rs' '\bstd::(fs|time|env)\b|\bstd::\{[^}]*\b(fs|time|env)\b' crates/theseus-bits; then
  echo "ci: std::fs/std::time/std::env in theseus-bits" >&2
  exit 1
fi
# I2: only store.rs opens files for writing (fp.rs appends the test-only hit log).
if grep -rnE --include='*.rs' 'OpenOptions|File::create|fs::write|\.write\(true\)|\.append\(true\)' crates/theseus/src |
  grep -v -e '^crates/theseus/src/store\.rs:' -e '^crates/theseus/src/fp\.rs:'; then
  echo "ci: write-mode open outside crates/theseus/src/store.rs" >&2
  exit 1
fi
# Injected bugs never reach a default release binary (D13).
cargo build --release
if grep -a -q -i inject target/release/theseus || nm target/release/theseus | grep -q -i inject; then
  echo "ci: 'inject' in the default release binary" >&2
  exit 1
fi
# The pinned golden heads, printed: on another CPU this is the cross-machine check.
tools/heads.sh
# Checker self-test, one crash smoke (the M3 demo) and one negative control (NC-9).
python3 tools/chaos.py ci
if [ "${1:-}" != full ]; then
  echo "ci: OK (default; 'ci.sh full' runs the slow suites)"
  exit 0
fi

# Golden, matrix, checker self-test, f64 oracle, corrupt files, G9, syscall order,
# no writes outside the run directory, the M3 demo and full-disk handling.
# The enumerated crashes and negative controls are `chaos.py failpoints` and `chaos.py nc`;
# the rest of the multi-process set is `chaos.py g1|dup|targeted|campaign|cost`.
python3 tools/chaos.py quick
# Snapshot cadence, dual execution and head repair, each with its negative control.
# The long run is `chaos.py --snapshot-every 8 --dual-exec campaign --runs 100`.
python3 tools/chaos.py features
# GPT ops: O3 against NumPy f64, then the causal-mask negative control (PLAN M5).
python3 tools/oracle_gpt.py
python3 tools/oracle_gpt.py nc
# Power loss: the enumerator's self-test and steps {0, 1}; `power.py all` is the M4 set.
python3 tools/power.py quick
# GPT (PLAN M5): a 10-step golden reproduced by workers, check.py and O3; the grid
# and the campaign are `chaos.py --model gpt g1|campaign`.
python3 tools/chaos.py --model gpt smoke
echo "ci: OK (full)"
