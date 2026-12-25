#!/usr/bin/env bash
# Build, lint, test, and the two greps clippy cannot express (PLAN M0).
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build --release
cargo clippy --release --all-targets -- -D warnings
cargo clippy --release --all-targets -p theseus-bits --features inject -- -D warnings
cargo clippy --release --all-targets -p theseus --features inject -- -D warnings
cargo test --release

# fp.rs needs one unsafe call: libc::raise(SIGKILL) (PLAN, dependency budget).
if grep -rnw --include='*.rs' unsafe crates | grep -v -e '^crates/theseus-bits/src/avx2' -e '^crates/theseus/src/fp\.rs:'; then
  echo "ci: unsafe outside crates/theseus-bits/src/avx2* and crates/theseus/src/fp.rs" >&2
  exit 1
fi
if grep -rnE --include='*.rs' '\bstd::(fs|time|env)\b|\bstd::\{[^}]*\b(fs|time|env)\b' crates/theseus-bits; then
  echo "ci: std::fs/std::time/std::env in theseus-bits" >&2
  exit 1
fi
# M2: golden, matrix, checker self-test, f64 oracle, corrupt files, G9, syscall order.
# The enumerated crashes and negative controls are `chaos.py failpoints` and `chaos.py nc`.
python3 tools/chaos.py quick
echo "ci: OK"
