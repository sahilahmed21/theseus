#!/usr/bin/env bash
# Build, lint, test, and the two greps clippy cannot express (PLAN M0).
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build --release
cargo clippy --release --all-targets -- -D warnings
cargo clippy --release --all-targets -p theseus-bits --features inject -- -D warnings
cargo test --release

if grep -rnw --include='*.rs' unsafe crates | grep -v '^crates/theseus-bits/src/avx2'; then
  echo "ci: unsafe outside crates/theseus-bits/src/avx2*" >&2
  exit 1
fi
if grep -rnE --include='*.rs' '\bstd::(fs|time|env)\b|\bstd::\{[^}]*\b(fs|time|env)\b' crates/theseus-bits; then
  echo "ci: std::fs/std::time/std::env in theseus-bits" >&2
  exit 1
fi
echo "ci: OK"
