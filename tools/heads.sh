#!/usr/bin/env bash
# Runs the two pinned configurations and prints their head hashes.
#   heads.sh [BINARY]        exit 1 unless both equal the pinned golden heads
set -euo pipefail
cd "$(dirname "$0")/.."
bin=${1:-target/release/theseus}
work=$(mktemp -d "$PWD/target/heads.XXXXXX")
trap 'rm -rf "$work"' EXIT
"$bin" gen-data "$work/data.bin" --records 4000 --seed 7 >/dev/null
rc=0
check() { # name config data pinned
  "$bin" init "$work/$1" --config "$2" --data "$3" >/dev/null
  "$bin" run "$work/$1" --config "$2" --data "$3" --inprocess >/dev/null
  head=$("$bin" status "$work/$1" | sed -n 's/.*hash=\([0-9a-f]*\).*/\1/p')
  if [ "$head" = "$4" ]; then echo "golden head $1: $head OK"; else echo "golden head $1: $head, want $4"; rc=1; fi
}
check mlp tools/slice.json "$work/data.bin" a83755787a7409f8f7b5edf9dc8cedd3e7d3f06307e4954759c4427a55ad7cdf
check gpt tools/gpt.json tools/gpt_corpus.bin 9935e521306793951160cf8fc5fbe3877180b34b92e016b0b9810f43c4f181fc
exit $rc
