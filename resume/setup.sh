#!/usr/bin/env bash
# Builds the hash-pinned environments under resume/.venvs. Needs uv and Python 3.12.
#   resume/setup.sh                   all releases, and the Theseus binary
#   resume/setup.sh hf titan          only these
#   resume/setup.sh accelerate-dev    a release environment, then the pinned development commit on top
set -euo pipefail
cd "$(dirname "$0")"
if [ $# -eq 0 ]; then
  set -- torchdata accelerate lightning hf titan
  (cd .. && cargo build --release) # the Theseus row runs the binary of this repo
fi
for env in "$@"; do
  base=${env%-dev}
  uv venv -q --allow-existing --python 3.12 ".venvs/$env"
  VIRTUAL_ENV="$PWD/.venvs/$env" uv pip install -q --torch-backend=cpu --require-hashes -r "adapters/$base.txt"
  if [ "$env" != "$base" ]; then
    VIRTUAL_ENV="$PWD/.venvs/$env" uv pip install -q --no-deps -r "adapters/$env.txt"
  fi
  echo "$env ready"
done
