#!/usr/bin/env bash
# Preserve the original entry point while sharing the SimReg preset.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/train_simreg_350m.sh" "$@"
