#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
cd "$(dirname "$0")"
export RUSTUP_TOOLCHAIN=1.99.1
verus="$(command -v verus || true)"
if [[ -z "$verus" ]]; then
    echo 'Add the Verus release directory to PATH first.' >&2
    exit 1
fi
verus_root="$(dirname "$(realpath "$verus")")"
mkdir -p target
"$verus" --version
"$verus" batch.rs --crate-type=rlib --crate-name=verified_batch \
    --triggers-mode silent --compile -O -o target/libverified_batch.rlib
VERIFIED_CORE_SHA256="$(sha256sum batch.rs | cut -d' ' -f1)"
export VERIFIED_CORE_SHA256
CARGO_ENCODED_RUSTFLAGS="$(printf '%s\037%s\037%s\037%s' --extern \
    "verified_batch=$PWD/target/libverified_batch.rlib" -L "dependency=$verus_root")"
export CARGO_ENCODED_RUSTFLAGS
maturin build --release --locked --out target/wheels --compatibility linux
