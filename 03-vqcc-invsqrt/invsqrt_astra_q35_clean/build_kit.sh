#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Local test dependency only. Never pack the compiler's output with the circuit.
set -euo pipefail
cd "$(dirname "$0")"
PROJ="$(cd ../.. && pwd)"
REFS="${VQCC_REFS:-$PROJ/../00-alphaevolve-arena/research/sota_repos}"
J="$REFS/jakedamico-vqcc"
K="${KICKMIX_SRC:-$PROJ/third_party/Qualtran/kickmix}"
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp/cache"
mkdir -p analysis/bin tmp
mapfile -t lib < <(find "$K/src" -name '*.cc' | grep -vE '\.(test|perf|pybind)\.cc$|/main\.cc$' | sort)
test "${#lib[@]}" -gt 0
cpu=$(python3 -BS -c 'import os;print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" clang++ -std=c++20 -O3 -march=native -fno-strict-aliasing -pthread -I"$J" -isystem "$K/src" \
  "$J/tools/vqk.cc" "$J"/kit/*.cc "${lib[@]}" -o analysis/bin/vqk
