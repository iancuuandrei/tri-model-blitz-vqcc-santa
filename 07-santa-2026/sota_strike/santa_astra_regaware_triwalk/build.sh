#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD"
d=../../../00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/triwalk
g++ -std=c++20 -O3 -march=native -pipe -I"$d" "$1.cpp" -o "$1.new"
mv -f -- "$1.new" "$1"
