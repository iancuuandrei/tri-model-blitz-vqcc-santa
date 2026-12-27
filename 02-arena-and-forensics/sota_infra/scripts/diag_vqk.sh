#!/usr/bin/env bash
ps -eo pid,pcpu,etime,stat,comm,args | grep -E "cmake|clang|make|build_vqk" | grep -v grep || true
echo "--- build dir ---"
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/build/clang-release 2>&1 || true
echo "--- gen count ---"
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/gen/*/*.cc 2>/dev/null | wc -l
echo "--- kit count ---"
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/kit/*.cc 2>/dev/null | wc -l
