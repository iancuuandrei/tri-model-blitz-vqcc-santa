"""Fast native-Windows qhdl_census + linear-time retain/measure-out/copy/hops MBU audit on qv2_m4_baseline.kmb."""
import bisect
import collections
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
OUT = PROJ / r"sota_strike\dqi_neon_infotheory_adaptive"
TOOLS = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")
KMB = OUT / r"baseline\qv2_m4_baseline.kmb"

sys.path.insert(0, str(TOOLS))

import numpy as np
import qhdl_kmb as K
import qhdl_census as CEN
import qhdl_retain as RT

report = {"kmb": str(KMB)}
t0 = time.time()

print("=== 1. qhdl_census (proof='local', sampled=0) ===", flush=True)
ts = time.time()
cen = CEN.census(str(KMB), proof="local", sampled=0)
cen_sum = {k_: v for k_, v in cen.items() if k_ != "sites"}
sites = cen.get("sites", [])
saving_by_kind = Counter()
count_by_kind = Counter()
for s in sites:
    key = f"{s.get('kind')}|{s.get('zero')}|{s.get('best')}|n={len(s.get('controls', []))}|cond={s.get('conditional', False)}"
    saving_by_kind[key] += s.get("saving", 0)
    count_by_kind[key] += 1
print(f"  census ({time.time() - ts:.1f}s) summary: {json.dumps(cen_sum)}", flush=True)
print(f"  sites={len(sites)}, top saving_by_kind={saving_by_kind.most_common(15)}", flush=True)
print(f"  count_by_kind={count_by_kind.most_common(15)}", flush=True)
report["census_summary"] = cen_sum
report["census_total_sites"] = len(sites)
report["census_saving_by_kind"] = dict(saving_by_kind.most_common(30))
report["census_count_by_kind"] = dict(count_by_kind.most_common(30))
report["census_top_sites"] = sorted(sites, key=lambda s: -s.get("saving", 0))[:30]

print("=== 2. Fast O(N) whole-circuit Zobrist retain / measure-out / copy / hops scan ===", flush=True)
ts = time.time()
k = K.read(str(KMB))
nq = int(k.num_qubits)
n_ops = int(len(k.op_types))
rng = random.Random(20261112)
ONE = 1 << 64
LOW = ONE - 1
rnd = lambda: rng.getrandbits(64) | 1
h = [rnd() for _ in range(nq)]
# Track product membership using small sets instead of 333k-bit integers -> O(1) per op!
p_sets = [set() for _ in range(nq)]
holders_map = collections.defaultdict(set)  # prod_id -> set of wires currently containing prod_id
keys = {}  # (x0, y0) -> (prod_id, zob)
zobs = []
occ = collections.defaultdict(list)  # prod_id -> [(op, a, b, t)]
idle = collections.defaultdict(list)
zs = {}  # wire -> op after which it is |0> and untouched (top-level)
depth = 0
written = []
block_start = [0]
cnt = Counter()
mo_pure = 0
mo_mixed = 0
copy_pure = 0
copy_mixed = 0
recompute_cnt = 0

CX, CCX, CSWAP, SWAP, X, R, HMR, CZ, CCZ, Z_, ZPOW = 0x21, 0x31, 0x32, 0x22, 0x11, 0x12, 0x50, 0x20, 0x30, 0x10, 0x13
PUSH, POP = 0x81, 0x01

def clear_wire_prods(w):
    if p_sets[w]:
        for pid in p_sets[w]:
            holders_map[pid].discard(w)
        p_sets[w].clear()

def xor_wire_prods(src, dst):
    ps = p_sets[src]
    if not ps:
        return
    pd = p_sets[dst]
    for pid in ps:
        if pid in pd:
            pd.remove(pid)
            holders_map[pid].discard(dst)
        else:
            pd.add(pid)
            holders_map[pid].add(dst)

def touch(w, op_idx):
    z = zs.pop(w, None)
    if z is not None:
        ins = (op_idx - 1) if depth == 0 else (block_start[0] - 1)
        if ins >= z:
            idle[w].append((z, op_idx, ins))

def settle(w, op_idx):
    if depth == 0 and h[w] == 0 and w >= 840:
        zs[w] = op_idx
    if written:
        written[-1].add(w)

# Initialize scratch wires 840..888 to |0>
for w in range(840, nq):
    h[w] = 0
    zs[w] = -1

for op, t, qv in RT.ops_stream(k, 0, n_ops):
    if t == PUSH:
        if depth == 0:
            block_start[0] = op
        depth += 1
        written.append(set())
        continue
    if t == POP:
        if depth:
            depth -= 1
            ws = written.pop()
            for w in ws:
                h[w] = rnd()
                clear_wire_prods(w)
                zs.pop(w, None)
            if written:
                written[-1] |= ws
        continue
    base = t & 0x7F
    cond = bool(t & 0x80)
    if qv is None:
        continue
    cls = t & 0x30
    if cls == 0x20 and base == CX and not cond:
        a, b = qv
        if a in zs:
            touch(a, op)
            zs[a] = op
        if b in zs:
            touch(b, op)
        h[b] ^= h[a]
        xor_wire_prods(a, b)
        if depth == 0:
            if h[b] == 0 and b >= 840:
                zs[b] = op
        else:
            written[-1].add(b)
        continue
    # General op
    qs = (qv,) if cls == 0x10 else qv
    zero_before = {w: (w in zs) for w in qs}
    for w in qs:
        touch(w, op)
    if base in (Z_, CZ, CCZ, ZPOW):
        if not cond and depth == 0:
            for w in qs:
                if zero_before[w]:
                    zs[w] = op
        continue
    if cond:
        tgts = (qs[-1],) if base in (X, CX, CCX, HMR, R) else qs if base == SWAP else qs[1:]
        for w in tgts:
            h[w] = rnd()
            clear_wire_prods(w)
            if written:
                written[-1].add(w)
        for w in qs:
            if zero_before[w] and h[w] == 0 and depth == 0 and w >= 840:
                zs[w] = op
        continue
    if base == X:
        w = qs[0]
        h[w] ^= ONE
        settle(w, op)
    elif base == SWAP:
        a, b = qs
        h[a], h[b] = h[b], h[a]
        pa, pb_ = p_sets[a], p_sets[b]
        for pid in pa:
            holders_map[pid].discard(a)
        for pid in pb_:
            holders_map[pid].discard(b)
        p_sets[a], p_sets[b] = pb_, pa
        for pid in p_sets[a]:
            holders_map[pid].add(a)
        for pid in p_sets[b]:
            holders_map[pid].add(b)
        settle(a, op)
        settle(b, op)
    elif base in (R, HMR):
        w = qs[0]
        h[w] = 0
        clear_wire_prods(w)
        settle(w, op)
    elif base == CCX:
        a, b, tgt = qs
        ha, hb = h[a], h[b]
        x0, y0 = ha & LOW, hb & LOW
        if x0 == 0 or y0 == 0 or x0 == y0:
            cnt["ccx_linear"] += 1
            p_val = (x0 if x0 == y0 else 0) ^ (y0 if (ha >> 64) else 0) ^ (x0 if (hb >> 64) else 0) ^ (ONE if ((ha >> 64) and (hb >> 64)) else 0)
            h[tgt] ^= p_val
        else:
            kk = (x0, y0) if x0 < y0 else (y0, x0)
            rec = keys.get(kk)
            if rec is None:
                pid = len(zobs)
                z = rnd()
                zobs.append(z)
                keys[kk] = (pid, z)
                cnt["first"] += 1
                p_sets[tgt].add(pid)
                holders_map[pid].add(tgt)
            else:
                pid, z = rec
                if pid in p_sets[tgt]:
                    cnt["off"] += 1
                    if h[tgt] == z:
                        mo_pure += 1
                    else:
                        mo_mixed += 1
                    p_sets[tgt].remove(pid)
                    holders_map[pid].discard(tgt)
                elif holders_map[pid]:
                    cnt["copy"] += 1
                    if any(h[w] == z for w in holders_map[pid]):
                        copy_pure += 1
                    else:
                        copy_mixed += 1
                    p_sets[tgt].add(pid)
                    holders_map[pid].add(tgt)
                else:
                    cnt["recompute"] += 1
                    recompute_cnt += 1
                    p_sets[tgt].add(pid)
                    holders_map[pid].add(tgt)
            p_val = z ^ (y0 if (ha >> 64) else 0) ^ (x0 if (hb >> 64) else 0) ^ (ONE if ((ha >> 64) and (hb >> 64)) else 0)
            if depth == 0:
                occ[pid].append((op, a, b, tgt))
            h[tgt] ^= p_val
        settle(tgt, op)
        settle(a, op)
        settle(b, op)
    elif base == CSWAP:
        c, a, b = qs
        cnt["cswap"] += 1
        ha, hb = h[c], h[a] ^ h[b]
        x0, y0 = ha & LOW, hb & LOW
        if x0 and y0 and x0 != y0:
            kk = (x0, y0) if x0 < y0 else (y0, x0)
            rec = keys.get(kk)
            if rec is None:
                pid = len(zobs)
                z = rnd()
                zobs.append(z)
                keys[kk] = (pid, z)
            else:
                pid, z = rec
            p_val = z ^ (y0 if (ha >> 64) else 0) ^ (x0 if (hb >> 64) else 0) ^ (ONE if ((ha >> 64) and (hb >> 64)) else 0)
            h[a] ^= p_val
            h[b] ^= p_val
            for w in (a, b):
                if pid in p_sets[w]:
                    p_sets[w].remove(pid); holders_map[pid].discard(w)
                else:
                    p_sets[w].add(pid); holders_map[pid].add(w)
        else:
            p_val = (x0 if x0 == y0 else 0) ^ (y0 if (ha >> 64) else 0) ^ (x0 if (hb >> 64) else 0) ^ (ONE if ((ha >> 64) and (hb >> 64)) else 0)
            h[a] ^= p_val
            h[b] ^= p_val
        for w in qs:
            settle(w, op)

for w, z in zs.items():
    if n_ops - 1 >= z:
        idle[w].append((z, n_ops, n_ops - 1))

dup_pairs = sum(len(v) - 1 for v in occ.values() if len(v) > 1)
print(f"  O(N) Zobrist scan done in {time.time() - ts:.1f}s!", flush=True)
print(f"  counts={dict(cnt)}", flush=True)
print(f"  measure-out: pure={mo_pure}, mixed={mo_mixed} | copy: pure={copy_pure}, mixed={copy_mixed} | recompute={recompute_cnt} | top-level dup_pairs={dup_pairs}", flush=True)

# Now test retain.plan with max_hops = 0, 1, 2, 4 AND extra = 0, 1, 2 qubits!
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\acceleratorer-vqcc\src\dqi\qv2_m4\kit\repo\tools\dqi_public_cut18\notebook")
import retain as RET

idle_str = {f"q{w}": ws for w, ws in idle.items()}
occ_str = {pid: [(op, f"q{a}", f"q{b}", f"q{t}") for (op, a, b, t) in lst] for pid, lst in occ.items() if len(lst) > 1}
hops_sweep = {}
for mh in (0, 1, 2, 4, 8):
    _, _, st = RET.plan(occ_str, idle_str, first_new_bit=k.num_bits + 10, n_lines=n_ops, extra=[], max_hops=mh)
    hops_sweep[f"hops_{mh}_extra_0"] = st
    print(f"  retain(max_hops={mh}, extra=0): {json.dumps(st)}", flush=True)
for ex in (1, 2, 4):
    _, _, st = RET.plan(occ_str, idle_str, first_new_bit=k.num_bits + 10, n_lines=n_ops, extra=[f"q{889+i}" for i in range(ex)], max_hops=2)
    hops_sweep[f"hops_2_extra_{ex}"] = st
    print(f"  retain(max_hops=2, extra={ex}): {json.dumps(st)}", flush=True)

report["zobrist_mbu"] = {
    "counts": dict(cnt),
    "mo_pure": mo_pure,
    "mo_mixed": mo_mixed,
    "copy_pure": copy_pure,
    "copy_mixed": copy_mixed,
    "recompute": recompute_cnt,
    "top_level_dup_pairs": dup_pairs,
    "hops_sweep": hops_sweep,
}

out_json = OUT / r"experiments\win_census_audit.json"
out_json.write_text(json.dumps(report, indent=2, default=str) + "\n")
print(f"ALL DONE in {time.time() - t0:.1f}s -> {out_json}", flush=True)
