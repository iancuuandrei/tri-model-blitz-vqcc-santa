# SPDX-License-Identifier: Apache-2.0
"""Fast (~10s) exact per-stage Toffoli & peak-qubit analyzer for /tmp/neon_q890_run/profile_out/quantum_core_tagged.kmb."""
import collections, json, sys, time
from pathlib import Path
import numpy as np

t0 = time.time()
FAST_TMP = Path("/tmp/neon_q890_run")
ROOT_WS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
sys.path.insert(0, str(FAST_TMP / "qhdl_scripts"))
import qhdl_kmb as K
import qhdl_lifetime_allocator as A

kmb_path = FAST_TMP / "profile_out/quantum_core_tagged.kmb"
k = K.read(str(kmb_path))
t = np.asarray(k.op_types)
print(f"[{time.time()-t0:.1f}s] Loaded {kmb_path}: Q={k.num_qubits}, ops={len(t)}", flush=True)

TOFF_MASK = np.isin(t, [0x30, 0x31, 0x32, 0xB0, 0xB1, 0xB2])
total_tof = int(TOFF_MASK.sum())
tof_cumsum = np.concatenate([[0], np.cumsum(TOFF_MASK, dtype=np.int64)])

tag_ops = np.flatnonzero(t == K.INFO_TAG)
tags = k.info_tags()
print(f"[{time.time()-t0:.1f}s] Found {len(tag_ops)} INFO_TAGs, total_tof={total_tof}", flush=True)

# Exact live profile via qhdl_lifetime_allocator
is_reset, _ = A.reset_ops(k)
ops_ref, qs_ref, order_ref, _ = A.references(k)
iv = A.build_intervals(k, ops_ref, qs_ref, order_ref, is_reset)
regs = A.register_qubits(k)
prof = A.live_profile(iv, len(t), regs)
peak = int(prof.max())
print(f"[{time.time()-t0:.1f}s] Computed live profile: peak={peak}", flush=True)

# Walk tag stack carefully (handle any unmatched tags gracefully!)
stack = []
excl_tof = collections.Counter()
incl_tof = collections.Counter()
max_live = collections.Counter()
min_live_enter = {}
enter_live_hist = collections.defaultdict(collections.Counter)
calls = collections.Counter()
prev_op = 0

paths_at_seg = []
seg_starts = [0]
cur_path = "(top)"
paths_at_seg.append(cur_path)

for op_idx, txt in zip(tag_ops.tolist(), tags):
    dt = int(tof_cumsum[op_idx] - tof_cumsum[prev_op])
    ml = int(prof[prev_op:op_idx].max()) if op_idx > prev_op else 0
    if stack:
        excl_tof[stack[-1]] += dt
        for name in set(stack):
            incl_tof[name] += dt
            if ml > max_live[name]:
                max_live[name] = ml
    else:
        excl_tof["(top)"] += dt
    prev_op = op_idx
    kind, _, name = txt.partition(":")
    if kind == "@enter":
        calls[name] += 1
        lv = int(prof[op_idx]) if op_idx < len(prof) else 0
        enter_live_hist[name][lv] += 1
        stack.append(name)
    elif kind == "@exit":
        if stack and stack[-1] == name:
            stack.pop()
        elif name in stack:
            while stack and stack[-1] != name:
                stack.pop()
            if stack:
                stack.pop()
    seg_starts.append(op_idx)
    paths_at_seg.append("/".join(stack) or "(top)")

# Tail after last tag
dt = int(tof_cumsum[len(t)] - tof_cumsum[prev_op])
if dt:
    excl_tof["(top)"] += dt

print("\n=== EXACT STAGE-BY-STAGE TOFFOLI & PEAK-QUBIT PROFILE ===")
print(f"{'Stage':28s} | {'Calls':>6s} | {'Incl Tof':>10s} | {'Excl Tof':>10s} | {'Peak Q':>6s} | {'Entry Live (min..max)'}")
print("-" * 102)
for name in sorted(incl_tof, key=lambda x: -incl_tof[x]):
    h = enter_live_hist[name]
    rng = f"{min(h)}..{max(h)}" if h else "-"
    print(f"{name:28s} | {calls[name]:6d} | {incl_tof[name]:10d} | {excl_tof[name]:10d} | {max_live[name]:6d} | {rng}")
print(f"{'(top/untagged)':28s} | {'-':>6s} | {excl_tof['(top)']:10d} | {excl_tof['(top)']:10d} | {peak:6d} | -")

# Analyze peak ops (prof >= peak - 1) and live histogram across the whole circuit!
starts_arr = np.array(seg_starts, dtype=np.int64)
for thresh in (peak, peak - 1, peak - 6):
    at_p = np.flatnonzero(prof >= thresh)
    print(f"\n=== OPS WITH LIVE >= {thresh}: {len(at_p)} ops ({100*len(at_p)/len(t):.2f}%) ===")
    if thresh >= peak - 1:
        # Find top regions where live == thresh
        at_eq = np.flatnonzero(prof == thresh)
        idx = np.searchsorted(starts_arr, at_eq, "right") - 1
        uniq, cnts = np.unique(idx, return_counts=True)
        reg_cnt = collections.Counter()
        for u, c in zip(uniq.tolist(), cnts.tolist()):
            reg_cnt[paths_at_seg[u]] += c
        for reg, c in reg_cnt.most_common(25):
            print(f"  {c:8d} ops (live=={thresh}) in: {reg}")

# Also analyze live_qubits at EVERY Toffoli gate across regions!
tof_ops = np.flatnonzero(TOFF_MASK)
tof_live = prof[tof_ops]
print("\n=== LIVE QUBITS AT TOFFOLI GATES (PERCENTILES & DISTRIBUTION) ===")
for lv in (840, 852, 864, 865, 870, 876, 880, 885, 888, 889):
    cnt = int((tof_live <= lv).sum())
    print(f"  live <= {lv}: {cnt:7d} / {len(tof_ops)} ({100*cnt/len(tof_ops):5.1f}%)")

# Check idle qubits across scan_stub (or long intervals crossing scan_stub)!
scan_tags = [(op, txt) for op, txt in zip(tag_ops.tolist(), tags) if "scan_stub" in txt]
if scan_tags:
    s_op = scan_tags[0][0]
    crossing = [x for x in iv if x[1] < s_op < x[2]]
    print(f"\n=== INTERVALS CROSSING SCAN (op={s_op}): {len(crossing)} intervals (840 IO + {len(crossing)-840} non-IO) ===")
    non_io = [x for x in crossing if x[0] >= 840]
    print(f"  Non-IO wires crossing scan ({len(non_io)}):")
    # Map their birth & death ops to regions!
    for w, a, b_op in sorted(non_io, key=lambda z: (z[1], z[2]))[:40]:
        ra = paths_at_seg[int(np.searchsorted(starts_arr, a, "right")) - 1]
        rb = paths_at_seg[int(np.searchsorted(starts_arr, b_op, "right")) - 1]
        print(f"    q{w:4d}: [{a:8d} .. {b_op:8d}]  born: {ra}  -->  dies: {rb}")

rep = dict(
    num_qubits=int(k.num_qubits),
    lifetime_peak=peak,
    quantum_core_toffolis=total_tof,
    projected_total_static=total_tof + 44286,
    incl_tof=dict(incl_tof),
    excl_tof=dict(excl_tof),
    max_live=dict(max_live),
    calls=dict(calls),
    enter_live_hist={k2: dict(v2) for k2, v2 in enter_live_hist.items()},
)
(ROOT_WS / "stage_profile.json").write_text(json.dumps(rep, indent=2) + "\n")
print(f"\nSaved {ROOT_WS / 'stage_profile.json'} in {time.time()-t0:.1f}s!", flush=True)
