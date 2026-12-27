# SPDX-License-Identifier: Apache-2.0
"""Round 2, Diamonds #3/#4: gate-by-gate audit of the certified Cut 9 circuit text (invsqrt.kmx,
61,604.69).  Pure text + NumPy interpreter of the classical action (X, CX, CCX, CSWAP, SWAP, HMR
reset, classical conditions), run on ALL 3,133,452 legal inputs with random HMR outcomes, in
chunks.  Phases are not simulated (the circuit is certified); the interpreter is validated by
checking that x is restored and every scratch wire ends at 0.

For every Toffoli-like gate it records, over all inputs:
  clean_before / clean_after of the target, and the classical-condition depth.
Classes:
  AND      target always 0 before         (temporary AND, compute)
  CLEAR    target always 0 after, not before  (a Toffoli used to UNcompute: the only place where
           measurement-based uncomputation could still replace a paid gate by HMR + CZ)
  DEAD     target 0 before and after
  DATA     neither (the gate rewrites live data)
"""
import json
import time
from pathlib import Path
import numpy as np
import v2lib as L

SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr\output")
t0 = time.time()
lines = (SRC / "invsqrt.kmx").read_text().splitlines()
ops = []
for ln in lines:
    tk = ln.split()
    if not tk or tk[0] in ("APPEND_TO_REGISTER", "REGISTER"):
        continue
    cond = None
    if "if" in tk:
        i = tk.index("if")
        cond = int(tk[i + 1][1:])
        tk = tk[:i]
    ops.append((tk[0], tk[1:], cond))
NQ = 1 + max(int(a[1:]) for g, args, _ in ops for a in args if a.startswith("q"))
NB = 1 + max([int(a[1:]) for g, args, _ in ops for a in args if a.startswith("b")] +
             [c for _, _, c in ops if c is not None])
prod_idx = [i for i, (g, _, _) in enumerate(ops) if g in ("CCX", "CCZ", "CSWAP")]
print(f"ops {len(ops)}  qubits {NQ}  classical bits {NB}  static products {len(prod_idx)}", flush=True)

CH = 1 << 18
W = CH // 64
rng = np.random.default_rng(6)
stat = {i: dict(cb=True, ca=True, fired=0, shots=0) for i in prod_idx}
depth = {}
hmr_nonzero = 0          # HMR on a wire that is not identically 0 (a real measurement)
restored, clean_end = True, True
ALL = np.uint64(0xFFFFFFFFFFFFFFFF)

for lo in range(0, L.MAX_X, CH):
    x = np.arange(lo + 1, min(lo + CH, L.MAX_X) + 1, dtype=np.int64)
    n = len(x)
    valid = np.zeros(CH, dtype=np.uint8)
    valid[:n] = 1
    vmask = np.packbits(valid, bitorder="little").view(np.uint64)
    q = np.zeros((NQ, W), dtype=np.uint64)
    for b in range(22):
        bits = np.zeros(CH, dtype=np.uint8)
        bits[:n] = (x >> b) & 1
        q[b] = np.packbits(bits, bitorder="little").view(np.uint64)
    cb = np.zeros((NB, W), dtype=np.uint64)
    stack = []
    cur = None                                   # current stacked condition mask (None = all)
    for i, (g, a, c) in enumerate(ops):
        if g == "PUSH_CONDITION":
            m = cb[c] if cur is None else (cur & cb[c])
            stack.append(cur)
            cur = m
            continue
        if g == "POP_CONDITION":
            cur = stack.pop()
            continue
        if g in ("Z", "CZ", "Z_POW", "NEG", "CCZ"):
            if g == "CCZ":
                st = stat[i]
                st["shots"] += n
            continue
        m = cur
        if c is not None:
            m = cb[c] if m is None else (m & cb[c])
        if g == "X":
            t = int(a[0][1:])
            q[t] ^= ALL if m is None else m
        elif g == "CX":
            s, t = int(a[0][1:]), int(a[1][1:])
            q[t] ^= q[s] if m is None else (q[s] & m)
        elif g == "CCX":
            s1, s2, t = int(a[0][1:]), int(a[1][1:]), int(a[2][1:])
            st = stat[i]
            if st["cb"] and (q[t] & vmask).any():
                st["cb"] = False
            f = q[s1] & q[s2]
            if m is not None:
                f = f & m
                st["fired"] += int(np.bitwise_count(m & vmask).sum())
                st["shots"] += n
            q[t] ^= f
            if st["ca"] and (q[t] & vmask).any():
                st["ca"] = False
            if i not in depth:
                depth[i] = len(stack) + (c is not None)
        elif g == "CSWAP":
            s, t1, t2 = int(a[0][1:]), int(a[1][1:]), int(a[2][1:])
            d = (q[t1] ^ q[t2]) & q[s]
            if m is not None:
                d &= m
            q[t1] ^= d
            q[t2] ^= d
            stat[i]["cb"] = stat[i]["ca"] = False
            depth[i] = len(stack) + (c is not None)
        elif g == "SWAP":
            t1, t2 = int(a[0][1:]), int(a[1][1:])
            assert m is None
            q[[t1, t2]] = q[[t2, t1]]
        elif g == "HMR":
            t, b = int(a[0][1:]), int(a[1][1:])
            assert m is None
            if lo == 0 and (q[t] & vmask).any():
                hmr_nonzero += 1
            cb[b] = rng.integers(0, 1 << 64, size=W, dtype=np.uint64)
            q[t][:] = 0
        elif g == "BIT_STORE0":
            b = int(a[0][1:])
            cb[b] = np.uint64(0) if m is None else (cb[b] & ~m)
        else:
            raise SystemExit(f"unknown op {g}")
    back = np.zeros(n, dtype=np.int64)
    for b in range(22):
        back |= np.unpackbits(q[b].view(np.uint8), bitorder="little")[:n].astype(np.int64) << b
    restored &= bool((back == x).all())
    clean_end &= not any((q[w] & vmask).any() for w in range(22, NQ))
    print(f"  chunk {lo // CH + 1}: restored {restored} clean {clean_end}", flush=True)

# ---- classify
cls = {}
for i in prod_idx:                               # measured execution probability -> 1, 1/2 or 1/4
    st = stat[i]
    if st["shots"] and ops[i][0] == "CCX":
        fr = st["fired"] / st["shots"]
        depth[i] = 1 if abs(fr - 0.5) < 0.02 else (2 if abs(fr - 0.25) < 0.02 else 99)
        assert depth[i] != 99, (i, fr)
weight = {0: 1.0, 1: 0.5, 2: 0.25}
tot = dict(AND=0.0, CLEAR=0.0, DEAD=0.0, DATA=0.0, CSWAP=0.0)
cnt = dict(AND=0, CLEAR=0, DEAD=0, DATA=0, CSWAP=0)
by_depth = {0: 0, 1: 0, 2: 0}
clears = []
for i in prod_idx:
    g, a, c = ops[i]
    st = stat[i]
    d = depth.get(i, 0)
    by_depth[d] += 1
    if g == "CSWAP":
        k = "CSWAP"
    elif st["cb"] and st["ca"]:
        k = "DEAD"
    elif st["cb"]:
        k = "AND"
    elif st["ca"]:
        k = "CLEAR"
    else:
        k = "DATA"
    cls[i] = k
    cnt[k] += 1
    tot[k] += weight[d]
    if k in ("CLEAR", "DEAD"):
        clears.append(dict(op=i, gate=" ".join([g] + a), cond_depth=d, kind=k))

# how is every AND target released?  next write-to-zero event on that wire
release = dict(HMR=0, CLEAR=0, OTHER=0)
for i in prod_idx:
    if cls[i] != "AND":
        continue
    t = ops[i][1][2]
    r = "OTHER"
    for j in range(i + 1, len(ops)):
        g, a, _ = ops[j]
        if g == "HMR" and a[0] == t:
            r = "HMR"
            break
        if g == "CCX" and a[2] == t and cls.get(j) == "CLEAR":
            r = "CLEAR"
            break
        if g in ("CX", "X", "SWAP", "CSWAP") and t in a[-2:] and not (g == "CX" and a[0] == t):
            if g != "CX":
                r = "OTHER"
                break
    release[r] += 1

# position of the phase block (END) in the product stream, to split forward / reverse
zp = [i for i, (g, a, _) in enumerate(ops) if g == "Z_POW" and float(a[1]) not in (0.5, 0.25, 0.125)]
seg = {k_: dict(static=0, expected=0.0, AND=0, DATA=0, CSWAP=0, conditional=0)
       for k_ in ("before_first_rotation", "between", "after_last_rotation")}
for i in prod_idx:
    key = "before_first_rotation" if i < zp[0] else ("after_last_rotation" if i > zp[-1] else "between")
    seg[key]["static"] += 1
    seg[key]["expected"] += weight[depth.get(i, 0)]
    seg[key][cls[i]] += 1
    seg[key]["conditional"] += int(depth.get(i, 0) > 0)

expected = sum(tot.values())
OUT = dict(
    source=str(SRC / "invsqrt.kmx"), inputs=L.MAX_X, interpreter_valid=dict(x_restored=restored, scratch_clean=clean_end),
    static_products=len(prod_idx), expected_products=expected,
    by_condition_depth={"unconditional": by_depth[0], "p=1/2": by_depth[1], "p=1/4": by_depth[2]},
    class_counts=cnt, class_expected=tot, and_release=release,
    clearing_or_dead_gates=clears,
    mbu_upper_bound_from_clearing_gates=sum(weight[c["cond_depth"]] for c in clears if c["kind"] == "CLEAR"),
    dead_gate_weight=sum(weight[c["cond_depth"]] for c in clears if c["kind"] == "DEAD"),
    hmr_total=sum(1 for g, _, _ in ops if g == "HMR"), hmr_on_nonzero_wire_first_chunk=hmr_nonzero,
    segments=seg, arbitrary_rotations=len(zp), seconds=round(time.time() - t0, 1))
print(json.dumps({k: v for k, v in OUT.items() if k != "clearing_or_dead_gates"}, indent=1))
print("clearing / dead gates:", clears[:40])
L.dump("r2_kmx_audit.json", OUT)
