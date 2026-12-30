# SPDX-License-Identifier: Apache-2.0
"""Part 1 verification: #84 5+5+5 + 3+8 leader opt + 127! perm audit + #88 lambda_eff scaling on #83."""
import ctypes as ct
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker")

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, _exact_lambda_eff

R83 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v7apex_rtx5050_allgreen")
R84 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker")
CACHE_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\chair\femoco_ref_cache.npz")
P83 = R83 / "submission_best_v7.npz"

# Import #84 compiler utilities carefully WITHOUT calling core84's os.chdir / working set cap!
import compiler38_77 as lead
import kmb77 as km

ranklib = ct.CDLL(str(R84 / "rank84.dll"))
ranklib.plane84.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 3
ranklib.plane84.restype = ct.c_int

G555 = [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]
bits = lead._bits
xor_basis = lambda a, m: lead._mul_basis(m, a)

def pack(x):
    return int.from_bytes(np.packbits(np.asarray(x, dtype=np.uint8), bitorder="little").tobytes(), "little")

def unpack(x, n):
    return np.unpackbits(np.frombuffer(int(x).to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little")[:n]

def gd(y):
    return (y >> 6) ^ ((y >> 5) & 1)

def dbits(q):
    return ((q[:, :, None] >> np.arange(6)) & 1).astype(np.uint8).reshape(len(q), 30)

def mixes(v, M):
    a = np.arange(len(v))
    return v ^ v[a % M] ^ v[(a // M) * M] ^ v[0]

def tt(k, M=16):
    return pack((np.arange(M) & k) == k)

def colbasis(V):
    b = {}; ix = []; out = []
    for j, c in enumerate(V.T):
        v = pack(c)
        a = lead._solve(b, v)
        if a is None:
            a = 1 << len(ix)
            lead._add(b, v, a)
            ix.append(j)
            out.append(0)
        for k in bits(a):
            out[k] |= 1 << j
    return ix, out

def coeffs_m16(x, y):
    t = mixes(dbits(x ^ y), 16)
    idx, fan = colbasis(t)
    Z = t[:1472, idx].reshape(92, 16, -1)
    A = Z.copy()
    for b in range(4):
        a = np.arange(16)
        q = a[((a >> b) & 1) == 1]
        A[:, q] ^= A[:, q ^ (1 << b)]
    return A, idx, fan

def matcheck(X, ps):
    H, L, m = X.shape
    Z = np.zeros_like(X)
    for s, a, b, f, g in ps:
        assert 0 < s < (1 << m) and 0 <= f < (1 << H) and 0 <= g < (1 << H)
        Z ^= (unpack(f, H)[:, None, None] * unpack(a, L)[None, :, None] ^
              unpack(g, H)[:, None, None] * unpack(b, L)[None, :, None]) * unpack(s, m)[None, None, :]
    assert np.array_equal(Z, X)

def solve84_block(X, dts, seed, bw=16, tries=3):
    H, L, m = X.shape
    M = X[1:].reshape(H - 1, L * m)
    phi = lead._gf2_nullspace(M)
    d = len(phi)
    log = np.zeros(64, "i4")
    if d > 63:
        phi = phi[np.random.default_rng(seed).permutation(d)[:63]]
    p = np.ascontiguousarray(
        phi.reshape(-1, L, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4")),
        dtype="u4",
    )
    buf = np.zeros((256, 3), "u4")
    for dt in dts:
        if dt > d or dt < 1 or (m * L - dt) % 2:
            continue
        n = ranklib.plane84(m, L, len(p), dt, bw, seed + 100 * dt, tries, p.ctypes.data, buf.ctypes.data, log.ctypes.data)
        assert n >= 0, n
        if n:
            ps = buf[:n].astype(int).tolist()
            B = np.array([np.outer(unpack(z, L), unpack(s, m)).ravel() for s, a, b in ps for z in [a, b]], "u1").T
            G = lead._gf2_solve_mat(B, M.T)
            assert np.array_equal((B @ G) & 1, M.T)
            out = [(s, a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1) for i, (s, a, b) in enumerate(ps)]
            matcheck(X, out)
            return out, dict(m=m, L=L, matrix_rank=m * L - d, codim=dt, writes=len(out), beam=bw, seed=seed)
    return None, dict(m=m, L=L, matrix_rank=m * L - d, failed_dts=dts, log=log[:20].tolist())

def wire(j):
    return 11 + (j // 6) * 7 + (j % 6)

def factors(m, live):
    for x in live:
        if (x & m) == x and (x ^ m) in live:
            return x, x ^ m
    raise ValueError((m, list(live)))

def chunks(pairs, base, cap, rng):
    def make(seq):
        Z = lead._span(base); q = []; left = []
        for i in seq:
            p = pairs[i]
            T = Z.copy(); lead._add(T, p[3]); lead._add(T, p[4])
            if len(T) <= cap:
                Z = T; q.append(p)
            else:
                left.append(p)
        return q, left
    if cap >= 92:
        return [pairs]
    seq = list(range(len(pairs)))
    for j in range(90):
        if j:
            rng.shuffle(seq)
        a, b = make(seq)
        if not b:
            return [a]
        if len(lead._span(base + [v for p in b for v in p[3:]])) <= cap:
            return [a, b]
    out = []
    while seq:
        a, b = make(seq)
        assert len(a)
        out.append(a)
        seq = [pairs.index(p) for p in b]
    return out

def assemble_555_m16(x, y, groups, k, seed=84):
    """Assemble pure M=16 5+5+5 delayed-monomial follower in RAM (NO disk .kmb write!)."""
    t0 = time.time()
    d = dbits(x ^ y)
    base = {128: (1 << 93) - 1}
    for b in range(7):
        base[4 + b] = pack((np.arange(93) >> b) & 1)
    assert np.array_equal(gd(x), gd(y))
    assert np.array_equal(gd(x), gd(x[::16])[np.arange(len(x)) // 16])
    for j in range(5):
        base[17 + 7 * j] = pack(gd(x[::16, j]))
    assert len(lead._lookup(base, (1 << 92) - 1)) == len(base) == 13

    rng = np.random.default_rng(seed)
    MA = (1 << 92) - 1
    free = [v & MA for v in base.values()]
    q = base.copy(); events = []; costs = []; reserved = set(); ns = len(base)
    hist = list(q.values()); Lmask = 0

    def alloc():
        return next(v for v in range(46, 128) if v not in q and v not in reserved)

    def create(a, b, val):
        w = alloc(); q[w] = val; events.append(("new", w, a, b, len(hist))); hist.append(val)

    def release(keep):
        phi = lead._choose_phi_184([v & MA for v in q.values()], keep, free, 92)
        hits = [w for w, v in q.items() if (v & phi).bit_count() % 2]
        assert hits and min(hits) >= 46
        w = hits[0]
        for j in hits[1:]:
            q[j] ^= q[w]; events.append(("C", w, j))
        events.append(lead._measure_185(q, w, 93))

    def steer(want, cap):
        assert len(lead._span(want + free)) <= cap
        while True:
            live = [v & MA for v in q.values()]
            B = lead._span(live)
            need = [v for v in want if lead._add(B, v) is None]
            if not need:
                break
            if len(q) >= cap:
                release(lead._intersect_spans(live, free + want, 92))
            got = lead._steer_call(92, q, need, rng, 250000, 1, 1)
            if got is None:
                got = lead._steer_call(92, q, need, rng, 3000000, 1, 0)
            assert got is not None, ("steering", len(q), len(need))
            create(*got[:3])

    lo = [pack(v) for v in d[:16].T]
    hi = [pack(v) for v in d[::16].T]

    def event_product(p, B, cols):
        s, yv, zv, f, g = p
        wf, wg = lead._solve(B, f), lead._solve(B, g)
        assert wf is not None and wg is not None
        F = G = 0
        for w in bits(wf): F ^= q[w]
        for w in bits(wg): G ^= q[w]
        assert (F & MA) == f and (G & MA) == g
        l1 = xor_basis([tt(i) for i in cols], yv)
        l2 = xor_basis([tt(i) for i in cols], zv)
        assert not ((F | G | l1 | l2) & 1)
        for j in bits(s):
            lo[j] ^= l1 & l2
            hi[j] ^= F & G
        events.append(("pair", s, wg, wf, yv, zv))

    def begin(cols):
        nonlocal Lmask
        L = {1 << i: i for i in range(4)}
        build = []
        for u in cols:
            assert u.bit_count() == 1 or not ((Lmask >> u) & 1)
            Lmask |= 1 << u
            if u not in L:
                a, b = factors(u, L)
                w = alloc(); reserved.add(w)
                build.append((L[a], L[b], w)); L[u] = w
        events.append(("start", cols, build, [L[c] for c in cols]))
        return build

    def finish(build):
        events.append(("end", build))
        reserved.clear()

    caps = [82 - sum(c.bit_count() > 1 for c in b["cols"]) + ns for b in groups]
    for z, cap in zip(groups, caps):
        cols = z["cols"]; ps = z["pairs"]; begin_hi = len(hist)
        if z.get("late") is not None and cap < 92:
            late = z["late"]
            early = [p for p in ps if not (((p[1] | p[2]) >> late) & 1)]
            rest = [p for p in ps if (((p[1] | p[2]) >> late) & 1)]
            assert len(q) == 92 and cap == 90 and cols == [5, 6, 9, 10, 15]
            assert len(lead._span(free + [v for p in rest for v in p[3:]])) <= cap
            order = [i for i in range(5) if i != late] + [late]
            order = sorted(order[:-1], key=lambda i: cols[i].bit_count()) + [late]
            c1 = [cols[i] for i in order[:-1]]
            release([v for p in early for v in p[3:]])
            build = begin(c1)
            B = lead._lookup(q, MA)
            for s0, yy, zz, ff, gg in early:
                remap = lambda m: sum(((m >> i) & 1) << j for j, i in enumerate(order[:-1]))
                event_product((s0, remap(yy), remap(zz), ff, gg), B, c1)
            want = [v for p in rest for v in p[3:]]
            keep = lead._intersect_spans([v & MA for v in q.values()], free + want, 92)
            release(keep)
            L = {1 << i: i for i in range(4)}
            L.update(dict(zip(c1, [w for _, _, w in build])))
            mon = cols[late]; a, b = factors(mon, L)
            w = alloc(); reserved.add(w); L[mon] = w
            last = (L[a], L[b], w); build = build + [last]
            Lmask |= 1 << mon
            events.append(("start", cols, [last], [L[c] for c in cols]))
            steer(want, cap)
            B = lead._lookup(q, MA)
            for p in rest:
                event_product(p, B, cols)
            finish(build)
            costs.append(dict(cols=cols, cap=[91, 90], blocks=[len(early), len(rest)], writes=len(ps), high=len(hist) - begin_hi, low=5, delayed=mon))
            continue
        blocks = chunks(ps, free, cap, rng)
        want = [v for p in blocks[0] for v in p[3:]]
        while len(q) > cap:
            release(lead._intersect_spans([v & MA for v in q.values()], free + want, 92))
        build = begin(cols)
        for block in blocks:
            want = [v for p in block for v in p[3:]]
            steer(want, cap)
            B = lead._lookup(q, MA)
            for p in block:
                event_product(p, B, cols)
        finish(build)
        costs.append(dict(cols=cols, cap=cap, blocks=[len(b) for b in blocks], writes=len(ps), high=len(hist) - begin_hi, low=len(build)))
    assert Lmask == 65534

    b_span = {}
    for i, v in enumerate(hist):
        lead._add(b_span, v, 1 << i)
    extra = 0
    while any(lead._solve(b_span, v) is None for v in hi):
        if len(q) == ns + 82:
            release(free)
        pool = list(q)[1:]
        for _ in range(3000):
            a = g = 0
            for w in pool:
                c = int(rng.integers(4)); a ^= (c & 1) << w; g ^= (c >> 1) << w
            F = G = 0
            for w in bits(a): F ^= q[w]
            for w in bits(g): G ^= q[w]
            if lead._add(b_span, F & G, 1 << len(hist)) is None:
                create(a, g, F & G)
                break
        else:
            raise AssertionError("high completion")
        extra += 1

    terminal = lead._terminal_185(base, q, 93)
    assert terminal is not None
    hfan = [0] * len(hist); lfan = [0] * 16
    anf = {}
    for mon in range(16):
        lead._add(anf, tt(mon), 1 << mon)
    for j in range(30):
        for i in bits(lead._solve(b_span, hi[j])): hfan[i] |= 1 << j
        for i in bits(lead._solve(anf, lo[j])): lfan[i] |= 1 << j

    bld = km.InvolutionBuilder()
    bld.emit_gauge_conjugation()
    def fan(w, s):
        for j in bits(s):
            if w == 128: bld.add("X", wire(j))
            else: bld.add("CX", w, wire(j))
    for i, w in enumerate(base):
        fan(w, hfan[i])
    low_sent = set()
    lw = None
    for ev in events + terminal:
        typ, *op = ev
        if typ == "new":
            w, a, g, i = op
            assert bld.emit_product_to_target(list(bits(a & ((1 << 128) - 1))), a >> 128, list(bits(g & ((1 << 128) - 1))), g >> 128, w) == 1
            fan(w, hfan[i])
        elif typ == "start":
            cols, build, lw = op
            for a, g, w in build: bld.add("CCX", a, g, w)
            for m, w in zip(cols, lw):
                if m not in low_sent:
                    fan(w, lfan[m]); low_sent.add(m)
        elif typ == "end":
            for a, g, w in reversed(op[0]): bld.emit_hmr_and_repair(w, [(a, g)])
        elif typ == "pair":
            s, A, B, Y, Z = op
            U = list(bits(A & ((1 << 128) - 1))) + [lw[j] for j in bits(Y)]
            V = list(bits(B & ((1 << 128) - 1))) + [lw[j] for j in bits(Z)]
            bld.emit_product_fanout_inplace(U, A >> 128, V, B >> 128, [wire(j) for j in bits(s)])
        elif typ == "C":
            bld.add("CX", *op)
        elif typ == "M":
            bld.emit_hmr_and_repair(*op)
        else:
            raise ValueError(typ)
    bld.emit_gauge_conjugation()
    writes = sum(len(z["pairs"]) for z in groups)
    raw = km.encode_kmb(bld.ops)
    v = km.verify_kmb_bidirectional(raw, 1473, 11, 7, 5, x, y, True, seed=8400 + k)
    assert v["ccx"] == bld.ccx_count == writes + (len(hist) - ns) + 11 and v["nq"] <= 128
    return dict(
        k=k, lo=11, hi=len(hist) - ns, writes=writes, ccx=bld.ccx_count,
        nq=v["nq"], hmr=v["hmr"], ops=v["ops"], n_extra_93=extra,
        mutations_rejected=v["mutations_rejected"], mutations_total=v["mutations_total"],
        kmb_sha256=v["sha256"], elapsed_s=round(time.time() - t0, 2), stages=costs,
    )

def compile_83_follower_555(aw, k, test_dt14=False):
    y = aw[:, 5*k:5*k+5]
    x = aw[:, 5*k-5:5*k]
    A, idx, fan = coeffs_m16(x, y)
    m = len(idx)
    assert m == 22
    groups = []
    dt14_status = []
    for gi, cols in enumerate(G555):
        X = A[:, cols, :]
        if test_dt14 and gi == 0:
            ps14, info14 = solve84_block(X, [14], seed=8400 + 100 * k + gi, bw=24, tries=3)
            dt14_status.append(dict(group=gi, dt14_found=(ps14 is not None), info=info14))
        ps, info = solve84_block(X, [12, 10], seed=84 + 31 * k + gi, bw=16, tries=3)
        assert ps is not None
        groups.append(dict(info, cols=cols, pairs=[(xor_basis(fan, s), a, b, f, g) for s, a, b, f, g in ps]))

    # Find delayed monomial j in group 2 with <= 38 pairs touching j (2*n + 13 <= 89 <= 90)
    C = G555[2]
    chosen_late = None
    for trial in range(40):
        if trial > 0:
            ps, info = solve84_block(A[:, C, :], [12], seed=9000 + 100 * k + trial, bw=12, tries=2)
            if ps is None:
                continue
            groups[2] = dict(info, cols=C, pairs=[(xor_basis(fan, s), a, b, f, g) for s, a, b, f, g in ps])
        pp = groups[2]["pairs"]
        cands = [(sum(bool(((q[1] | q[2]) >> j) & 1) for q in pp), j) for j in range(5)]
        n_rest, j_best = min(cands)
        if 2 * n_rest + 13 <= 90:
            groups[2]["late"] = j_best
            chosen_late = (j_best, n_rest, trial)
            break
    assert chosen_late is not None, f"No delayed monomial found for k={k}"
    best_st = None
    for seed in range(84, 96):
        st = assemble_555_m16(x, y, groups, k, seed=seed)
        if best_st is None or st["ccx"] < best_st["ccx"]:
            best_st = st
        if st["hi"] <= 80:
            break
    best_st["delayed_info"] = chosen_late
    best_st["dt14_probe"] = dt14_status
    return best_st

def test_counting_bound(H, L, m, W):
    """Exact log2 upper bound on fraction of uniform dense H x L x m tensors with <= W paired writes (#84 Sec 2)."""
    # N_atoms = (2^m - 1)(2^H - 1)(2^L - 1)[1 + (2^H - 2)(2^L - 2)/6]
    # log2(N_atoms) approx m + 2H + 2L - log2(6)
    log2_atoms = (
        math.log2((1 << m) - 1)
        + math.log2((1 << H) - 1)
        + math.log2((1 << L) - 1)
        + math.log2(1.0 + ((1 << H) - 2) * ((1 << L) - 2) / 6.0)
    )
    # Sum_{w=0}^W C(N_atoms, w) <= (W+1) * N_atoms^W / W! (Wait: dominated by W term!)
    log2_ways = W * log2_atoms - math.lgamma(W + 1) / math.log(2.0)
    total_bits = H * L * m
    return dict(H=H, L=L, m=m, W=W, log2_ways=round(log2_ways, 2), total_bits=total_bits, log2_frac_upper=round(log2_ways - total_bits, 2))

def lambda_eff_audit(z83, cache):
    """Exact #88-style lambda_eff scaling audit on #83: 0-word-edit, copy-rotation, lock-preserving 1-body, unconstrained."""
    aw = z83["angle_words"].copy()
    tree = z83["tree_edges"]
    w = z83["W"].astype(np.float64)
    H2_I = z83["H2_I"].astype(np.float64)
    o = H2_I - np.sum(w, axis=1)  # (R, C)

    N = int(cache["orbitals"])
    eta = int(cache["electrons"])
    ecore = float(cache["ecore"])
    E_upper = float(cache["energy_upper"])
    h1_thc = cache["h1_thc"].astype(np.float64)
    S = cache["S"].astype(np.float64)
    beta_1 = float(cache["beta_1"])
    ii = cache["tril_i"]; jj = cache["tril_j"]; fac = cache["w_pair"]
    M_shifted = cache["M_shifted"].astype(np.float64)
    Mnorm2 = float(np.vdot(M_shifted, M_shifted))

    H0 = h1_thc - 0.5 * eta * S + beta_1 * np.eye(N)
    g0 = E_upper - ecore + eta * beta_1
    F = -g0
    G_FLOOR = 3.914898
    GOAL = 3.914912

    def unpack_sym(v):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[ii, jj] = v / fac
        return mat + mat.T - np.diag(np.diag(mat))

    def pack_sym(mat):
        return mat[ii, jj] * fac

    u_all = reconstruct_u_vectors(aw / 64.0, tree)
    u1 = u_all[:N]
    u2 = u_all[N:].reshape(w.shape[0], w.shape[1], N)

    def build_Y(u2_arr, w_arr):
        # X^{rc}_{pq} = sum_b w_{rbc} u_{rbp} u_{rbq}, packed (RC, 2926)
        R, B, C = w_arr.shape
        X = np.einsum("rbp,rbq,rbc->rcpq", u2_arr, u2_arr, w_arr, optimize=True)
        X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
        return X.reshape(R * C, N, N)[:, ii, jj] * fac[None, :]

    def eval_fast(u1_arr, Y, w_arr, o_arr):
        # Exact e2 via ||Y^T Y - M_shifted||_F^2 = ||Y Y^T||_F^2 - 2 tr(Y M_shifted Y^T) + ||M_shifted||_F^2
        # Wait: compute exact Gram
        y2 = Y @ Y.T
        term1 = float(np.vdot(y2, y2))
        term2 = float(np.vdot(Y @ M_shifted, Y))
        e2 = math.sqrt(max(0.0, term1 - 2.0 * term2 + Mnorm2))
        h = H0 - unpack_sym(o_arr.ravel() @ Y)
        ev, V = np.linalg.eigh(h)
        ov = np.abs(u1_arr @ V)
        ri, ci = linear_sum_assignment(-ov)
        mev = np.empty_like(ev); mev[ri] = ev[ci]
        h_q = (u1_arr.T * mev) @ u1_arr
        e1 = float(np.linalg.norm(h_q - h))
        lam_h1 = float(np.sum(np.abs(ev)))
        w_B = o_arr + np.sum(w_arr, axis=1)
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w_arr), axis=1) + np.abs(w_B)) ** 2))
        Lam = lam_h1 + lam_h2
        E_SOS = float(ecore - eta * beta_1 - (lam_h1 - np.sum(ev)) - 0.5 * np.sum(o_arr ** 2))
        E_gap = float(E_upper - E_SOS)
        lam_eff = _exact_lambda_eff(ev, w_arr, o_arr, beta_1, ecore, eta, E_upper)
        return dict(error_1=e1, error_2=e2, Lambda=Lam, E_SOS=E_SOS, E_gap=E_gap, lambda_eff=float(lam_eff))

    Y0 = build_Y(u2, w)
    base_met = eval_fast(u1, Y0, w, o)
    # Cross-check against submission_best_v7.official.json!
    off83 = json.loads((R83 / "submission_best_v7.official.json").read_text())["official"]
    for k_m in ["error_1", "error_2", "Lambda", "E_gap", "lambda_eff"]:
        diff = abs(base_met[k_m] - off83[k_m])
        assert diff < 1e-11, f"Mismatch on {k_m}: {base_met[k_m]} vs {off83[k_m]} (diff={diff})"
    print("FAST_CACHE_EXACT_MATCH_#83:", {k: round(base_met[k], 9) for k in ["error_1", "error_2", "lambda_eff"]})

    # 0) Orthogonal copy rotation spin(w, o) — EXACT 0.000 mHa change, 0 angle edits!
    def spin_copy(w_in, o_in, steps=350):
        R_cnt, B_cnt, C_cnt = w_in.shape
        eye = np.eye(C_cnt)
        Rot = np.broadcast_to(eye, (R_cnt, C_cnt, C_cnt)).copy()
        X = np.concatenate([w_in, (w_in.sum(1) + o_in)[:, None, :]], axis=1)
        def cost(z): return np.sum(np.sum(np.abs(z), axis=1) ** 2, axis=1) * 0.25
        f = cost(X); lr = np.ones(R_cnt) * 0.002
        for i in range(steps):
            h = np.hypot(X, 10 ** (-4 - 5 * i / steps))
            g = X / h * h.sum(1, keepdims=True)
            s = X.transpose(0, 2, 1) @ g
            T = (s - s.transpose(0, 2, 1)) * lr[:, None, None]
            Z = np.linalg.solve(eye + T, eye - T)
            y = X @ Z; c = cost(y); ok = c < f
            X[ok] = y[ok]; Rot[ok] = Rot[ok] @ Z[ok]; f[ok] = c[ok]
            lr = np.where(ok, lr * 1.35, lr * 0.52).clip(1e-15, 0.05)
        return w_in @ Rot, (o_in[:, None, :] @ Rot)[:, 0, :]

    w_sp, o_sp = spin_copy(w, o, 400)
    Y_sp = build_Y(u2, w_sp)
    met_spin = eval_fast(u1, Y_sp, w_sp, o_sp)
    print("COPY_SPIN_0mHa:", dict(
        d_lam=round(base_met["lambda_eff"] - met_spin["lambda_eff"], 6),
        e1_mHa=round(met_spin["error_1"] * 1e3, 6),
        e2_mHa=round(met_spin["error_2"] * 1e3, 6),
        lam_eff=round(met_spin["lambda_eff"], 9),
    ))

    # 1) Dual lower bounds (fixed Gram and fixed weights) on #83 (#88 dual88.py)
    def dual_cert(Y, w_arr, t, weight, Z0, steps):
        radius = 2.0 / t
        v = pack_sym(H0)
        W_sum = w_arr.sum(1).ravel()
        L_sum = np.abs(w_arr).sum(1).ravel()
        if not weight:
            W_sum = np.zeros_like(W_sum); L_sum = np.zeros_like(L_sum)
        def project(x):
            e, A = np.linalg.eigh(unpack_sym(x))
            z = (A * e.clip(-2.0 + 1e-10, radius - 1e-10)) @ A.T
            return pack_sym(z)
        def evaldual(z, grad):
            y = Y @ z
            u = y + (1.0 - 1.0 / t) * W_sum
            opt = np.sign(u) * np.maximum(np.abs(u) - L_sum / t, 0.0) - W_sum
            if grad:
                return v - opt @ Y
            tax = 0.5 * ((L_sum + np.abs(opt + W_sum)) ** 2 - opt ** 2).sum() if weight else 0.0
            return t * (g0 - G_FLOOR + z @ v + 0.5 * (opt @ opt) - opt @ y + tax / t)
        z = project(Z0); last = z.copy()
        for i in range(steps):
            g = evaldual(z, True)
            x = project(z + g / 7.6)
            k = i / (i + 3) if (z - x) @ (x - last) <= 0 else 0.0
            z = x + k * (x - last); last = x
        gain = evaldual(last, False)
        return last, gain, float(math.sqrt(G_FLOOR * (F + max(0.0, gain - 1e-8))))

    ev0, V0 = np.linalg.eigh(H0 - unpack_sym(o.ravel() @ Y0))
    z_init = pack_sym((-2.0 * V0 * (ev0 < 0)) @ V0.T)
    dual_res = {}
    for flag, label in [(False, "gram_floor"), (True, "weight_floor")]:
        z_cur = z_init.copy(); best_gain = -1e30; sol = None; best_mu = None
        for j, mu in enumerate((F / G_FLOOR, 64.0, 24.0, 10.0, 4.0, 1.5, 0.5)):
            z_cur, gain, lo = dual_cert(Y0, w, mu, flag, z_cur, 200 if j == 0 else 60)
            if gain > best_gain:
                best_gain = gain; sol = z_cur.copy(); best_mu = mu
        _, gain, lo = dual_cert(Y0, w, best_mu, flag, sol, 300)
        dual_res[label] = round(lo, 9)
    print("DUAL_FLOORS_#83:", dual_res)

    # 2) #88 lambda_eff scaling: Variant A (ZERO angle-word edits!) and Variant C (free 1-body ceiling!)
    y2 = Y0 @ Y0.T
    norm2 = float(np.vdot(y2, y2))
    err2_0 = base_met["error_2"] ** 2
    cross = 0.5 * (norm2 + err2_0 - Mnorm2)
    L_vec = np.abs(w).sum(1).ravel()
    s_vec = w.sum(1).ravel()
    start = o.ravel()

    def eval_state(z_vec, check_e1=False):
        h = H0 - unpack_sym(z_vec @ Y0)
        d, V = np.linalg.eigh(h)
        pos = float(np.sum(d.clip(0.0)))
        left = GOAL - g0 + float(np.sum(d - np.abs(d)))
        if left <= 0:
            return None
        a = 0.5 * float(z_vec @ z_vec) / left
        if a < 0.9 or a > 1.1:
            return None
        f = F + 2.0 * pos + 0.5 * float(np.sum((a * L_vec + np.abs(z_vec + a * s_vec)) ** 2 - z_vec ** 2)) / a
        e2 = math.sqrt(max(0.0, err2_0 + 2.0 * (a - 1.0) * cross + (a - 1.0) ** 2 * norm2))
        e1 = None
        if check_e1:
            ov = np.abs(u1 @ V)
            ri, ci = linear_sum_assignment(-ov)
            mev = np.empty_like(d); mev[ri] = d[ci]
            h_q = (u1.T * mev) @ u1
            e1 = float(np.linalg.norm(h_q - h))
        return math.sqrt(GOAL * f), e2, math.sqrt(a), e1

    z_d = z_init.copy()
    directions = [("radial", -0.01 * start)]
    for i, mu in enumerate((16.0, 6.0, 2.0, 0.7, 0.2)):
        z_d, _, _ = dual_cert(Y0, w, mu, True, z_d, 150 if i == 0 else 75)
        y_v = Y0 @ z_d
        v_v = y_v + (1.0 - 1.0 / mu) * s_vec
        new_z = np.sign(v_v) * np.maximum(np.abs(v_v) - L_vec / mu, 0.0) - s_vec
        directions.append((str(mu), new_z - start))

    # Variant A: ZERO angle-word edits (both e1 <= 0.019995 and e2 <= 0.019995 with fixed u1!)
    best_A = (base_met["lambda_eff"], start.copy())
    for label, dr in directions:
        lo_s, hi_s = 0.0, 1.0
        for _ in range(24):
            tr = eval_state(start + dr * hi_s, check_e1=True)
            if tr is None or tr[1] > 0.019995 or tr[3] > 0.019995:
                break
            hi_s *= 1.5
        for _ in range(26):
            mid = 0.5 * (lo_s + hi_s)
            tr = eval_state(start + dr * mid, check_e1=True)
            if tr is None or tr[1] > 0.019995 or tr[3] > 0.019995:
                hi_s = mid
            else:
                lo_s = mid
        for frac in np.linspace(0.0, 1.0, 33):
            z_try = start + dr * (frac * lo_s)
            tr = eval_state(z_try, check_e1=True)
            if tr is not None and tr[1] <= 0.019995 and tr[3] <= 0.019995 and tr[0] < best_A[0]:
                best_A = (tr[0], z_try.copy())
    trA = eval_state(best_A[1], check_e1=True)
    w_A = w * trA[2]; o_A = best_A[1].reshape(o.shape) / trA[2]
    # Also apply copy rotation on top of Variant A!
    w_As, o_As = spin_copy(w_A, o_A, 400)
    met_A = eval_fast(u1, build_Y(u2, w_A), w_A, o_A)
    met_As = eval_fast(u1, build_Y(u2, w_As), w_As, o_As)
    print("VARIANT_A_ZERO_WORD_EDITS:", dict(
        lam_eff=round(met_A["lambda_eff"], 9), drop=round(base_met["lambda_eff"] - met_A["lambda_eff"], 6),
        e1_mHa=round(met_A["error_1"] * 1e3, 6), e2_mHa=round(met_A["error_2"] * 1e3, 6),
        with_spin_lam_eff=round(met_As["lambda_eff"], 9), with_spin_drop=round(base_met["lambda_eff"] - met_As["lambda_eff"], 6),
    ))

    # Variant C: Unconstrained e1 ceiling (only e2 <= 0.019995, ignoring fixed u1 — i.e., allowing 1-body rebuild)
    best_C = (base_met["lambda_eff"], start.copy())
    for label, dr in directions:
        lo_s, hi_s = 0.0, 1.0
        for _ in range(24):
            tr = eval_state(start + dr * hi_s, check_e1=False)
            if tr is None or tr[1] > 0.019995:
                break
            hi_s *= 1.5
        for _ in range(26):
            mid = 0.5 * (lo_s + hi_s)
            tr = eval_state(start + dr * mid, check_e1=False)
            if tr is None or tr[1] > 0.019995:
                hi_s = mid
            else:
                lo_s = mid
        for frac in np.linspace(0.0, 1.0, 33):
            z_try = start + dr * (frac * lo_s)
            tr = eval_state(z_try, check_e1=False)
            if tr is not None and tr[1] <= 0.019995 and tr[0] < best_C[0]:
                best_C = (tr[0], z_try.copy())
    trC = eval_state(best_C[1], check_e1=True)
    w_C = w * trC[2]; o_C = best_C[1].reshape(o.shape) / trC[2]
    w_Cs, o_Cs = spin_copy(w_C, o_C, 400)
    met_C = eval_fast(u1, build_Y(u2, w_C), w_C, o_C)
    met_Cs = eval_fast(u1, build_Y(u2, w_Cs), w_Cs, o_Cs)
    print("VARIANT_C_UNCONSTRAINED_1BODY_BOUND:", dict(
        lam_eff=round(met_C["lambda_eff"], 9), drop=round(base_met["lambda_eff"] - met_C["lambda_eff"], 6),
        e1_if_unmodified_mHa=round(met_C["error_1"] * 1e3, 6), e2_mHa=round(met_C["error_2"] * 1e3, 6),
        with_spin_lam_eff=round(met_Cs["lambda_eff"], 9), with_spin_drop=round(base_met["lambda_eff"] - met_Cs["lambda_eff"], 6),
    ))
    return dict(base=base_met, copy_spin=met_spin, dual_floors=dual_res, variant_A=met_A, variant_A_spin=met_As, variant_C=met_C, variant_C_spin=met_Cs)

def main():
    t_all = time.time()
    z83 = np.load(P83, allow_pickle=False)
    aw = z83["angle_words"]
    cache = np.load(CACHE_PATH, allow_pickle=False)

    print("=== 1. COUNTING BOUNDS (M=16, H=91, m=22) ===")
    for L, W in [(5, 48), (5, 49), (15, 132), (15, 133), (15, 144), (15, 147)]:
        print(" ", test_counting_bound(91, L, 22, W))

    print("\n=== 2. #84 5+5+5 DELAYED-MONOMIAL COMPILATION OF ALL 8 #83 FOLLOWERS (IN-MEMORY, ZERO KMB FILES) ===")
    followers = [4, 5, 7, 8, 10, 11, 13, 14]
    f_results = []
    for i, k in enumerate(followers):
        res = compile_83_follower_555(aw, k, test_dt14=(i == 0))
        f_results.append(res)
        print(f"  k={k:2d}: lo={res['lo']} hi={res['hi']} W={res['writes']} ccx={res['ccx']} nq={res['nq']} hmr={res['hmr']} mut={res['mutations_rejected']}/{res['mutations_total']} dt14={res['dt14_probe']} t={res['elapsed_s']}s")

    print("\n=== 3. RE-COMPILING #83 LEADERS k=9, k=12 (274 -> 273?) AND k=0 (284 -> ?) ===")
    G16 = [pack(gd(aw[::16, j])) for j in range(5)]
    G185 = lead.lift_G16_to_G185(G16)
    l_results = {}
    for k in [9, 12, 0]:
        best_l = None
        scheds = [77, 177, 277] if k in (9, 12) else [177, 77]
        for sd in scheds:
            try:
                raw, st = lead.compile_leader_38(
                    aw, k, G185, d_target_list=[18, 16], seed=177, n_threads=1,
                    n_pref_lock=13, n_keep_anc_override=(9 if k == 0 else 2),
                    sched_seed=sd, verify=True,
                )
                print(f"  leader k={k:2d} sched={sd}: lo={st['lo']} hi={st['hi']} W={st['W']} ccx={st['ccx']} nq={st['nq']} mut={st['mutations_rejected']}/{st['mutations_total']} t={st['elapsed_s']}s")
                if best_l is None or st["ccx"] < best_l["ccx"]:
                    best_l = st
                if (k in (9, 12) and st["ccx"] <= 273) or (k == 0 and st["ccx"] <= 283):
                    break
            except Exception as e:
                print(f"  leader k={k:2d} sched={sd} err={e!r}")
        l_results[k] = best_l

    print("\n=== 4. 127! ROW PERMUTATION VS M=16 BANK ALIGNMENT AUDIT ===")
    # Check exact boundaries of 76 one-body + 11 * 127 two-body rows vs 16-row banks
    bounds = [0, 76] + [76 + 127 * (r + 1) for r in range(11)]
    int_banks = []
    for idx in range(len(bounds) - 1):
        lo_a, hi_a = bounds[idx], bounds[idx + 1]
        b_start = (lo_a + 15) // 16
        b_end = hi_a // 16
        int_banks.append((idx, lo_a, hi_a, max(0, b_end - b_start)))
    total_complete_internal = sum(x[3] for x in int_banks)
    print(f"  Complete internal M=16 banks inside same block: {total_complete_internal} / 92 (straddling boundary banks: {92 - total_complete_internal})")
    # Check effect of a single random within-rho 127! swap on m16 of follower k=4
    aw_perm = aw.copy()
    rng_p = np.random.default_rng(123)
    p127 = rng_p.permutation(127)
    aw_perm[76:76+127] = aw_perm[76:76+127][p127]
    # Check m16 after random 127! perm on rho=0
    t_orig = mixes(dbits(aw[:, 15:20] ^ aw[:, 20:25]), 16)
    t_perm = mixes(dbits(aw_perm[:, 15:20] ^ aw_perm[:, 20:25]), 16)
    def rank30(V):
        piv = {}
        for c in V.T:
            v = pack(c)
            while v:
                p = v.bit_length() - 1
                if p in piv: v ^= piv[p]
                else: piv[p] = v; break
        return len(piv)
    print(f"  k=4 m16 before 127! perm: {rank30(t_orig)}, after random 127! perm on rho=0: {rank30(t_perm)}")

    print("\n=== 5. #88 LAMBDA_EFF SCALING AUDIT ON #83 ===")
    lam_res = lambda_eff_audit(z83, cache)

    # Summary of total CCX and scores!
    em83 = json.loads((R83 / "submission_best_v7.emitted_ccx.json").read_text())
    orig_ccx = {x["k"]: x["ccx"] for x in em83["loaders"]}
    new_ccx = dict(orig_ccx)
    for r in f_results:
        new_ccx[r["k"]] = min(new_ccx[r["k"]], r["ccx"])
    for k, st in l_results.items():
        if st is not None:
            new_ccx[k] = min(new_ccx[k], st["ccx"])
    tot_orig = sum(orig_ccx.values())
    tot_new = sum(new_ccx.values())
    Q = 405; T_nl = 6439
    lam0 = lam_res["base"]["lambda_eff"]
    lamA = lam_res["variant_A_spin"]["lambda_eff"]
    lamC = lam_res["variant_C_spin"]["lambda_eff"]
    print("\n=== PART 1 SUMMARY ===")
    print(f"  Original #83 CCX/pass = {tot_orig}, Score = {lam0 * Q * (T_nl + 2 * tot_orig):,.2f}")
    print(f"  New 0.000 mHa CCX/pass = {tot_new} (delta = {tot_new - tot_orig}), Score = {lam0 * Q * (T_nl + 2 * tot_new):,.2f}")
    print(f"  + Variant A (0-word-edit lambda_eff={lamA:.6f}): Score = {lamA * Q * (T_nl + 2 * tot_new):,.2f}")
    print(f"  + Variant C ceiling (if 1-body recovered at m=22, lambda_eff={lamC:.6f}): Score = {lamC * Q * (T_nl + 2 * tot_new):,.2f}")
    print(f"  Per-k new CCX: {[new_ccx[k] for k in range(15)]}")
    print(f"  Total elapsed: {time.time() - t_all:.2f}s")

if __name__ == "__main__":
    main()
