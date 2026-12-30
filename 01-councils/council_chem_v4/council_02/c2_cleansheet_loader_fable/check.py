# SPDX-License-Identifier: Apache-2.0
"""Chem Council 2, Seat 2 (clean-sheet math + verifier only).

Reproduces every number of REPORT.md:

1. exact counting floors for incompressible ANGLE_k tables (multiplicative complexity);
2. the cost model T_total * Q_total from the official SpinFreeData_V1 for any batch size J;
3. explicit gate-level reversible circuits (CX/X/CCX/HMR/CZ_IF only) for the clean-sheet
   architectures, simulated on all 1,473 addresses x 64 shots in BOTH directions with a
   phase / workspace / selection check that mirrors scoreinfra/circuits.py;
4. exact packed-form error_2 / error_1 (official dfthc_math kernels, unmodified) of the real
   FeMoCo table and of its projections on each architecture family, plus rigorous spectral
   floors of error_2 as a function of the number of distinct row projectors.

Run (only way):  python -I -B ..\\guard.py check.py
"""
import hashlib
import heapq
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
VER = ROOT / "data" / "official" / "verifiers" / "dfthcsos"
BASE = ROOT / "sota_strike" / "chem_astra_v6apex_rtx5050_allgreen" / "submission_base_11_127_37.npz"
C89 = ROOT / "sota_strike" / "chem_astra89_certify_v7apex_267m_allgreen" / "release" / "submission.npz"
CACHE = HERE / "ref_packed_cache.npz"
RECEIPT = {"schema": "c2_cleansheet_loader_fable/receipt/v1"}
LAMBDA_EFF_89 = 46.929515  # BRIEF.md, certified #89


def tlog(*a):
    print("[%6.1fs]" % (time.monotonic() - T0), *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = load_mod("vq_reference", VER / "scoreinfra" / "reference.py")
dm = load_mod("vq_dfthc_math", VER / "scoreinfra" / "dfthc_math.py")
cp = load_mod("vq_costs_prepare", VER / "scoreinfra" / "costs_prepare.py")
N = ref.ORBITALS
NP = N * (N + 1) // 2
NSEL = 11
BROT = 7
A_ROWS = 1473

# =====================================================================================
# 1. Reference integrals in exact packed form (reference.py logic, no N^4 expansion)
# =====================================================================================


def build_packed_reference(cache):
    path = ref.check_fcidump()
    oei = np.zeros((N, N))
    h2 = np.zeros((NP, NP), dtype=np.float32)
    ecore = 0.0
    with path.open("r", encoding="utf-8") as stream:
        first = stream.readline().strip()
        assert first.startswith("&FCI")
        header = ""
        line = first
        while True:
            header += line + " "
            if line.endswith("&END"):
                break
            line = stream.readline()
            assert line
            line = line.strip()
        values = ref._parse_header(header)
        assert int(values["NORB"]) == N
        nelec = int(values["NELEC"])
        for line in stream:
            tokens = line.split()
            if not tokens:
                continue
            coefficient = float(tokens[0])
            indices = [int(token) - 1 for token in tokens[1:] if token != "0"]
            if len(indices) == 4:
                # reference.py maps Mulliken (t0 t1|t2 t3) to pair indices (t0,t1) and (t2,t3);
                # its eightfold canonical minimum only reorders/swaps the two pairs and both
                # [ii,jj] and [jj,ii] are written, so this packed matrix is bit-identical.
                a, b, c, d = indices
                ii = (a * (a + 1) // 2 + b) if a >= b else (b * (b + 1) // 2 + a)
                jj = (c * (c + 1) // 2 + d) if c >= d else (d * (d + 1) // 2 + c)
                h2[ii, jj] = coefficient
                h2[jj, ii] = coefficient
            elif len(indices) == 2:
                i, j = sorted(indices)
                oei[i, j] = coefficient
                oei[j, i] = coefficient
            elif not indices:
                ecore = coefficient
    np.savez(cache, h2_lower=h2, oei=oei, ecore=np.float64(ecore), electrons=np.int64(nelec))


if not CACHE.is_file():
    build_packed_reference(CACHE)
    tlog("built packed reference cache from the official FCIDUMP")
with np.load(CACHE, allow_pickle=False) as _d:
    H2 = np.array(_d["h2_lower"])
    OEI = np.array(_d["oei"])
    ECORE = float(_d["ecore"])
    NELEC = int(_d["electrons"])
assert NELEC == ref.ELECTRONS and H2.shape == (NP, NP)
ROWS, COLS = np.tril_indices(N)
PAIR = np.zeros((N, N), dtype=np.int64)
PAIR[ROWS, COLS] = np.arange(NP)
PAIR[COLS, ROWS] = np.arange(NP)
DIAG = PAIR[np.arange(N), np.arange(N)]
MULT = np.where(ROWS == COLS, 1.0, 2.0)
_contr = np.zeros((N, N))
for _r in range(N):
    _contr += H2[PAIR[:, _r][:, None], PAIR[_r, :][None, :]].astype(np.float64)
H1_THC = OEI - 0.5 * _contr  # oei - 1/2 sum_r (pr|rq)
_SHIFT = ref.load_fixed_shifts()
S_FIX = np.asarray(dm.symmetric_from_lower(_SHIFT["Hsym_lower"], N), dtype=np.float64)
BETA1 = float(_SHIFT["H1_I"]) - 0.5 * float(np.trace(S_FIX))
SP = S_FIX[ROWS, COLS]


def metrics(words, w, H2_I, edges, brot=BROT, want_eigs=False):
    """evaluate_dfthc_angle_words in exact packed (2926, 2926) form.

    Every kernel is the unmodified official one; only the N^4 Frobenius norm is evaluated
    on symmetric pairs with multiplicities (identical value, no 267 MB tensors)."""
    w = np.asarray(w, dtype=np.float64)
    W_rho_c = np.asarray(H2_I, dtype=np.float64) - np.sum(w, axis=1)
    u_all = dm.reconstruct_u_vectors(np.asarray(words) / (1 << (brot - 1)), edges)
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    one_body, u_b_rho = dm.split_u_vectors(u_all, w)
    X = dm.reconstruct_x(u_b_rho, w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1_prime = dm.build_h1_prime(H1_THC, S_FIX, BETA1, NELEC, W_rho_c, X)
    eig = np.linalg.eigvalsh(h1_prime)
    e1 = dm.h1_thc_reconstruction_error(one_body, H1_THC, S_FIX, BETA1, NELEC, W_rho_c, X)
    Xp = X[:, :, ROWS, COLS].reshape(-1, NP)
    D = Xp.T @ Xp
    D -= H2
    D[:, DIAG] -= 0.5 * SP[:, None]
    D[DIAG, :] -= 0.5 * SP[None, :]
    D *= D
    e2 = float(np.sqrt(MULT @ D @ MULT))
    lam_h1 = float(np.sum(np.abs(eig)))
    Lam = lam_h1 + dm.lambda_h2(w, W_rho_c)
    E_SOS = float(ECORE - NELEC * BETA1 - (lam_h1 - np.sum(eig)) - 0.5 * np.sum(W_rho_c ** 2))
    E_gap = float(ref.UPPER_ENERGY - E_SOS)
    ok = 0.0 < E_gap <= 2.0 * Lam
    leff = float(np.sqrt(E_gap * (2.0 * Lam - E_gap))) if ok else float("nan")
    out = {"error_1_mHa": 1e3 * e1, "error_2_mHa": 1e3 * e2, "Lambda": Lam, "E_gap": E_gap,
           "lambda_eff": leff}
    if want_eigs:
        out["h1_prime_abs_eigenvalues_sorted_Ha"] = [float(x) for x in np.sort(np.abs(eig))]
    return out


# =====================================================================================
# 2. Counting floors and the T*Q cost model
# =====================================================================================


def mc_floor(bits_needed, n_in, m_out):
    """Smallest T with T^2 + T + 2 n T + m (n + T + 1) >= bits_needed.

    A circuit over {AND, XOR, 1} with T ANDs, n inputs and m outputs is fixed by the two affine
    forms feeding AND i (n + i bits each) and the m affine output forms (n + T + 1 bits each),
    so at most 2^(T^2 + T + 2nT + m(n+T+1)) distinct functions exist.  Measurements, resets
    and conditioned gates do not help: on the all-zero outcome branch no conditioned gate
    runs and the unconditional CCX/CSWAP alone must already compute the table."""
    T = 0
    while T * T + T + 2 * n_in * T + m_out * (n_in + T + 1) < bits_needed:
        T += 1
    return T


def cost_model(J, per_pass, ang_temp, R=11, B=127, C=37, brot=BROT, lam=LAMBDA_EFF_89):
    model = cp.SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    t_nl = model.outer_state_prep() + model.inner_state_prep() + model.givens_rotations()
    q = oq["persistent"] + iq["persistent"] + J * brot + max(oq["temporary"], iq["temporary"], ang_temp)
    t = t_nl + 2.0 * per_pass
    return {"J": J, "K": -(-(N - 1) // J), "T_nl": int(t_nl), "T_total": t, "Q_total": int(q),
            "TQ": t * q, "score_at_lambda89": lam * t * q}


# =====================================================================================
# 3. Gate-level reversible simulator (classical trajectories + phase bit, as kickmix)
# =====================================================================================
X_, CX_, CCX_, HMR_, CZ_IF_ = range(5)
ONES = np.uint64(0xFFFFFFFFFFFFFFFF)


class Circ:
    """Gate list on qubits 0..peak-1: selection 0..10, J word registers of 7 qubits, workspace."""

    def __init__(self, J):
        self.J = J
        self.ndata = 7 * J
        self.ops = []
        self.pool = []
        self.next = NSEL + self.ndata
        self.peak = self.next
        self.nbits = 0
        self.n_ccx = 0

    def y(self, j, b):
        return NSEL + 7 * j + b

    def alloc(self):
        if self.pool:
            return heapq.heappop(self.pool)
        q = self.next
        self.next += 1
        self.peak = max(self.peak, self.next)
        assert self.peak <= 128, "more than 128 qubits"
        return q

    def free(self, q):
        heapq.heappush(self.pool, q)

    def x(self, q):
        self.ops.append((X_, q, 0, 0, 0))

    def cx(self, c, t):
        assert c != t
        self.ops.append((CX_, c, t, 0, 0))

    def ccx(self, a, b, t):
        assert len({a, b, t}) == 3
        self.ops.append((CCX_, a, b, t, 0))
        self.n_ccx += 1

    def hmr(self, q):
        m = self.nbits
        self.nbits += 1
        self.ops.append((HMR_, q, 0, 0, m))
        return m

    def cz_if(self, m, a, b):
        assert a != b
        self.ops.append((CZ_IF_, a, b, 0, m))

    def and_uncompute(self, t, a, b):
        """t == a AND b  ->  |0>, measurement based (0 Toffoli)."""
        self.cz_if(self.hmr(t), a, b)


def run(circ, Q, ph, rng):
    rows = [Q[i] for i in range(Q.shape[0])]
    W = Q.shape[1]
    full = W * 64
    bits = [None] * circ.nbits
    tof = 0
    for code, a, b, c, m in circ.ops:
        if code == CX_:
            rows[b] ^= rows[a]
        elif code == CZ_IF_:
            ph ^= bits[m] & rows[a] & rows[b]
        elif code == CCX_:
            rows[c] ^= rows[a] & rows[b]
            tof += full
        elif code == X_:
            np.invert(rows[a], out=rows[a])
        elif code == HMR_:
            r = rng.integers(0, 0xFFFFFFFFFFFFFFFF, size=W, dtype=np.uint64, endpoint=True)
            ph ^= r & rows[a]
            rows[a][:] = 0
            bits[m] = r
        else:
            raise ValueError(code)
    return tof


def verify_family(circs, batches, seed, label):
    """Mirror of recover_words_from_circuits: forward then reverse, 64 shots per address.

    batches[k] is an (A, 7J) 0/1 array (real word bits).  Returns per-pass / per-loader means.
    Raises AssertionError on any phase, workspace, selection or word mismatch."""
    rng = np.random.default_rng(seed)
    K = len(circs)
    A, nd = batches[0].shape
    nq = max(c.peak for c in circs)
    addr = np.arange(A)
    sel = np.stack([np.where((addr >> i) & 1, ONES, np.uint64(0)) for i in range(NSEL)])

    def pack(batch):
        return np.where(batch.T.astype(bool), ONES, np.uint64(0))

    zero = np.zeros((nd, A), dtype=np.uint64)

    def one(circ, src, dst, tag):
        Q = np.zeros((nq, A), dtype=np.uint64)
        Q[:NSEL] = sel
        Q[NSEL:NSEL + nd] = src
        ph = np.zeros(A, dtype=np.uint64)
        t = run(circ, Q, ph, rng)
        assert not ph.any(), f"{label} {tag}: uncorrected phase"
        assert np.array_equal(Q[:NSEL], sel), f"{label} {tag}: selection changed"
        assert not Q[NSEL + nd:].any(), f"{label} {tag}: workspace not clean"
        assert np.array_equal(Q[NSEL:NSEL + nd], dst), f"{label} {tag}: wrong words"
        return t

    packed = [pack(b) for b in batches]
    tof = 0
    for k in range(K):
        tof += one(circs[k], packed[k - 1] if k else zero, packed[k], f"ANGLE_{k}")
    for k in reversed(range(K)):
        tof += one(circs[k], packed[k], packed[k - 1] if k else zero, f"reverse ANGLE_{k}")
    total = tof / (A * 64)
    return {"label": label, "K": K, "J": circs[0].J, "num_qubits": int(nq),
            "angles_toffoli_fwd_plus_rev": total, "toffoli_per_pass": total / 2,
            "toffoli_per_loader": total / 2 / K,
            "static_ccx_per_circuit": [int(c.n_ccx) for c in circs],
            "addresses": int(A), "shots_per_address": 64, "directions": 2,
            "phase_leaks": 0, "workspace_leaks": 0, "word_mismatches": 0}


# ---- reusable gadgets -----------------------------------------------------------------


def walk(c, bits_msb_first, leaf):
    """Sequential unary iteration: 2^n - 2 CCX, n - 1 workspace flags, HMR uncompute."""
    n = len(bits_msb_first)

    def rec(flag, i, prefix):
        if i == n:
            leaf(prefix, flag)
            return
        a = bits_msb_first[i]
        t = c.alloc()
        c.x(a)
        c.ccx(flag, a, t)
        c.x(a)
        rec(t, i + 1, prefix << 1)
        c.cx(flag, t)
        rec(t, i + 1, (prefix << 1) | 1)
        c.and_uncompute(t, flag, a)
        c.free(t)

    a0 = bits_msb_first[0]
    c.x(a0)
    rec(a0, 1, 0)
    c.x(a0)
    rec(a0, 1, 1)


def onehot(c, bits_lsb_first):
    """Stored one-hot of n bits: 2^n - n - 1 CCX, 2^n workspace qubits. Returns (flags, undo)."""
    b0 = bits_lsb_first[0]
    f0 = c.alloc()
    f1 = c.alloc()
    c.cx(b0, f1)
    c.x(f0)
    c.cx(b0, f0)
    flags = [f0, f1]
    hist = []
    for cb in bits_lsb_first[1:]:
        m_ = len(flags)
        hi = [c.alloc() for _ in range(m_)]
        for j in range(m_ - 1):
            c.ccx(flags[j], cb, hi[j])
        c.cx(cb, hi[m_ - 1])
        for j in range(m_ - 1):
            c.cx(hi[j], hi[m_ - 1])
        for j in range(m_):
            c.cx(hi[j], flags[j])
        hist.append((cb, list(flags), hi))
        flags = flags + hi

    def undo():
        for cb, lo, hi in reversed(hist):
            m_ = len(lo)
            for j in range(m_):
                c.cx(hi[j], lo[j])
            for j in range(m_ - 1):
                c.cx(hi[j], hi[m_ - 1])
            c.cx(cb, hi[m_ - 1])
            c.free(hi[m_ - 1])
            for j in range(m_ - 1):
                c.and_uncompute(hi[j], lo[j], cb)
                c.free(hi[j])
        c.cx(b0, f0)
        c.x(f0)
        c.cx(b0, f1)
        c.free(f0)
        c.free(f1)

    return flags, undo


def sweep(c, Eh, El, leaf, use_s):
    """All products Eh[i]*El[j] one block at a time; (Hh - use_s) * (Ll - 1) CCX."""
    Hh, Ll = len(Eh), len(El)
    nlo = Ll.bit_length() - 1
    S = [c.alloc() for _ in range(Ll)] if use_s else None
    for i in range(Hh):
        if use_s and i == Hh - 1:
            for j in range(Ll):
                c.cx(El[j], S[j])
                leaf((i << nlo) | j, S[j])
                c.and_uncompute(S[j], Eh[i], El[j])
                c.free(S[j])
            break
        p = c.alloc()
        acc = c.alloc()
        for j in range(Ll - 1):
            c.ccx(Eh[i], El[j], p)
            leaf((i << nlo) | j, p)
            c.cx(p, acc)
            if use_s:
                c.cx(p, S[j])
            c.and_uncompute(p, Eh[i], El[j])
        c.cx(Eh[i], acc)
        leaf((i << nlo) | (Ll - 1), acc)
        if use_s:
            c.cx(acc, S[Ll - 1])
        c.and_uncompute(acc, Eh[i], El[Ll - 1])
        c.free(p)
        c.free(acc)


def to_eff(c):
    """Effective coordinates: word bit 6 := bit 6 XOR bit 5 (free); applied before and after."""
    for j in range(c.J):
        c.cx(c.y(j, 5), c.y(j, 6))


def affine(c, M):
    """y ^= sum_t a_t * M[t]  (free CX fan-out); M maps address bit -> list of data indices."""
    for t, idxs in M.items():
        for idx in idxs:
            c.cx(t, NSEL + idx)


# ---- architecture A: wide fan-out unary (any J), classes a mod 2^L, free affine twist ----


def build_wfu(J, L, V, M, ob=None):
    """f(a) = V[a mod 2^L] XOR sum_{t>=L} a_t M[t] in effective coordinates. 2^L - 2 CCX.

    ob (optional): {l: bit list} extra XOR pattern for the rows a = l < 2^L with all high
    address bits zero (the decoupled one-body bank): (11 - L - 1) CCX for the flag
    z = [a < 2^L] plus ONE CCX per decoupled row."""
    c = Circ(J)
    to_eff(c)
    hib = list(range(L, NSEL))
    chain = []
    z = None
    if ob:
        for q in hib:
            c.x(q)
        z = hib[0]
        for q in hib[1:]:
            t = c.alloc()
            c.ccx(z, q, t)
            chain.append((t, z, q))
            z = t
        for q in hib:
            c.x(q)

    def leaf(l, flag):
        for i in V[l]:
            c.cx(flag, NSEL + i)
        if ob and ob.get(l):
            t = c.alloc()
            c.ccx(z, flag, t)
            for i in ob[l]:
                c.cx(t, NSEL + i)
            c.and_uncompute(t, z, flag)
            c.free(t)

    walk(c, list(range(L - 1, -1, -1)), leaf)
    if ob:
        for q in hib:
            c.x(q)
        for t, x1, x2 in reversed(chain):
            c.and_uncompute(t, x1, x2)
            c.free(t)
        for q in hib:
            c.x(q)
    affine(c, M)
    to_eff(c)
    assert not c.pool or len(c.pool) == c.next - NSEL - c.ndata
    return c


# ---- architecture B: two-level banked loader (J = 5), affine bank registers ---------------


def build_banked(J, hi, lo, ctrls, V0, Vr, M, use_s, terms=()):
    """f(a) = V0[l] XOR sum_r a_{ctrls[r]} Vr[r][l] XOR sum_i a_{cb_i} Z_i(l) pat_i XOR affine,
    l = a mod 2^(|hi|+|lo|).

    one-hot(hi) + one-hot(lo) stored, products streamed; each register costs one CCX per live
    bit (controlled XOR) and is unloaded by HMR + CZ_IF on the stored one-hots (0 Toffoli).
    terms = [(cb, zset, pat)]: rank-one bilinear corrections, ONE CCX each: an arbitrary
    Boolean function Z_i of the class (free CX fan-in from the leaf flags) times an address
    bit, fanned out to an arbitrary bit pattern."""
    c = Circ(J)
    to_eff(c)
    Eh, undo_h = onehot(c, hi)
    El, undo_l = onehot(c, lo)
    nlo = len(lo)
    ncls = 1 << (len(hi) + len(lo))
    regs = []
    for r in range(len(ctrls)):
        live = sorted({i for l in range(ncls) for i in Vr[r][l]})
        regs.append({i: c.alloc() for i in live})
    zq = [c.alloc() for _ in terms]

    def leaf(l, flag):
        for i in V0[l]:
            c.cx(flag, NSEL + i)
        for r in range(len(ctrls)):
            for i in Vr[r][l]:
                c.cx(flag, regs[r][i])
        for q, (_, zset, _) in zip(zq, terms):
            if l in zset:
                c.cx(flag, q)

    sweep(c, Eh, El, leaf, use_s)
    for r, cb in enumerate(ctrls):
        for i, q in regs[r].items():
            c.ccx(cb, q, NSEL + i)
    for q, (cb, _, pat) in zip(zq, terms):
        t = c.alloc()
        c.ccx(cb, q, t)
        for i in pat:
            c.cx(t, NSEL + i)
        c.and_uncompute(t, cb, q)
        c.free(t)
    for r in range(len(ctrls)):
        for i, q in regs[r].items():
            m = c.hmr(q)
            for l in range(ncls):
                if i in Vr[r][l]:
                    c.cz_if(m, Eh[l >> nlo], El[l & ((1 << nlo) - 1)])
            c.free(q)
    for q, (_, zset, _) in zip(zq, terms):
        m = c.hmr(q)
        for l in sorted(zset):
            c.cz_if(m, Eh[l >> nlo], El[l & ((1 << nlo) - 1)])
        c.free(q)
    undo_l()
    undo_h()
    affine(c, M)
    to_eff(c)
    return c


# ---- architecture C: arbitrary-table reference (select-swap, lambda = 3, J = 5) -----------


def build_selectswap(J, T):
    """Arbitrary f on a < 3*512: 510 (walk) + 2*live (controlled XOR) + 37 (phase fix) CCX."""
    c = Circ(J)
    to_eff(c)
    regs = []
    D = []
    for h in (1, 2):
        d = [sorted(set(T[0][l]) ^ set(T[h][l])) for l in range(512)]
        D.append(d)
        live = sorted({i for l in range(512) for i in d[l]})
        regs.append({i: c.alloc() for i in live})

    def leaf(l, flag):
        for i in T[0][l]:
            c.cx(flag, NSEL + i)
        for r in range(2):
            for i in D[r][l]:
                c.cx(flag, regs[r][i])

    walk(c, list(range(8, -1, -1)), leaf)
    for r, cb in enumerate((9, 10)):
        for i, q in regs[r].items():
            c.ccx(cb, q, NSEL + i)
    ms = []
    for r in range(2):
        for i, q in regs[r].items():
            ms.append((r, i, c.hmr(q)))
            c.free(q)
    Eh, undo_h = onehot(c, [4, 5, 6, 7, 8])
    El, undo_l = onehot(c, [0, 1, 2, 3])
    for r, i, m in ms:
        for l in range(512):
            if i in D[r][l]:
                c.cz_if(m, Eh[l >> 4], El[l & 15])
    undo_l()
    undo_h()
    to_eff(c)
    return c


# =====================================================================================
# 4. Tables
# =====================================================================================


def eff_bits(words, J):
    """(A, 75) words -> list of K arrays (A, 7J) in effective coordinates (bit6 ^= bit5)."""
    A, na = words.shape
    K = -(-na // J)
    out = []
    for k in range(K):
        e = np.zeros((A, 7 * J), dtype=np.uint8)
        for j in range(J):
            col = k * J + j
            if col < na:
                w = words[:, col]
                for b in range(7):
                    e[:, 7 * j + b] = (w >> b) & 1
                e[:, 7 * j + 6] ^= e[:, 7 * j + 5]
        out.append(e)
    return out


def real_bits(eff):
    r = eff.copy()
    for j in range(eff.shape[1] // 7):
        r[:, 7 * j + 6] ^= r[:, 7 * j + 5]
    return r


def words_from_real(batches, na):
    cols = []
    for b in batches:
        for j in range(b.shape[1] // 7):
            cols.append(sum(b[:, 7 * j + t].astype(np.int64) << t for t in range(7)))
    return np.stack(cols, axis=1)[:, :na]


def nz(row):
    return [int(i) for i in np.flatnonzero(row)]


def rep_address(cls, ncls):
    """Smallest two-body address (>= 76) in class a mod ncls."""
    a = cls
    while a < N:
        a += ncls
    return a


def gf2_rank(M):
    """GF(2) rank of a 0/1 matrix."""
    basis = {}
    r = 0
    for row in np.packbits(np.asarray(M, dtype=np.uint8), axis=1):
        v = int.from_bytes(row.tobytes(), "big")
        while v:
            hb = v.bit_length() - 1
            if hb in basis:
                v ^= basis[hb]
            else:
                basis[hb] = v
                r += 1
                break
    return r


def table_statistics(words):
    """Hash-agnostic compressibility probes of an angle table (raw statistics only, J = 5)."""
    E = eff_bits(words, 5)
    K = len(E)
    a = np.arange(A_ROWS)
    lab_cols = [7 * j + 6 for j in range(5)]
    pay = [c for c in range(35) if c % 7 != 6]
    lab = E[0][:, lab_cols]
    labv = (lab.astype(np.int64) << np.arange(5)).sum(axis=1)
    blk = a >> 4
    F = [E[k] ^ (E[k - 1] if k else 0) for k in range(K)]
    out = {
        "bit6_xor_bit5_conserved_along_all_batches": bool(all(np.array_equal(E[k][:, lab_cols], lab) for k in range(K))),
        "distinct_label_values": int(len(np.unique(labv))),
        "label_is_function_of_a_shift_4": bool(all(len(np.unique(labv[blk == h])) == 1 for h in np.unique(blk))),
        "max_16blocks_per_label": int(max(len(np.unique(blk[labv == v])) for v in np.unique(labv))),
        "distinct_f_k_min_max": [int(min(len({r.tobytes() for r in f}) for f in F)),
                                 int(max(len({r.tobytes() for r in f}) for f in F))],
        "gf2_rank_f_k": sorted({int(gf2_rank(f)) for f in F[1:]}),
    }
    reps = np.array([rep_address(l, 256) for l in range(256)])
    h = a >> 8
    hx = h ^ h[reps][a & 255]
    par = np.array([[bin(m & int(x)).count("1") & 1 for x in hx] for m in range(8)], dtype=np.uint8)
    viol, seed, code = [], [], []
    for k in (1, 7, 14):
        f = F[k][:, pay]
        d = f ^ f[reps][a & 255]
        mism = par[:, :, None] ^ d[None, :, :]
        best = mism[:, N:, :].sum(axis=1).argmin(axis=0)
        resid = mism[best, :, np.arange(len(pay))].T
        viol.append(int(resid[N:].any(axis=1).sum()))
        M = np.zeros((256, 6 * 30), dtype=np.uint8)
        for hh in range(6):
            idx = (hh << 8) | np.arange(256)
            ok = idx < A_ROWS
            M[ok, hh * 30:(hh + 1) * 30] = f[idx[ok]]
        seed.append(int(gf2_rank(M)))
        M = np.zeros((93, 16 * 30), dtype=np.uint8)
        for l in range(16):
            idx = (np.arange(93) << 4) | l
            ok = idx < A_ROWS
            M[ok, l * 30:(l + 1) * 30] = f[idx[ok]]
        code.append(int(gf2_rank(M)))
    out["two_body_rows_violating_256class_plus_affine_twist_k1_k7_k14"] = viol
    out["seed_rank_256x180_k1_k7_k14"] = seed
    out["bank_code_rank_93x480_k1_k7_k14"] = code
    g = (F[1][N:, pay].astype(np.int64) << np.arange(30)).sum(axis=1)
    iu = np.triu_indices(len(g), k=1)
    dd = (g[:, None] ^ g[None, :])[iu]
    _, cnt = np.unique(dd, return_counts=True)
    out["equal_difference_pair_coincidences_k1"] = int((cnt * (cnt - 1) // 2).sum())
    out["uniform_expectation_pair_coincidences"] = float(len(dd) ** 2 / 2.0 / 2.0 ** 30)
    return out


def main():
    with np.load(BASE, allow_pickle=False) as d:
        base = {k: np.array(d[k]) for k in d.files}
    words = base["angle_words"].astype(np.int64)
    edges = base["tree_edges"]
    assert words.shape == (A_ROWS, N - 1)
    RECEIPT["inputs_sha256"] = {
        "submission_base_11_127_37.npz": sha256(BASE),
        "FeMoCo76o113e.fcidump": ref.FCIDUMP_SHA256,
        "FeMoCo76o113e.fixed_shifts.npz": ref.FIXED_SHIFTS_SHA256,
        "verify.py": sha256(VER / "verify.py"),
        "scoreinfra/circuits.py": sha256(VER / "scoreinfra" / "circuits.py"),
        "scoreinfra/costs_prepare.py": sha256(VER / "scoreinfra" / "costs_prepare.py"),
        "scoreinfra/dfthc_math.py": sha256(VER / "scoreinfra" / "dfthc_math.py"),
        "scoreinfra/reference.py": sha256(VER / "scoreinfra" / "reference.py"),
    }

    # ---- raw statistics of the cold table --------------------------------------------
    gauge = bool(np.all(((words >> 6) & 1) == ((words >> 5) & 1)))
    f5 = eff_bits(words, 5)
    distinct = [int(len({r.tobytes() for r in (f5[k] ^ (f5[k - 1] if k else 0))})) for k in range(15)]
    RECEIPT["cold_table"] = {"rows": A_ROWS, "angles": N - 1, "brot": BROT,
                             "bit6_equals_bit5_everywhere": gauge,
                             "effective_bits_per_angle": 6 if gauge else 7,
                             "distinct_f_k_values_J5": distinct}
    tlog("cold table: sign-extension gauge", gauge, "| distinct f_k (J=5):", distinct)

    # ---- exact metrics of the unmodified table -----------------------------------------
    m0 = metrics(words, base["W"], base["H2_I"], edges, want_eigs=True)
    eigs = np.array(m0.pop("h1_prime_abs_eigenvalues_sorted_Ha"))
    # one-body rows whose eigenvalue is tiny may be arbitrary: replacing v_j by any unit vector
    # moves sum_j lambda_j v_j v_j^T by at most sqrt(2)|lambda_j| (triangle bound, in mHa)
    tri = 1e3 * np.sqrt(2.0) * np.cumsum(eigs)
    m0["one_body_abs_eigenvalue_quantiles_Ha_min_25_50_75_max"] = [float(x) for x in np.quantile(eigs, [0, .25, .5, .75, 1])]
    m0["one_body_rows_replaceable_within_1mHa_triangle_bound"] = int(np.sum(tri <= 1.0))
    m0["one_body_rows_replaceable_within_5mHa_triangle_bound"] = int(np.sum(tri <= 5.0))
    RECEIPT["metrics_base_unmodified"] = m0
    tlog("BASE metrics", m0)
    cert = cost_model(5, 3817, 82)["score_at_lambda89"]
    assert abs(cert - 267477822.73494348) < 200.0, cert  # the cost model reproduces certified #89

    # ---- certified #89 release table: raw angle statistics only (no compiler code read) ----
    with np.load(C89, allow_pickle=False) as d:
        c89 = {k: np.array(d[k]) for k in d.files}
    w89 = c89["angle_words"].astype(np.int64)
    RECEIPT["inputs_sha256"]["chem_astra89 release/submission.npz"] = sha256(C89)
    m89 = metrics(w89, c89["W"], c89["H2_I"], c89["tree_edges"])
    assert abs(m89["error_2_mHa"] - 19.9274) < 1e-3 and abs(m89["error_1_mHa"] - 19.8321) < 1e-3
    assert abs(m89["lambda_eff"] - LAMBDA_EFF_89) < 1e-5
    RECEIPT["metrics_certified_89_packed_evaluator"] = m89
    tlog("#89 metrics (validates the packed evaluator against BRIEF.md)", m89)
    RECEIPT["table_statistics"] = {"cold_base": table_statistics(words), "certified_89": table_statistics(w89)}
    for k_, v_ in RECEIPT["table_statistics"].items():
        tlog("table statistics", k_, v_)

    # ---- counting floors ---------------------------------------------------------------
    floors = {
        "xor_oracle_35bit": mc_floor(A_ROWS * 35, 11, 35),
        "any_involution_35bit_avg": mc_floor(A_ROWS * 35, 46, 35),
        "xor_oracle_30bit_gauge": mc_floor(A_ROWS * 30, 11, 30),
        "any_involution_30bit_gauge_avg": mc_floor(A_ROWS * 30, 41, 30),
        # every loophole granted: any circuit on (a, y), y as input, and the 5 MSB/gauge bits of
        # every row and batch chosen by the compiler as free advice (2^(5A) choices per batch)
        "any_involution_plus_free_msb_advice_30bit_gauge": mc_floor(A_ROWS * 25, 46, 30),
    }
    assert floors["any_involution_plus_free_msb_advice_30bit_gauge"] > 135
    RECEIPT["counting_floors_ccx_per_loader"] = floors
    tlog("counting floors", floors)

    # ---- cost model ----------------------------------------------------------------------
    cm = {"certified_89_J5_3817_per_pass": cost_model(5, 3817, 82),
          "council_target_J5_135_per_loader": cost_model(5, 15 * 135, 82),
          "counting_floor_incompressible_J5_185_per_loader": cost_model(5, 15 * floors["xor_oracle_30bit_gauge"], 82)}
    # counting floor of the whole score for an incompressible 6-bit-gauge table, any batch size J
    fl = {}
    for J in (4, 5, 6, 7, 8, 10, 13, 15):
        K = -(-(N - 1) // J)
        wk = [min(J, N - 1 - k * J) for k in range(K)]
        tx = sum(mc_floor(A_ROWS * 6 * w, 11, 6 * w) for w in wk)
        ti = sum(mc_floor(A_ROWS * 6 * w, 11 + 6 * w, 6 * w) for w in wk)
        ta = sum(mc_floor(A_ROWS * 5 * w, 11 + 7 * w, 6 * w) for w in wk)
        fl["J%d" % J] = {"K": K, "xor_oracle_ccx_per_pass": tx,
                         "xor_oracle_score_at_lambda89": cost_model(J, tx, 0)["score_at_lambda89"],
                         "any_involution_ccx_per_pass": ti,
                         "any_involution_score_at_lambda89": cost_model(J, ti, 0)["score_at_lambda89"],
                         "any_involution_plus_msb_advice_ccx_per_pass": ta,
                         "any_involution_plus_msb_advice_score_at_lambda89": cost_model(J, ta, 0)["score_at_lambda89"]}
    RECEIPT["counting_floor_by_J_incompressible_table"] = fl
    tlog("counting floors by J (score in M: xor / involution / involution+advice):",
         {k_: (round(v_["xor_oracle_score_at_lambda89"] / 1e6, 1), round(v_["any_involution_score_at_lambda89"] / 1e6, 1),
               round(v_["any_involution_plus_msb_advice_score_at_lambda89"] / 1e6, 1))
          for k_, v_ in fl.items()})
    # what a payload-independent 254-CCX loader would give at larger J (hypothetical, see REPORT)
    for J in (6, 7, 8, 10, 13, 15):
        K = -(-(N - 1) // J)
        cm["hypothetical_payload_independent_254_J%d" % J] = cost_model(J, K * 254, 128 - NSEL - 7 * J)

    # ==================================================================================
    # Gate-level verification (all 1,473 addresses, 64 shots, forward + reverse)
    # ==================================================================================
    a = np.arange(A_ROWS)
    gate = {}

    def twist_tables(E, J, tw_bits, seed):
        """Random sign twist: effective bit 6 of word j toggled by a linear form of tw_bits."""
        if seed is None:  # twist-free member of the family (used for the frozen-weight projection)
            Mb = [{t: np.zeros(J, dtype=np.int64) for t in tw_bits} for _ in E]
        else:
            rng = np.random.default_rng(seed)
            Mb = [{t: rng.integers(0, 2, size=J) for t in tw_bits} for _ in E]
        add = []
        for k in range(len(E)):
            e = np.zeros_like(E[k])
            for t in tw_bits:
                on = ((a >> t) & 1).astype(np.uint8)
                for j in range(J):
                    if Mb[k][t][j]:
                        e[:, 7 * j + 6] ^= on
            add.append(e)
        dM = []
        for k in range(len(E)):
            dM.append({t: [7 * j + 6 for j in range(J)
                           if Mb[k][t][j] ^ (Mb[k - 1][t][j] if k else 0)] for t in tw_bits})
        return add, dM

    def family_a(J, L, seed, decouple=False):
        E = eff_bits(words, J)
        ncls = 1 << L
        reps = np.array([rep_address(l, ncls) for l in range(ncls)])
        Vb = [E[k][reps] for k in range(len(E))]
        add, dM = twist_tables(E, J, list(range(L, NSEL)), seed)
        tables = [Vb[k][a & (ncls - 1)] ^ add[k] for k in range(len(E))]
        if decouple:  # the 76 one-body rows keep their exact cold words
            for k in range(len(E)):
                tables[k][:N] = E[k][:N]
        circs = []
        for k in range(len(E)):
            dV = Vb[k] ^ (Vb[k - 1] if k else 0)
            ob = None
            if decouple:
                f1 = E[k][:N] ^ (E[k - 1][:N] if k else 0)
                ob = {l: nz(f1[l] ^ dV[l]) for l in range(N)}
            circs.append(build_wfu(J, L, [nz(dV[l]) for l in range(ncls)], dM[k], ob))
        return circs, tables

    def family_b(m, seed, use_s):
        J = 5
        E = eff_bits(words, J)
        ctrls = [6, 7][:m]
        nb = 1 << m
        V0b, Vrb = [], []
        for k in range(len(E)):
            def bank(bi):
                reps = np.array([rep_address(l + 64 * bi, 64 * nb) for l in range(64)])
                return E[k][reps]
            v0 = bank(0)
            V0b.append(v0)
            Vrb.append([bank(1 << r) ^ v0 for r in range(m)])
        add, dM = twist_tables(E, J, list(range(6 + m, NSEL)), seed)
        tables, circs = [], []
        for k in range(len(E)):
            e = V0b[k][a & 63] ^ add[k]
            for r in range(m):
                e ^= Vrb[k][r][a & 63] * ((a >> ctrls[r]) & 1).astype(np.uint8)[:, None]
            tables.append(e)
            d0 = V0b[k] ^ (V0b[k - 1] if k else 0)
            dr = [Vrb[k][r] ^ (Vrb[k - 1][r] if k else 0) for r in range(m)]
            circs.append(build_banked(J, [2, 3, 4, 5], [0, 1], ctrls,
                                      [nz(d0[l]) for l in range(64)],
                                      [[set(nz(dr[r][l])) for l in range(64)] for r in range(m)],
                                      dM[k], use_s))
        return circs, tables

    def family_q(nterms, seed):
        """J=5, 128 classes (two-level one-hot, 120 CCX) + sign twist + nterms rank-one terms."""
        J = 5
        E = eff_bits(words, J)
        reps = np.array([rep_address(l, 128) for l in range(128)])
        Vb = [E[k][reps] for k in range(len(E))]
        add, dM = twist_tables(E, J, [7, 8, 9, 10], seed)
        rng = np.random.default_rng(seed + 1000)
        corr = np.zeros_like(E[0])
        tables, circs = [], []
        for k in range(len(E)):
            terms = []
            for _ in range(nterms):
                cb = int(rng.integers(7, 11))
                zmask = rng.integers(0, 2, size=128).astype(bool)
                pat = sorted({7 * int(rng.integers(0, J)) + int(rng.integers(4, 7))
                              for _ in range(int(rng.integers(1, 4)))})
                on = (((a >> cb) & 1) == 1) & zmask[a & 127]
                for i in pat:
                    corr[on, i] ^= 1
                terms.append((cb, {int(l) for l in np.flatnonzero(zmask)}, pat))
            tables.append(Vb[k][a & 127] ^ add[k] ^ corr)
            dV = Vb[k] ^ (Vb[k - 1] if k else 0)
            circs.append(build_banked(J, [3, 4, 5, 6], [0, 1, 2], [], [nz(dV[l]) for l in range(128)],
                                      [], dM[k], True, terms))
        return circs, tables

    def family_c():
        E = eff_bits(words, 5)
        circs = []
        for k in range(len(E)):
            f = E[k] ^ (E[k - 1] if k else 0)
            T = [[nz(f[512 * h + l]) if 512 * h + l < A_ROWS else [] for l in range(512)]
                 for h in range(3)]
            circs.append(build_selectswap(5, T))
        return circs, E

    fam_tables = {}
    for name, maker in (("A_J15_L8_wide_fanout_unary_256cls_twist", lambda: family_a(15, 8, 11)),
                        ("A_J15_L7_wide_fanout_unary_128cls_twist", lambda: family_a(15, 7, 12)),
                        ("A1_J15_L8_256cls_twist_decoupled_one_body", lambda: family_a(15, 8, 16, True)),
                        ("A1_J15_L7_128cls_twist_decoupled_one_body", lambda: family_a(15, 7, 17, True)),
                        ("B_J5_L6_m1_banked_128cls_twist", lambda: family_b(1, 13, True)),
                        ("B_J5_L6_m2_banked_256affine_twist", lambda: family_b(2, 14, False)),
                        ("Q_J5_L7_128cls_twist_plus_15_rank_one_terms", lambda: family_q(15, 15)),
                        ("C_J5_selectswap_arbitrary_real_cold_table", family_c)):
        circs, tables = maker()
        res = verify_family(circs, [real_bits(t) for t in tables], 20261227, name)
        gate[name] = res
        fam_tables[name] = tables
        tlog("VERIFIED", name, "qubits", res["num_qubits"], "CCX/loader", res["toffoli_per_loader"],
             "CCX/pass", res["toffoli_per_pass"])
        if name.startswith("A_J15_L8"):
            # negative controls: the checker must reject a missing phase fix and a missing CX
            for kind, code in (("missing_CZ_IF", CZ_IF_), ("missing_CX", CX_)):
                bad = Circ(15)
                bad.ops = list(circs[0].ops)
                idx = [i for i, op in enumerate(bad.ops) if op[0] == code][len(bad.ops) // 97]
                del bad.ops[idx]
                bad.nbits, bad.peak = circs[0].nbits, circs[0].peak
                try:
                    verify_family([bad] + circs[1:], [real_bits(t) for t in tables], 7, "neg")
                    caught = False
                except AssertionError as ex:
                    caught = str(ex)
                assert caught, "negative control not detected: " + kind
                gate.setdefault("negative_controls", {})[kind] = caught
                tlog("negative control", kind, "->", caught)
        del circs
    # the C family table must be the unmodified cold table
    assert np.array_equal(words_from_real([real_bits(t) for t in fam_tables["C_J5_selectswap_arbitrary_real_cold_table"]], N - 1), words)
    RECEIPT["gate_level"] = gate
    for name, res in gate.items():
        if name != "negative_controls":
            cm[name] = cost_model(res["J"], res["toffoli_per_pass"], res["num_qubits"] - NSEL - 7 * res["J"])
    RECEIPT["cost_model"] = cm
    for k_, v_ in cm.items():
        tlog("cost", k_, {x: (round(y, 1) if isinstance(y, float) else y) for x, y in v_.items()})

    # ==================================================================================
    # Expressivity on the real FeMoCo angles
    # ==================================================================================
    expr = {}
    # (a) rigorous spectral floor: error_2 >= floor(r) for ANY table whose two-body rows span
    #     at most r distinct projectors, and for any R*C <= r (PSD rank-r Eckart-Young).
    Tm = H2.astype(np.float64)
    Tm[:, DIAG] += 0.5 * SP[:, None]
    Tm[DIAG, :] += 0.5 * SP[None, :]
    sm = np.sqrt(MULT)
    Tm *= sm[:, None]
    Tm *= sm[None, :]
    norm_t2 = float(np.sum(Tm * Tm))
    lam = np.linalg.eigvalsh(Tm)
    neg2 = float(np.sum(lam[lam < 0] ** 2))
    pos = np.sort(lam[lam > 0])[::-1]
    tail = np.concatenate([np.cumsum((pos ** 2)[::-1])[::-1], [0.0]])

    def floor_r(r):
        return 1e3 * float(np.sqrt(neg2 + tail[min(r, len(pos))]))

    ranks = [64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 407, 448, 512, 640, 768, 1024, 1397]
    r20 = next(r for r in range(len(pos) + 1) if floor_r(r) <= 20.0)
    expr["spectral_floor_mHa_by_rank"] = {str(r): floor_r(r) for r in ranks}
    expr["spectral_floor_negative_part_mHa"] = 1e3 * float(np.sqrt(neg2))
    expr["min_rank_for_20mHa"] = int(r20)
    expr["target_norm_mHa"] = 1e3 * float(np.sqrt(norm_t2))
    tlog("spectral floors (mHa):", expr["spectral_floor_mHa_by_rank"], "| r20 =", r20,
         "| negative part", expr["spectral_floor_negative_part_mHa"])

    # (b) frozen-weight projections of the cold table on the (twist-free) verified families
    proj = {}
    for name, maker in (("A1_J15_L8_256cls_decoupled", lambda: family_a(15, 8, None, True)),
                        ("A1_J15_L7_128cls_decoupled", lambda: family_a(15, 7, None, True)),
                        ("B_J5_L6_m2_256affine", lambda: family_b(2, None, False)),
                        ("C_arbitrary", family_c)):
        tables = maker()[1]
        w_fam = words_from_real([real_bits(t) for t in tables], N - 1)
        changed = int(np.sum(np.any(w_fam != words, axis=1)))
        # one-body rows are kept exact here ("decoupled one-body bank"); see REPORT for its cost
        w_dec = w_fam.copy()
        w_dec[:N] = words[:N]
        mm = metrics(w_dec, base["W"], base["H2_I"], edges)
        proj[name] = {"rows_changed": changed, "frozen_W_decoupled_one_body": mm}
        tlog("projection", name, "rows changed", changed,
             "e2 %.2f mHa e1 %.2f mHa" % (mm["error_2_mHa"], mm["error_1_mHa"]))
    expr["frozen_weight_projection"] = proj

    # (c) weight-optimal error_2 of class-only shared frames (linear least squares over a free
    #     symmetric coupling G between all class projectors: a lower bound for that frame)
    u_all = dm.reconstruct_u_vectors(words / (1 << (BROT - 1)), edges)
    two = u_all[N:]

    def ls_floor(vecs):
        P = vecs[:, ROWS] * vecs[:, COLS] * sm
        Mg = P @ P.T
        Bm = P @ Tm @ P.T
        ev, Uv = np.linalg.eigh(Mg)
        keep = ev > 1e-9 * ev.max()
        Minv = (Uv[:, keep] / ev[keep]) @ Uv[:, keep].T
        G = Minv @ Bm @ Minv
        return 1e3 * float(np.sqrt(max(norm_t2 - float(np.sum(G * Bm)), 0.0))), int(keep.sum())

    ls = {}
    for ncls in (128, 256, 512):
        reps = np.array([rep_address(l, ncls) for l in range(ncls)])
        ls["classes_%d_rep_frame" % ncls] = ls_floor(u_all[reps])
    ls["all_1397_cold_rows_one_frame"] = ls_floor(two)
    expr["weight_optimal_ls_floor_mHa"] = ls
    tlog("LS floors (mHa, rank):", ls)

    # (d) latent structure of the cold frame: nearest-neighbour overlaps
    ov = np.abs(two @ two.T)
    np.fill_diagonal(ov, 0.0)
    ova = np.abs(two) @ np.abs(two).T
    np.fill_diagonal(ova, 0.0)
    q = [0.5, 0.9, 0.99, 1.0]
    expr["cold_frame_nearest_neighbour"] = {
        "projector_overlap_quantiles_50_90_99_max": [float(x) for x in np.quantile(ov.max(axis=1), q)],
        "sign_free_overlap_quantiles_50_90_99_max": [float(x) for x in np.quantile(ova.max(axis=1), q)],
    }
    tlog("nearest-neighbour overlaps", expr["cold_frame_nearest_neighbour"])

    # (e) the MSB plane is an exact sign symmetry: theta -> theta + pi multiplies the decoded
    #     vector by a diagonal +-1 matrix.  GF(2) rank of the 75 generated sign patterns.
    rng = np.random.default_rng(5)
    th = rng.uniform(0.05, 0.45, size=(1, N - 1))
    u0 = dm.reconstruct_u_vectors(th, edges)[0]
    pats = []
    exact = True
    for i in range(N - 1):
        t2 = th.copy()
        t2[0, i] += 1.0
        u1 = dm.reconstruct_u_vectors(t2, edges)[0]
        exact &= bool(np.allclose(np.abs(u1), np.abs(u0), atol=1e-12))
        pats.append(sum(1 << p for p in range(N) if u1[p] * u0[p] < 0))
    basis = {}
    for v in pats:
        while v:
            hb = v.bit_length() - 1
            if hb in basis:
                v ^= basis[hb]
            else:
                basis[hb] = v
                break
    # slot-uniform MSB patterns (the same word slot j in every batch) that are exact gauge moves
    slot = {}
    for J in (5, 15):
        sums = []
        for j in range(J):
            v = 0
            for i in range(j, N - 1, J):
                v ^= pats[i]
            sums.append(v)
        bs = {}
        rk = 0
        for v in sums:
            while v:
                hb = v.bit_length() - 1
                if hb in bs:
                    v ^= bs[hb]
                else:
                    bs[hb] = v
                    rk += 1
                    break
        slot["J%d" % J] = J - rk
    expr["msb_plane_sign_symmetry"] = {"exact_diagonal_sign_action": exact,
                                       "gf2_rank_of_75_msb_generators": len(basis),
                                       "exact_gauge_relations_per_row": N - 1 - len(basis),
                                       "slot_uniform_patterns_that_are_pure_gauge": slot}
    tlog("MSB sign symmetry", expr["msb_plane_sign_symmetry"])
    RECEIPT["expressivity"] = expr

    RECEIPT["status"] = "complete"
    RECEIPT["wall_time_s"] = round(time.monotonic() - T0, 1)
    try:
        import psutil
        RECEIPT["peak_rss_bytes_at_exit"] = int(psutil.Process().memory_info().peak_wset)
    except Exception:  # pragma: no cover
        RECEIPT["peak_rss_bytes_at_exit"] = None
    (HERE / "receipt.json").write_text(json.dumps(RECEIPT, indent=1), encoding="utf-8")
    tlog("receipt written; peak RSS", RECEIPT["peak_rss_bytes_at_exit"])


if __name__ == "__main__":
    main()
