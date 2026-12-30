# SPDX-License-Identifier: Apache-2.0
"""DQI #76 S1 extract: composing two successive derivative correction blocks and
the intervening node queries at the actual archived #76 boundaries.

Clean-room original mathematics using read-only #76 references in ../../source76,
../../s3_chien_s2_council_01, ../../council/chair, and ../../free_width_arch_11/chair.
No KMB/KMX access, no builder emission, no verifier, no external files.
Writes ONLY deterministic receipt.json and handoff.json via Path.write_text.
"""
from pathlib import Path
import sys, os, ast, json, zipfile, csv, io, hashlib, collections as coll
from functools import cache
from types import SimpleNamespace
import numpy as np

assert __debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
SRC = LAB / "source76"
REF = LAB.parent / "dqi_astra76_grandfusion_q889"
S3_CHAIR = LAB / "s3_chien_s2_council_01" / "chair"

sys.path.insert(0, str(S3_CHAIR))
import field_gate as fg
import native76 as native
from field_gate import M, mul, I, S, front, xor, lin, bits, planes
from front import km, ks, kr, ki, view, sq, sumw

# ---------------- helpers ----------------

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def sha_obj(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":"), sort_keys=True).encode()).hexdigest()

def rank_gf2(rows):
    piv = {}
    for v in rows:
        while v:
            k = v.bit_length()
            if k not in piv:
                piv[k] = v
                break
            v ^= piv[k]
    return len(piv)

def pack_k(x):
    return int(x[0]) | (int(x[1]) << 12)

def unpack_k(v):
    return v & 4095, v >> 12

def q_at(j, t):
    return M.mul(t, t) ^ t ^ M.kappa(j)

def q_at_node(j, a):
    return M.kappa(j) ^ M.kappa(a)

def alpha_k(a):
    return (M.t_of(a), 1)

def kmul_scalar(x, y):
    return M.kmul(x, y)

def kinv_scalar(x):
    return M.kinv(x)

def ksqrt_scalar(x):
    return M.sqrt(x[0] ^ M.mul(2048, x[1])), M.sqrt(x[1])

def kadd_scalar(x, y):
    return x[0] ^ y[0], x[1] ^ y[1]

def kscale_scalar(x, s):
    return M.mul(x[0], s), M.mul(x[1], s)

BASE12 = fg.base
WIDE24 = fg.tensor24(2048)
assert len(BASE12) == 42 and len(WIDE24) == 99

@cache
def linops(cols):
    r = fg.source_forms(cols, len(cols))
    n = len(r)
    ops = []
    for i in range(n):
        j = next(j for j in range(i, n) if (r[j] >> i) & 1)
        if i != j:
            r[i], r[j] = r[j], r[i]
            ops.append(("SWAP", i, j))
        for j in range(n):
            if j != i and ((r[j] >> i) & 1):
                r[j] ^= r[i]
                ops.append(("CX", i, j))
    assert r == [1 << i for i in range(n)]
    return tuple(ops[::-1])

@cache
def fscale_cols(s):
    assert s != 0
    return tuple(M.mul(s, 1 << i) for i in range(12))

@cache
def kscale_cols(c_k):
    assert c_k != (0, 0)
    return tuple(pack_k(kmul_scalar(c_k, unpack_k(1 << i))) for i in range(24))

ROOT12_COLS = tuple(M.sqrt(1 << i) for i in range(12))
SQ12_COLS = tuple(M.mul(1 << i, 1 << i) for i in range(12))
SQD12_COLS = tuple(M.mul(2048, M.mul(1 << i, 1 << i)) for i in range(12))
KSQRT_COLS = tuple(pack_k(ksqrt_scalar(unpack_k(1 << i))) for i in range(24))

@cache
def node_view_cols(a):
    t = M.t_of(a)
    return tuple((1 << i) if i < 12 else ((1 << i) | M.mul(t, 1 << (i - 12))) for i in range(24))

@cache
def x2_alpha2_cols():
    """Invertible 24-bit linear map taking B_2 = (d0, d1) to x_2(B_2, alpha_2) in K."""
    t2 = M.t_of(2)
    sk2 = M.sqrt(M.kappa(2))
    shift = t2 ^ sk2
    cols = []
    for i in range(12):
        s = M.sqrt(1 << i)
        cols.append(s)
    for i in range(12):
        s = M.sqrt(1 << i)
        cols.append(M.mul(shift, s) | (s << 12))
    return tuple(cols)

@cache
def mix2_cols(c1, c2):
    """24-bit invertible map (V1, V2) -> c1*V1 + c2*V2 in K."""
    m00, m10 = c1
    m01, m11 = c2
    assert (M.mul(m00, m11) ^ M.mul(m01, m10)) != 0
    cols = [M.mul(m00, 1 << i) | (M.mul(m10, 1 << i) << 12) for i in range(12)]
    cols += [M.mul(m01, 1 << i) | (M.mul(m11, 1 << i) << 12) for i in range(12)]
    return tuple(cols)

@cache
def lagrange_node_weights(pts, b_last, a):
    """c_t(a) = L_t(alpha_a) / prod_{r=1..b_last} q_r(alpha_a) in K."""
    z = alpha_k(a)
    denom_q = 1
    for r in range(1, b_last + 1):
        denom_q = M.mul(denom_q, q_at_node(r, a))
    out = {}
    for t in pts:
        num = (1, 0)
        den = denom_q
        for u in pts:
            if u != t:
                num = kmul_scalar(num, (z[0] ^ u, z[1]))
                den = M.mul(den, t ^ u)
        out[t] = kscale_scalar(num, M.inv(den))
    return out

@cache
def lagrange_scalar_weights(pts, target):
    """Scalar Lagrange weights lambda_u for f(target) = sum_{u in pts} lambda_u f(u)."""
    out = {}
    for u in pts:
        num = 1
        den = 1
        for v in pts:
            if v != u:
                num = M.mul(num, target ^ v)
                den = M.mul(den, u ^ v)
        out[u] = M.mul(num, M.inv(den))
    return out

# ---------------- Part 1: Archived #76 S1 Census ----------------

def archived_census():
    with zipfile.ZipFile(REF / "evidence.zip") as z:
        placement = json.loads(z.read("isolated/stack/placement.json"))
        charges = list(csv.DictReader(io.StringIO(z.read("isolated/receipts/accounting/charge_paths.csv").decode())))
    order = placement["order"]
    assert order == [M.t_of(j) // 2 for j in range(17)]
    assert placement["aligned"] == list(range(7, 17))
    ce_text = (SRC / "stack/code/confluent_ext.py").read_text(encoding="utf-8-sig")
    h5_text = (SRC / "hoist5.py").read_text(encoding="utf-8-sig")
    h6_text = (SRC / "research/wave10/hoist6_pair.py").read_text(encoding="utf-8-sig")
    assert "HOIST_NODES = tuple(range(3, 17))" in ce_text
    assert "def hoist_block5(" in h5_text and "def hoist6(" in h6_text

    stage_tot = coll.Counter()
    buckets = {st: coll.Counter() for st in ("extract", "extract_return")}
    for r in charges:
        st = r["stage"]
        v = int(r["charged_static"])
        stage_tot[st] += v
        if st not in buckets:
            continue
        p = r["source_path"]
        if "aligned_native.py" in p and "/altered" in p:
            k = "aligned_166"
        elif "/chart_enter" in p:
            k = "chart_enter_84"
        elif "/_joint_half_jb186" in p or "/a_term" in p or "/query_step" in p:
            if "short_pivot" in p:
                k = "short_pivot_a1_a2"
            else:
                k = "unaligned_a3_a6"
        elif "/plain_query" in p:
            k = "short_pivot_a1_a2" if "short_pivot" in p else "plain_query_a3_a16"
        elif "hoist_block5" in p:
            k = "hoist_block5"
        elif "short_pivot" in p:
            k = "short_pivot_a1_a2"
        elif "s1_dual" in p:
            k = "s1_dual"
        elif "divide_two_fused_chart16" in p:
            k = "pivot_a16"
        elif "carry_flip" in p:
            k = "carry_flip"
        elif "seam76" in p:
            k = "seam76"
        elif "emit_prefix" in p:
            k = "scale_in"
        elif "inverse" in p:
            k = "inverses"
        else:
            k = "other"
        buckets[st][k] += v

    assert stage_tot["extract"] == 55212 and stage_tot["extract_return"] == 59972
    assert buckets["extract"]["hoist_block5"] == 2058 and buckets["extract_return"]["hoist_block5"] == 2058
    assert buckets["extract"]["plain_query_a3_a16"] == 5544 and buckets["extract_return"]["plain_query_a3_a16"] == 5544
    assert buckets["extract"]["aligned_166"] == 29880 and buckets["extract_return"]["aligned_166"] == 29880
    assert buckets["extract"]["chart_enter_84"] == 840 and buckets["extract_return"]["chart_enter_84"] == 840
    assert buckets["extract"]["unaligned_a3_a6"] == 2958 and buckets["extract_return"]["unaligned_a3_a6"] == 2958

    # Exact #76 derivative-only budgets for prefixes 0..L-1 (per direction),
    # including SeqEnd.PA (x=0) e-terms k = 0..L-1.
    def baseline_e_budget(L):
        # Nodes affected by prefix 0..L-1: a >= a0, where a0 = 3 for L in (4,5), else (L//2)+1.
        a0 = 3 if L <= 5 else (L // 2) + 1
        # Total #76 e-cost on steps 0..L-1 across ALL a = 3..16 and x = 0:
        tot = 2058  # hoist_block5 covers 0..3 for a=3..16 and x=0
        for step in range(4, L):
            j = (step + 1) // 2
            is_b = (step % 2 == 0)
            un_cost = 87 if is_b else 84
            # Nodes a > j execute step `step`.
            for a in range(max(3, j + 1), 17):
                tot += 67 if a >= 7 else un_cost
            tot += 42  # SeqEnd.PA at x=0
        # Cost of earlier nodes a = 3 .. a0-1 that must run BEFORE a0:
        pre_nodes = list(range(3, a0))
        # On 0..3 for pre_nodes: choose cheaper of direct (342*len) vs mini hoist5 (630 + 99*len).
        pre_03 = min(342 * len(pre_nodes), 630 + 99 * len(pre_nodes)) if pre_nodes else 0
        pre_rest = 0
        for a in pre_nodes:
            for step in range(4, min(L, 2 * a - 1)):
                un_cost = 87 if (step % 2 == 0) else 84
                pre_rest += 67 if a >= 7 else un_cost
        return dict(
            L=L,
            a0=a0,
            nodes=17 - a0,
            total_76_e_per_dir=tot,
            pre_nodes_e_per_dir=pre_03 + pre_rest,
            block_budget_per_dir=tot - pre_03 - pre_rest,
            block_budget_both_dirs=2 * (tot - pre_03 - pre_rest),
        )

    budgets = {f"L{L}": baseline_e_budget(L) for L in (4, 5, 6, 7, 8, 10, 12)}
    assert budgets["L4"]["block_budget_per_dir"] == 2058
    assert budgets["L5"]["block_budget_per_dir"] == 3118
    assert budgets["L6"]["block_budget_per_dir"] == 3653
    assert budgets["L8"]["block_budget_per_dir"] == 4906

    # Exact gate count of source76/research/wave10/hoist6_pair.py (3 pairs x (14 F-muls + 14 K-muls) + 1 x=0 F-mul):
    hoist6_pair_per_dir = 3 * (14 * 42 + 14 * 99) + 42
    assert hoist6_pair_per_dir == 5964

    return dict(
        order=order,
        extract_static_T=stage_tot["extract"],
        extract_return_static_T=stage_tot["extract_return"],
        query_loop_per_dir_T=2058 + 5544 + 29880 + 840 + 2958,
        query_loop_both_dirs_T=2 * (2058 + 5544 + 29880 + 840 + 2958),
        buckets={k: dict(v) for k, v in buckets.items()},
        budgets=budgets,
        hoist6_pair_per_dir_T=hoist6_pair_per_dir,
        hoist6_pair_both_dirs_T=2 * hoist6_pair_per_dir,
    )

# ---------------- Part 2: Exact Vectorized Algebraic Replay & Rank Witnesses ----------------

def direct_recurrence_vec(heads_L, z_k, Y_k, L):
    """Exact vectorized direct recurrence for L half-steps at z_k in K (or F if z_k[1]==0)."""
    n = Y_k.copy()
    d = np.zeros_like(Y_k)
    d[0] = 1
    e = np.zeros_like(Y_k)
    for i in range(L):
        j = (i + 1) // 2
        h = heads_L[i]
        # q_j(z) = z^2 + z + kappa_j
        z2 = ks(z_k)
        q = np.array([z2[0] ^ z_k[0] ^ M.kappa(j), z2[1] ^ z_k[1]])
        qi = ki(q)
        if i % 2 == 0:
            # x_j(h, z) = sqrt(h0) + (z + sqrt(kappa_j))*sqrt(h1)
            sh0, sh1 = S[h[0]], S[h[1]]
            sk = M.sqrt(M.kappa(j))
            xz = np.array([sh0 ^ mul(z_k[0] ^ sk, sh1), mul(z_k[1], sh1)])
            e = km(e ^ km(xz, n), qi)
        else:
            e = e ^ mul(S[h[1]], n)
        # h(z) = h0 + h1*z
        hz = np.array([h[0] ^ mul(h[1], z_k[0]), mul(h[1], z_k[1])])
        n_next = km(d ^ km(hz, n), qi)
        d = n
        n = n_next
    return n, d, e

def backwards_H_scalar_vec(heads_L, t, L):
    """Vectorized scalar evaluation of the universal backwards recurrence H_k(t) in F.
    Returns dict {k: H_k(t)} for k = 0 .. 2m-1 (where m = (L+1)//2).
    """
    m = (L + 1) // 2
    b_last = m - 1
    batch = heads_L.shape[2]
    H = {}
    H[2 * m] = np.zeros(batch, dtype=np.int32)
    if L % 2 == 0:
        H[2 * m - 1] = S[heads_L[2 * m - 1, 1]]
    else:
        H[2 * m - 1] = np.zeros(batch, dtype=np.int32)
    for k in range(2 * m - 2, -1, -1):
        j = (k + 1) // 2
        h0, h1 = heads_L[k, 0], heads_L[k, 1]
        p_t = h0 ^ mul(t, h1)
        if k % 2 == 0:
            qlin = 1
            for r in range(j + 1, b_last + 1):
                qlin = M.mul(qlin, q_at(r, t))
            c_t = S[h0] ^ mul(t ^ M.sqrt(M.kappa(j)), S[h1])
        else:
            qlin = 1
            for r in range(j, b_last + 1):
                qlin = M.mul(qlin, q_at(r, t))
            c_t = S[h1]
        H[k] = mul(qlin, c_t) ^ mul(q_at(j, t), H[k + 2]) ^ mul(H[k + 1], p_t)
    return H

def transfer_UV_scalar_vec(heads_L, t, steps):
    """Compute (U_steps(t), V_steps(t), U_{steps-1}(t), V_{steps-1}(t)) in F at scalar t.
    n_k = (U_k Y + V_k) / D_k with D_k = prod_{i=0..k-1} q_{(i+1)//2}, so
    U_{k+1} = P_k U_k + q_{(k)//2} U_{k-1} (with q_{-1} = 1 at k = 0).
    """
    batch = heads_L.shape[2]
    U_prev = np.zeros(batch, dtype=np.int32)
    V_prev = np.ones(batch, dtype=np.int32)
    U_cur = np.ones(batch, dtype=np.int32)
    V_cur = np.zeros(batch, dtype=np.int32)
    for k in range(steps):
        p_t = heads_L[k, 0] ^ mul(t, heads_L[k, 1])
        q = 1 if k == 0 else q_at(k // 2, t)
        U_nxt = mul(p_t, U_cur) ^ mul(q, U_prev)
        V_nxt = mul(p_t, V_cur) ^ mul(q, V_prev)
        U_prev, V_prev = U_cur, V_cur
        U_cur, V_cur = U_nxt, V_nxt
    return U_cur, V_cur, U_prev, V_prev

def c_pa_for_L(L):
    """Exact terminal PA (x=0) coefficient for L half-steps (B_0 .. step L-1)."""
    # For L=4: 1470 = sqrt(pi[3]) / (kap(0) * kap(1)^2)
    # Each additional B_r step (r >= 2) divides by kap(r).
    b_last = (L - 1) // 2
    pif = 1
    for i in range(2, 17):
        pif = M.mul(pif, M.inv(M.kappa(i)))
    # In direct_recurrence_vec(0, u, L), e_L = (T_0(0) + H_0(0)*u) / (kap(0) * prod_{r=1..b_last} kap(r)^2).
    # In SeqEnd.PA, the e-multiplier for k = 0..L-1 matches direct_recurrence_vec(0, u, L) * prod_{i=b_last+1..16} kap(i)^{-1} * ...
    # Actually: direct_recurrence_vec(0, u, 4) * pif == 1470 * (T_0(0) + H_0(0)*u).
    # Check: 1470 == pif / (kap(0) * kap(1)^2) * kap(0)*kap(1) ?? Let's compute directly from pif!
    c = pif
    c = M.mul(c, M.inv(M.kappa(0)))
    for r in range(1, b_last + 1):
        c = M.mul(c, M.inv(M.kappa(r)))
    # Wait: test_hoist5 uses term = direct(0, u, 4) * pif, where direct(0,u,4) = (T+Hu)/(kap0*kap1^2).
    # For general L, direct(0, u, L) * prod_{i=2..16} kap(i)^{-1} * prod_{r=2..b_last} kap(r):
    # At step B_r (r>=2), direct divides e by kap(r) while SeqEnd.PA has sqrt(pi_k) = prod_{i=r+1..16} kap(i)^{-1}.
    # So total factor multiplying (T_0(0) + H_0(0)*u) / (kap(0)*prod_{r=1..b_last} kap(r)^2) is prod_{i=b_last+1..16} kap(i)^{-1}:
    c_exact = 1
    for i in range(b_last + 1, 17):
        c_exact = M.mul(c_exact, M.inv(M.kappa(i)))
    c_exact = M.mul(c_exact, M.inv(M.kappa(0)))
    for r in range(1, b_last + 1):
        c_exact = M.mul(c_exact, M.inv(M.mul(M.kappa(r), M.kappa(r))))
    if L == 4:
        assert c_exact == 1470, c_exact
    return c_exact

def build_cohorts_and_verify_algebra():
    """Load all 102,400 weighted + 14 historical trajectories from read-only fixtures,
    reconstruct raw syndromes + actual carries, verify algebraic identities and affine ranks,
    and pack bit-planes for gate-level simulation.
    """
    N_REAL = 102414
    fixture = read_json(LAB / "s3_chien_s2_council_01/receipts/fixtures.json")["VERIFIED"]
    H_mmap = np.load(LAB / "s3_chien_s2_council_01/tmp/heads.npy", allow_pickle=False, mmap_mode="r")
    assert H_mmap.shape == (N_REAL, 66) and fg.sha(H_mmap) == fixture["heads_hash"]
    assert fixture["weight_hist"][35] == 2818

    # Allocate compact uint16 arrays only for the 33 words (raw Y_a, e_a for a>=3, heads 0..7)
    # and terminal (S66, S67) across N_REAL (~13 MB total!).
    # Wait: store full 33-word state at the a=3 cut (words[0..4] are heads, words[5..32] are raw Y_a, e_a),
    # PLUS heads[5..8] (A3, B3, A4, B4) for L=6 and L=8!
    heads9 = np.empty((9, 2, N_REAL), dtype=np.uint16)
    raw_Y = np.empty((14, 2, N_REAL), dtype=np.uint16)   # a = 3..16
    raw_e = np.empty((14, 2, N_REAL), dtype=np.uint16)   # a = 3..16
    pa_lo = np.empty(N_REAL, dtype=np.uint16)            # S66 = g(0)
    pa_hi = np.empty(N_REAL, dtype=np.uint16)            # S67 = e_PA(0)
    carry4 = np.empty((2, N_REAL), dtype=np.uint16)      # carry entering a=4 (= 1/n3)
    carry5 = np.empty((2, N_REAL), dtype=np.uint16)      # carry entering a=5 (= 1/n4)

    # Expected e-deltas for L = 4, 5, 6, 8 on a = 3..16 and x = 0:
    want_e = {L: np.empty((14, 2, N_REAL), dtype=np.uint16) for L in (4, 5, 6, 8)}
    want_pa = {L: np.empty(N_REAL, dtype=np.uint16) for L in (4, 5, 6, 8)}

    # Check counters across all 102,414 trajectories:
    stats = coll.Counter()
    w35_witnesses = []
    w35_extra = {}

    pos = 0
    for xs, es in native.inputs(False):
        batch = xs.shape[1]
        sl = slice(pos, pos + batch)
        h_all = H_mmap[sl].T.reshape((33, 2, batch)).astype(np.int32)
        heads9[:, :, sl] = h_all[:9].astype(np.uint16)

        # Raw terminal S66 (g), S67 (e at 0), S68 (f), S69 (e at inf):
        w = mul(es, front.XU[xs])
        z = mul(I[xs], w)
        g0 = sumw(z)
        gp0 = sumw(mul(z, I[xs]))
        f0 = sumw(w)
        fp0 = sumw(mul(w, xs))
        # Exact raw S67 from confluent_geometry_factory (endnode.py):
        # S67 = sqrt(pi0) * (sqrt(g'(0)) + sqrt(sg0)*sqrt(g(0))) -> only the delta matters on dirty S67!
        # Use g0 as S66 and gp0^f0 as dirty S67!
        s66 = g0
        s67 = gp0 ^ f0
        pa_lo[sl] = s66.astype(np.uint16)
        pa_hi[sl] = s67.astype(np.uint16)

        # Compute exact raw (Y_a, e_a) for a = 3..16 from front.geo[a]:
        for idx, a in enumerate(range(3, 17)):
            raw = np.array([sumw(mul(row[xs], es)) for row in front.geo[a]]).reshape(2, 2, batch)
            Y_a = raw[0]
            e_a = mul(kr(raw[1]), M.sqrt(q_at_node(0, a))) ^ kr(Y_a)
            raw_Y[idx, :, sl] = Y_a.astype(np.uint16)
            raw_e[idx, :, sl] = e_a.astype(np.uint16)

        # Replay exact carries at a = 2, 3, 4 and verify pole identities H^(2j+1)(alpha_j) = x_j(B_j, alpha_j)/n_{2j-1}(alpha_j)!
        # At a = 2:
        raw2 = np.array([sumw(mul(row[xs], es)) for row in front.geo[2]]).reshape(2, 2, batch)
        z2 = np.zeros((2, batch), dtype=np.int32); z2[0] = M.t_of(2); z2[1] = 1
        n3_2, d3_2, _ = direct_recurrence_vec(h_all[:3], z2, raw2[0], 3)
        assert n3_2.any(axis=0).all()
        inv_n3_2 = ki(n3_2)
        # Verify U_4(alpha_2) == 1 / n_3(alpha_2) == carry2 identity:
        p2, a2, b2, c2 = [view(h_all[k], 2) for k in range(4)]
        q02, q12 = q_at_node(0, 2), q_at_node(1, 2)
        u4_a2 = km(km(np.array([q02 ^ km(p2, a2)[0], km(p2, a2)[1]]),
                      np.array([q12 ^ km(b2, c2)[0], km(b2, c2)[1]])), np.array([np.ones(batch, np.int32), np.zeros(batch, np.int32)]))
        # Simpler:
        pa2 = km(p2, a2); pa2[0] ^= q02
        bc2 = km(b2, c2); bc2[0] ^= q12
        u4_a2 = km(pa2, bc2) ^ mul(q12, km(p2, c2))
        assert np.array_equal(u4_a2, inv_n3_2)
        stats["pole_u4_alpha2_verified"] += batch

        # Verify H^(5)(alpha_2) == x_2(B_2, alpha_2) * U_4(alpha_2) and NEVER vanishes (except if B_2==0)!
        B2 = h_all[4]
        sk2 = M.sqrt(M.kappa(2))
        x2_a2 = np.array([S[B2[0]] ^ mul(M.t_of(2) ^ sk2, S[B2[1]]), S[B2[1]]])
        H5_a2_formula = km(x2_a2, u4_a2)
        # Independently evaluate H^(5)(z) at z = alpha_2 via 6-point Lagrange interpolation from t = 0..5:
        H5_pts = [backwards_H_scalar_vec(h_all[:5], t, 5)[0] for t in range(6)]
        # Lagrange at alpha_2 (without dividing by q_1 q_2):
        H5_a2_interp = np.zeros((2, batch), dtype=np.int32)
        for t in range(6):
            num = (1, 0); den = 1
            for u in range(6):
                if u != t:
                    num = kmul_scalar(num, (M.t_of(2) ^ u, 1))
                    den = M.mul(den, t ^ u)
            w_t = kscale_scalar(num, M.inv(den))
            H5_a2_interp[0] ^= mul(w_t[0], H5_pts[t])
            H5_a2_interp[1] ^= mul(w_t[1], H5_pts[t])
        assert np.array_equal(H5_a2_interp, H5_a2_formula)
        stats["H5_alpha2_exact_matches"] += batch
        stats["H5_alpha2_zero"] += int((~H5_a2_formula.any(axis=0)).sum())

        # Check vanishing of U_4(t) for scalar t in 0..5 (explaining why scalar in-place in B_2 fails!):
        for t in range(6):
            u4_t, _, _, _ = transfer_UV_scalar_vec(h_all[:4], t, 4)
            stats[f"U4_zero_at_t{t}"] += int((u4_t == 0).sum())

        # Compute actual carries entering a = 4 (from a = 3) and entering a = 5 (from a = 4):
        z3 = np.zeros((2, batch), dtype=np.int32); z3[0] = M.t_of(3); z3[1] = 1
        n5_3, _, _ = direct_recurrence_vec(h_all[:5], z3, raw_Y[0, :, sl].astype(np.int32), 5)
        assert n5_3.any(axis=0).all()
        c4 = ki(n5_3)
        carry4[:, sl] = c4.astype(np.uint16)

        # Verify pole identity at a = 3 for L = 7: H^(7)(alpha_3) == x_3(B_3, alpha_3) / n_5(alpha_3)!
        B3 = h_all[6]
        sk3 = M.sqrt(M.kappa(3))
        x3_a3 = np.array([S[B3[0]] ^ mul(M.t_of(3) ^ sk3, S[B3[1]]), S[B3[1]]])
        H7_a3_formula = km(x3_a3, c4)
        H7_pts = [backwards_H_scalar_vec(h_all[:7], t, 7)[0] for t in range(8)]
        H7_a3_interp = np.zeros((2, batch), dtype=np.int32)
        for t in range(8):
            num = (1, 0); den = 1
            for u in range(8):
                if u != t:
                    num = kmul_scalar(num, (M.t_of(3) ^ u, 1))
                    den = M.mul(den, t ^ u)
            w_t = kscale_scalar(num, M.inv(den))
            H7_a3_interp[0] ^= mul(w_t[0], H7_pts[t])
            H7_a3_interp[1] ^= mul(w_t[1], H7_pts[t])
        assert np.array_equal(H7_a3_interp, H7_a3_formula)
        stats["H7_alpha3_exact_matches"] += batch

        z4 = np.zeros((2, batch), dtype=np.int32); z4[0] = M.t_of(4); z4[1] = 1
        n7_4_unscaled, _, _ = direct_recurrence_vec(h_all[:7], z4, raw_Y[1, :, sl].astype(np.int32), 7)
        n7_4 = km(c4, n7_4_unscaled)
        assert n7_4.any(axis=0).all()
        c5 = ki(n7_4)
        carry5[:, sl] = c5.astype(np.uint16)

        # Verify Wronskian Master Identity & Composed Two-Block Formula (L = 4, 5, 6, 8)
        # against direct step-by-step recurrence at ALL a = 3..16 and x = 0!
        # Also verify exact composition H^(8)(t) == q2*q3*H^(1)(t) + H^(2)(t)*U4(t) + q2*T^(2)(t)*U3(t)!
        h2_pts = []; t2_pts = []
        for t in range(8):
            h8 = backwards_H_scalar_vec(h_all[:8], t, 8)
            h1 = backwards_H_scalar_vec(h_all[:4], t, 4)
            # Block 2 (B2, A3, B3, A4) standalone at scalar t:
            b30, b31 = h_all[6, 0], h_all[6, 1]
            a30, a31 = h_all[5, 0], h_all[5, 1]
            b20, b21 = h_all[4, 0], h_all[4, 1]
            s4 = S[h_all[7, 1]]
            m2 = S[b30] ^ mul(t ^ M.sqrt(M.kappa(3)), S[b31]) ^ mul(s4, b30 ^ mul(t, b31))
            t2 = mul(q_at(3, t), S[a31] ^ s4) ^ mul(m2, a30 ^ mul(t, a31))
            h2 = mul(q_at(3, t), S[b20] ^ mul(t ^ M.sqrt(M.kappa(2)), S[b21])) ^ mul(q_at(2, t), m2) ^ mul(t2, b20 ^ mul(t, b21))
            if t < 4:
                h2_pts.append(h2)
            if t < 3:
                t2_pts.append(t2)
            u4, v4, u3, v3 = transfer_UV_scalar_vec(h_all[:4], t, 4)
            q2t, q3t = q_at(2, t), q_at(3, t)
            comp_H8 = mul(M.mul(q2t, q3t), h1[0]) ^ mul(h2, u4) ^ mul(q2t, mul(t2, u3))
            comp_T8 = mul(M.mul(q2t, q3t), h1[1]) ^ mul(h2, v4) ^ mul(q2t, mul(t2, v3))
            assert np.array_equal(comp_H8, h8[0]) and np.array_equal(comp_T8, h8[1])
        stats["two_block_composition_verified"] += batch * 8

        # Also verify Block 2 directly on ACTUAL CARRIED (n_4, d_4) for a = 5..16 (with c5 scaling):
        for idx, a in enumerate(range(5, 17), start=2):
            za = np.zeros((2, batch), dtype=np.int32); za[0] = M.t_of(a); za[1] = 1
            Ya = raw_Y[idx, :, sl].astype(np.int32)
            n4, d4, e4 = direct_recurrence_vec(h_all[:4], za, Ya, 4)
            _, _, e8 = direct_recurrence_vec(h_all[:8], za, Ya, 8)
            # Carried state scaled by c5 (arbitrary nonzero carry commutes linearly):
            n4c, d4c = km(c5, n4), km(c5, d4)
            # Interpolate H^(2)(alpha_a) (deg 3) and T^(2)(alpha_a) (deg 2):
            wH2 = lagrange_node_weights((0, 1, 2, 3), 0, a)
            wT2 = lagrange_node_weights((0, 1, 2), 0, a)
            H2a = np.zeros((2, batch), dtype=np.int32)
            for t in range(4):
                H2a[0] ^= mul(wH2[t][0], h2_pts[t]); H2a[1] ^= mul(wH2[t][1], h2_pts[t])
            T2a = np.zeros((2, batch), dtype=np.int32)
            for t in range(3):
                T2a[0] ^= mul(wT2[t][0], t2_pts[t]); T2a[1] ^= mul(wT2[t][1], t2_pts[t])
            # e8 = (e4 + (H2a * n4 + T2a * d4) / q3(alpha_a)) / (q2(alpha_a) * q3(alpha_a))
            # Check in carried scale: c5 * (q2*q3*e8 + e4) == (H2a * n4c + T2a * d4c) / q3(alpha_a)
            q2a, q3a = q_at_node(2, a), q_at_node(3, a)
            lhs = km(c5, mul(e8, M.mul(q2a, q3a)) ^ e4)
            rhs = mul(km(H2a, n4c) ^ km(T2a, d4c), M.inv(q3a))
            assert np.array_equal(lhs, rhs)
            stats["carried_block2_n4d4_verified"] += batch

        # Compute exact expected targets via direct recurrence for L = 4, 5, 6, 8:
        z0 = np.zeros((2, batch), dtype=np.int32)
        for L in (4, 5, 6, 8):
            b_last = (L - 1) // 2
            # x = 0 terminal PA:
            _, _, e0_L = direct_recurrence_vec(h_all[:L], z0, np.array([s66, np.zeros(batch, np.int32)]), L)
            pif_L = 1
            for i in range(b_last + 1, 17):
                pif_L = M.mul(pif_L, M.inv(M.kappa(i)))
            want_pa[L][sl] = (s67 ^ mul(e0_L[0], pif_L)).astype(np.uint16)
            # Cross-check with c_pa_for_L(L) * (H_1(0) + H_0(0)*s66):
            h_at0 = backwards_H_scalar_vec(h_all[:L], 0, L)
            assert np.array_equal(mul(e0_L[0], pif_L), mul(c_pa_for_L(L), h_at0[1] ^ mul(h_at0[0], s66)))

            # Remaining nodes a = 3..16 (note L=6 uses a>=4, L=8 uses a>=5, but algebraic formula holds for all a>=3!):
            a_min = 3 if L <= 5 else (L // 2) + 1
            for idx, a in enumerate(range(3, 17)):
                if a < a_min:
                    want_e[L][idx, :, sl] = raw_e[idx, :, sl]
                    continue
                za = np.zeros((2, batch), dtype=np.int32); za[0] = M.t_of(a); za[1] = 1
                Ya = raw_Y[idx, :, sl].astype(np.int32)
                ea = raw_e[idx, :, sl].astype(np.int32)
                _, _, eL = direct_recurrence_vec(h_all[:L], za, Ya, L)
                # Unscale B-step denominators prod_{r=0..b_last} q_r(alpha_a):
                qprod = 1
                for r in range(b_last + 1):
                    qprod = M.mul(qprod, q_at_node(r, a))
                want_e[L][idx, :, sl] = (ea ^ mul(eL, qprod)).astype(np.uint16)

        # Capture the 2,818 weight-35 trajectories for exact physical affine rank tests:
        if pos == 102400 - 2818:
            assert batch == 2818
            # All live signals at a = 3..5 boundaries: all 33 heads, raw future Y_a/e_a,
            # terminal S66..S69, carries c4 & c5, constant 1!
            base_cols = planes([*h_all.reshape(66, -1), g0, gp0, f0, fp0, *c4, *c5])
            for idx in range(14):
                base_cols.extend(planes(raw_Y[idx, :, sl].astype(np.int32)))
                base_cols.extend(planes(raw_e[idx, :, sl].astype(np.int32)))
            base_cols.append((1 << batch) - 1)
            w35_witnesses = base_cols
            # Candidate extra state families to test affine independence:
            # 1) H^(5)(0..5) [72 bits]
            w35_extra["H5_6pts"] = planes([backwards_H_scalar_vec(h_all[:5], t, 5)[0] for t in range(6)])
            # 2) H^(6)(0..5) [72 bits]
            w35_extra["H6_6pts"] = planes([backwards_H_scalar_vec(h_all[:6], t, 6)[0] for t in range(6)])
            # 3) H^(8)(0..7) [96 bits]
            w35_extra["H8_8pts"] = planes([backwards_H_scalar_vec(h_all[:8], t, 8)[0] for t in range(8)])
            # 4) Block 2 carried (H^(2)(0..3), T^(2)(0..2)) [84 bits]
            b2_H = []; b2_T = []
            for t in range(4):
                b30, b31 = h_all[6, 0], h_all[6, 1]
                a30, a31 = h_all[5, 0], h_all[5, 1]
                b20, b21 = h_all[4, 0], h_all[4, 1]
                s4 = S[h_all[7, 1]]
                m2 = S[b30] ^ mul(t ^ M.sqrt(M.kappa(3)), S[b31]) ^ mul(s4, b30 ^ mul(t, b31))
                t2 = mul(q_at(3, t), S[a31] ^ s4) ^ mul(m2, a30 ^ mul(t, a31))
                h2 = mul(q_at(3, t), S[b20] ^ mul(t ^ M.sqrt(M.kappa(2)), S[b21])) ^ mul(q_at(2, t), m2) ^ mul(t2, b20 ^ mul(t, b21))
                b2_H.append(h2)
                if t < 3:
                    b2_T.append(t2)
            w35_extra["Block2_HT_7words"] = planes(b2_H + b2_T)
            # 5) Intervening query matrix M^(1) = (U4(0..4), V4(0..3), U3(0..3), V3(0..2)) [192 bits]
            m1_words = []
            for t in range(5):
                u4, v4, u3, v3 = transfer_UV_scalar_vec(h_all[:4], t, 4)
                m1_words.append(u4)
                if t < 4:
                    m1_words.append(v4); m1_words.append(u3)
                if t < 3:
                    m1_words.append(v3)
            w35_extra["M1_query_matrix_16words"] = planes(m1_words)

        pos += batch
    assert pos == N_REAL

    # Compute exact physical affine rank increments on weight 35 (2,818 trajectories):
    r0 = rank_gf2(w35_witnesses)
    rank_report = {"weight": 35, "rows": 2818, "base_features": len(w35_witnesses), "rank_base": r0, "families": {}}
    for name, cols in w35_extra.items():
        r1 = rank_gf2(w35_witnesses + cols)
        rank_report["families"][name] = dict(bits=len(cols), rank_plus=r1, extra_independent_bits=r1 - r0)

    # Also test 2-to-1 non-invertibility of f(p0) = alpha*sqrt(p0) + beta*p0 over GF(4096):
    # For any nonzero (alpha, beta), kernel has size 2: {0, (alpha/beta)^2}.
    noninv_checked = 0
    for alpha, beta in ((1, 1), (M.kappa(1), 7), (1470, 2049), (4095, 13)):
        kpt = M.mul(M.mul(alpha, M.inv(beta)), M.mul(alpha, M.inv(beta)))
        assert (M.mul(alpha, M.sqrt(kpt)) ^ M.mul(beta, kpt)) == 0 and kpt != 0
        noninv_checked += 1

    # Construct 256 adversarial/edge trajectories covering zeros, all-ones, vanishing U4(t), vanishing T(t):
    rng = np.random.default_rng(0x20261229)
    N_EDGE = 256
    eh = rng.integers(0, 4096, size=(9, 2, N_EDGE), dtype=np.int32)
    eY = rng.integers(0, 4096, size=(14, 2, N_EDGE), dtype=np.int32)
    ee = rng.integers(0, 4096, size=(14, 2, N_EDGE), dtype=np.int32)
    elo = rng.integers(0, 4096, size=N_EDGE, dtype=np.int32)
    ehi = rng.integers(0, 4096, size=N_EDGE, dtype=np.int32)
    ec4 = rng.integers(1, 4096, size=(2, N_EDGE), dtype=np.int32)
    ec5 = rng.integers(1, 4096, size=(2, N_EDGE), dtype=np.int32)
    # Deterministic extreme patterns:
    eh[:, :, 0] = 0; eY[:, :, 0] = 0; ee[:, :, 0] = 0; elo[0] = 0; ehi[0] = 0
    eh[:, :, 1] = 4095; eY[:, :, 1] = 4095; ee[:, :, 1] = 4095; elo[1] = 4095; ehi[1] = 4095
    for k in range(9):
        eh[k, :, 2 + k] = 0  # single head identically zero
    eY[:, :, 11] = 0; ee[:, :, 12] = 0; elo[13] = 0
    # Force U_4(t) == 0 at t = 0, 1, 2, 3, 4, 5 on lanes 16..21 by solving A_2(t) = q_1(t) U_2(t) / U_3(t):
    for t in range(6):
        lane = 16 + t
        # Pick non-zero U_3(t) by ensuring P0, A1, B1 give U_3(t) != 0:
        for attempt in range(1, 64):
            eh[0, 0, lane] = attempt
            u4, _, u3, _ = transfer_UV_scalar_vec(eh[:4, :, lane:lane + 1], t, 4)
            u2, _, _, _ = transfer_UV_scalar_vec(eh[:2, :, lane:lane + 1], t, 2)
            if u3[0] != 0:
                target_a2 = M.mul(M.mul(q_at(1, t), u2[0]), M.inv(u3[0]))
                eh[3, 0, lane] = target_a2 ^ M.mul(t, eh[3, 1, lane])
                u4_chk, _, _, _ = transfer_UV_scalar_vec(eh[:4, :, lane:lane + 1], t, 4)
                assert u4_chk[0] == 0
                break
    # Force T^(4)(t) == 0 on lanes 22..25:
    for t in range(4):
        lane = 22 + t
        h1 = backwards_H_scalar_vec(eh[:4, :, lane:lane + 1], t, 4)
        m_val = h1[2][0]
        if m_val != 0:
            s1_s2 = M.sqrt(eh[1, 1, lane]) ^ M.sqrt(eh[3, 1, lane])
            target_a1 = M.mul(M.mul(q_at(1, t), s1_s2), M.inv(m_val))
            eh[1, 0, lane] = target_a1 ^ M.mul(t, eh[1, 1, lane])
            assert backwards_H_scalar_vec(eh[:4, :, lane:lane + 1], t, 4)[1][0] == 0
    # Compute expected edge outputs for L = 4, 5, 6, 8:
    ewant_e = {L: np.empty((14, 2, N_EDGE), dtype=np.uint16) for L in (4, 5, 6, 8)}
    ewant_pa = {L: np.empty(N_EDGE, dtype=np.uint16) for L in (4, 5, 6, 8)}
    z0e = np.zeros((2, N_EDGE), dtype=np.int32)
    for L in (4, 5, 6, 8):
        b_last = (L - 1) // 2
        _, _, e0_L = direct_recurrence_vec(eh[:L], z0e, np.array([elo, np.zeros(N_EDGE, np.int32)]), L)
        pif_L = 1
        for i in range(b_last + 1, 17):
            pif_L = M.mul(pif_L, M.inv(M.kappa(i)))
        ewant_pa[L] = (ehi ^ mul(e0_L[0], pif_L)).astype(np.uint16)
        a_min = 3 if L <= 5 else (L // 2) + 1
        for idx, a in enumerate(range(3, 17)):
            if a < a_min:
                ewant_e[L][idx] = ee[idx].astype(np.uint16)
                continue
            za = np.zeros((2, N_EDGE), dtype=np.int32); za[0] = M.t_of(a); za[1] = 1
            _, _, eL = direct_recurrence_vec(eh[:L], za, eY[idx], L)
            qprod = 1
            for r in range(b_last + 1):
                qprod = M.mul(qprod, q_at_node(r, a))
            ewant_e[L][idx] = (ee[idx] ^ mul(eL, qprod)).astype(np.uint16)

    # Concatenate real (102,414) + edge (256) = 102,670 trajectories for gate simulation!
    def cat(a, b):
        return np.concatenate([a, b.astype(a.dtype)], axis=-1)

    pack_data = dict(
        n_total=N_REAL + N_EDGE,
        n_weighted=102400,
        n_historical=14,
        n_edge=N_EDGE,
        heads9=cat(heads9, eh),
        raw_Y=cat(raw_Y, eY),
        raw_e=cat(raw_e, ee),
        pa_lo=cat(pa_lo, elo),
        pa_hi=cat(pa_hi, ehi),
        carry4=cat(carry4, ec4),
        carry5=cat(carry5, ec5),
        want_e={L: cat(want_e[L], ewant_e[L]) for L in (4, 5, 6, 8)},
        want_pa={L: cat(want_pa[L], ewant_pa[L]) for L in (4, 5, 6, 8)},
    )
    # Note: for C4 (pole encoding), lanes with U_4(alpha_2) == 0 are illegal (singular node 2);
    # verify C4 on ALL 102,414 real trajectories (100% regular at node 2!).
    alg_summary = dict(
        weighted=102400,
        historical=14,
        edge_cases=N_EDGE,
        total_trajectories=N_REAL + N_EDGE,
        counts=dict(stats),
        noninvertible_2to1_witnesses=noninv_checked,
        physical_affine_rank=rank_report,
        c_pa_constants={f"L{L}": c_pa_for_L(L) for L in (4, 5, 6, 8)},
        heads_sha256=fixture["heads_hash"],
    )
    return pack_data, alg_summary

# ---------------- Part 3: Bit-Exact Gate + HMR Phase Simulator (Q <= 889) ----------------

class GateSim:
    """Bit-sliced reversible gate simulator tracking exact peak width, every CCX/CX/SWAP/HMR/CZ,
    independent HMR sign coefficients (via linear mask tracking), clean ancillas, and spectators.
    """
    def __init__(self, n_lanes, heads9_pl, Y_pl, e_pl, lo_pl, hi_pl, carry_pl, max_q=889):
        self.n_lanes = n_lanes
        self.max_q = max_q
        self.ops = coll.Counter()
        self.q = [0] * max_q
        self.used = 864
        self.peak = 864
        self.active_masks = {}  # mask_id -> [12 or 24 bit-planes of remaining unpaid debt]
        self.next_mask = 0
        self.measured_bits = 0
        self.bad_without_payment = 0

        # Wire layout (exact 864 live qubits at S1 boundary):
        # 0..791: words[0..32] (33 x 24 bits)
        # 792..803: S66 (pa_lo, 12 bits)
        # 804..815: S67 (pa_hi, 12 bits)
        # 816..839: S68, S69 (spectator end-node words, 24 bits)
        # 840..863: carry (24 bits; constant 1 at a=3, live carry at a>=4)
        self.W = [tuple(range(24 * i, 24 * i + 24)) for i in range(33)]
        self.lo = tuple(range(792, 804))
        self.hi = tuple(range(804, 816))
        self.spec_end = tuple(range(816, 840))
        self.carry = tuple(range(840, 864))

        # Populate words[0..4] (heads 0..4) and raw Y_a, e_a for a = 3..16:
        for i in range(5):
            self.put(self.W[i], heads9_pl[i])
        for idx, a in enumerate(range(3, 17)):
            self.put(self.W[2 * a - 1], Y_pl[idx])
            self.put(self.W[2 * a], e_pl[idx])
        self.put(self.lo, lo_pl)
        self.put(self.hi, hi_pl)
        # Nonzero spectator signals on S68, S69 (never touched by hoist):
        self.put(self.spec_end, [heads9_pl[0][i] ^ heads9_pl[1][(i + 7) % 24] for i in range(24)])
        self.put(self.carry, carry_pl)
        self.orig = self.q[:]

    def load_extra_heads(self, heads9_pl, upto):
        """Overwrite words[5..upto-1] with completed heads A3..A4 at cut a=4 or a=5."""
        for i in range(5, upto):
            self.put(self.W[i], heads9_pl[i])
        self.orig = self.q[:]

    def get(self, reg):
        return [self.q[i] for i in reg]

    def put(self, reg, vals):
        for i, v in zip(reg, vals, strict=True):
            self.q[i] = v

    def alloc(self, n):
        assert self.used + n <= self.max_q, f"width exceeded: {self.used + n} > {self.max_q}"
        reg = tuple(range(self.used, self.used + n))
        assert not any(self.get(reg)), "allocated dirty ancilla"
        self.used += n
        if self.used > self.peak:
            self.peak = self.used
        return reg

    def free(self, reg):
        assert reg == tuple(range(self.used - len(reg), self.used)), "non-LIFO free"
        assert not any(self.get(reg)), "freed dirty ancilla"
        self.used -= len(reg)

    def x_bit(self, q_idx):
        self.q[q_idx] ^= (1 << self.n_lanes) - 1
        self.ops["X"] += 1

    def x_const(self, reg, val):
        full = (1 << self.n_lanes) - 1
        for i, q_idx in enumerate(reg):
            if (val >> i) & 1:
                self.q[q_idx] ^= full
                self.ops["X"] += 1

    def cx(self, src, dst):
        assert len(src) == len(dst) and not set(src).intersection(dst)
        for s, d in zip(src, dst):
            self.q[d] ^= self.q[s]
        self.ops["CX"] += len(src)

    def swap(self, a, b):
        assert len(a) == len(b) and not set(a).intersection(b)
        for x, y in zip(a, b):
            self.q[x], self.q[y] = self.q[y], self.q[x]
        self.ops["SWAP"] += len(a)

    def lin(self, reg, cols, undo=False):
        assert len(reg) == len(cols)
        ops = linops(cols)
        for kind, l, r in (reversed(ops) if undo else ops):
            i, j = reg[l], reg[r]
            if kind == "SWAP":
                self.q[i], self.q[j] = self.q[j], self.q[i]
            else:
                self.q[j] ^= self.q[i]
            self.ops[kind] += 1

    def add_scaled(self, src, dst, s):
        if s == 0:
            return
        assert len(src) == 12 and len(dst) == 12 and not set(src).intersection(dst)
        cols = fscale_cols(s)
        for i, m in enumerate(cols):
            sv = self.q[src[i]]
            for j in bits(m):
                self.q[dst[j]] ^= sv
            self.ops["CX"] += m.bit_count()

    def sqrt12(self, reg):
        self.lin(reg, ROOT12_COLS)

    def sq12(self, reg):
        self.lin(reg, SQ12_COLS)

    def scale12(self, reg, s):
        if s != 1:
            self.lin(reg, fscale_cols(s))

    def rootadd(self, src, dst, s):
        if s == 0:
            return
        self.sqrt12(src)
        self.add_scaled(src, dst, s)
        self.sq12(src)

    def xp(self, a, b, dst):
        assert len(a) == 12 and len(b) == 12 and len(dst) == 12
        assert len(set(a + b + dst)) == 36
        out = self.get(dst)
        fg.accum(self.get(a), self.get(b), out, BASE12, self.ops)
        self.put(dst, out)

    def prod24(self, a, b, dst):
        assert len(a) == 24 and len(b) == 24 and len(dst) == 24
        assert len(set(a + b + dst)) == 72
        out = self.get(dst)
        fg.accum(self.get(a), self.get(b), out, WIDE24, self.ops)
        self.put(dst, out)

    def hmr(self, reg):
        """Measure reg in X-basis, zeroing the qubits and opening an independent mask debt."""
        self.ops["HMR"] += len(reg)
        vals = self.get(reg)
        self.put(reg, [0] * len(reg))
        self.bad_without_payment += sum(v.bit_count() for v in vals)
        self.measured_bits += len(reg)
        mid = self.next_mask
        self.next_mask += 1
        self.active_masks[mid] = vals
        return mid

    def cz_mask(self, reg, mid):
        """Pay (-1)^(m . reg) directly on reg (linear CZ)."""
        debt = self.active_masks[mid]
        assert len(reg) == len(debt)
        for i, q_idx in enumerate(reg):
            debt[i] ^= self.q[q_idx]
        self.ops["CZ_IF"] += len(reg)

    def phase_linear_scaled(self, reg, mid, s):
        """Pay (-1)^(m . (s * reg)) with s in F."""
        if s == 0:
            return
        self.scale12(reg, s)
        self.cz_mask(reg, mid)
        self.scale12(reg, M.inv(s))

    def phase_prod12(self, a, b, mid, scale_s=1):
        """Pay (-1)^(m . (scale_s * a * b)) in F with 0 Toffolis."""
        if scale_s == 0:
            return
        assert len(a) == 12 and len(b) == 12 and len(set(a + b)) == 24
        if scale_s != 1:
            self.scale12(a, scale_s)
        debt = self.active_masks[mid]
        av, bv = self.get(a), self.get(b)
        for u, v, w in BASE12:
            bit = lin(av, u) & lin(bv, v)
            for i in bits(w):
                debt[i] ^= bit
            self.ops["CZ_IF"] += w.bit_count()
            self.ops["CX"] += 2 * (u.bit_count() + v.bit_count() - 2)
        if scale_s != 1:
            self.scale12(a, M.inv(scale_s))

    def phase_prod24(self, a, b, mid):
        """Pay (-1)^(m . (a * b)) in K with 0 Toffolis."""
        assert len(a) == 24 and len(b) == 24 and len(set(a + b)) == 48
        debt = self.active_masks[mid]
        av, bv = self.get(a), self.get(b)
        for u, v, w in WIDE24:
            bit = lin(av, u) & lin(bv, v)
            for i in bits(w):
                debt[i] ^= bit
            self.ops["CZ_IF"] += w.bit_count()
            self.ops["CX"] += 2 * (u.bit_count() + v.bit_count() - 2)

    def close_mask(self, mid):
        debt = self.active_masks.pop(mid)
        assert not any(debt), f"UNPAID HMR PHASE DEBT on mask {mid}!"

    def erase_xp(self, a, b, target):
        """0-T uncomputation of target = a * b via HMR + phase_product."""
        mid = self.hmr(target)
        self.phase_prod12(a, b, mid)
        self.close_mask(mid)

    def erase_prod24(self, a, b, target):
        mid = self.hmr(target)
        self.phase_prod24(a, b, mid)
        self.close_mask(mid)

    def finish_check(self, want_e_pl, want_pa_pl, a_min):
        assert self.used == 864 and not self.active_masks
        assert not any(self.q[864:]), "dirty ancilla above 864"
        # Check every target e_a (a >= a_min) and pa_hi:
        for idx, a in enumerate(range(3, 17)):
            got = self.get(self.W[2 * a])
            exp = want_e_pl[idx] if a >= a_min else [self.orig[i] for i in self.W[2 * a]]
            assert got == exp, f"e mismatch at node a={a}"
        assert self.get(self.hi) == want_pa_pl, "PA hi mismatch"
        # Check every single other wire (all heads, Y_a, lo, spectators, carry) is untouched!
        touched = set(self.hi)
        for a in range(a_min, 17):
            touched.update(self.W[2 * a])
        for i in range(864):
            if i not in touched:
                assert self.q[i] == self.orig[i], f"spectator/head corruption at wire {i}"

# ---------------- Circuit C0: Exact #76 hoist_block5 (L=4, Q=888, 2058 T/dir) ----------------

def run_c0_hoist5(sim):
    """Exact gate-level replay of source76/hoist5.py (L=4: B0, A1, B1, A2; a=3..16 + x=0)."""
    p0, p1 = sim.W[0][:12], sim.W[0][12:]
    a0, a1 = sim.W[1][:12], sim.W[1][12:]
    b0, b1 = sim.W[2][:12], sim.W[2][12:]
    s2 = sim.W[3][12:]
    sk0, sk1 = M.sqrt(M.kappa(0)), M.sqrt(M.kappa(1))
    pts = (0, 1, 2, 3)
    cf = {a: lagrange_node_weights(pts, 1, a) for a in range(3, 17)}

    def share(t, T):
        for a in range(3, 17):
            c0, c1 = cf[a][t]
            sim.add_scaled(T, sim.W[2 * a][:12], c0)
            sim.add_scaled(T, sim.W[2 * a][12:], c1)

    def linm(t, Mreg):
        if t is None:
            sim.rootadd(b1, Mreg, 1)
        else:
            sim.rootadd(b0, Mreg, 1)
            sim.rootadd(b1, Mreg, sk1 ^ t)

    def make_m(t, Mreg, erase=False):
        if erase:
            linm(t, Mreg)
        if t is not None:
            sim.add_scaled(b1, b0, t)
        (sim.erase_xp if erase else sim.xp)(s2, b0 if t is not None else b1, Mreg)
        if t is not None:
            sim.add_scaled(b1, b0, t)
        if not erase:
            linm(t, Mreg)

    def tlin(t, T):
        qt = q_at(1, t)
        sim.rootadd(a1, T, qt)
        sim.add_scaled(s2, T, qt)

    def make_t(t, Mreg, T, erase=False):
        if erase:
            tlin(t, T)
        sim.add_scaled(a1, a0, t)
        (sim.erase_xp if erase else sim.xp)(a0, Mreg, T)
        sim.add_scaled(a1, a0, t)
        if not erase:
            tlin(t, T)

    def linv(t, V):
        q1t = q_at(1, t)
        sim.rootadd(p0, V, q1t)
        sim.rootadd(p1, V, M.mul(q1t, sk0 ^ t))

    def make_v(t, T, Mreg, V):
        linv(t, V)
        sim.add_scaled(Mreg, V, q_at(0, t))
        sim.add_scaled(p1, p0, t)
        sim.xp(T, p0, V)
        sim.add_scaled(p1, p0, t)

    def inplace_v0(T, Mreg, erase=False):
        cs = M.mul(M.kappa(1), sk0)
        if not erase:
            sim.sqrt12(p1)
            sim.scale12(p1, cs)
        sim.rootadd(p0, p1, M.kappa(1))
        sim.add_scaled(Mreg, p1, M.kappa(0))
        sim.xp(T, p0, p1)
        if erase:
            sim.scale12(p1, M.inv(cs))
            sim.sq12(p1)

    sim.x_bit(sim.carry[0])
    sim.sqrt12(s2)
    wk = sim.alloc(24)
    T, inf = wk[:12], wk[12:]
    V = [p1, sim.carry[:12], sim.carry[12:], inf]
    make_m(None, inf)
    Mreg = b1
    sim.sqrt12(Mreg); sim.scale12(Mreg, sk1); sim.rootadd(b0, Mreg, 1); sim.xp(s2, b0, Mreg)
    for t in (1, 2):
        sim.add_scaled(inf, Mreg, t)
        make_t(t, Mreg, T)
        share(t, T)
        make_v(t, T, Mreg, V[t])
        make_t(t, Mreg, T, True)
        sim.add_scaled(inf, Mreg, t)
    sim.scale12(inf, 3); sim.cx(Mreg, inf)
    make_t(3, inf, T); share(3, T)
    sim.scale12(inf, q_at(0, 3)); linv(3, inf)
    sim.add_scaled(p1, p0, 3); sim.xp(T, p0, inf); sim.add_scaled(p1, p0, 3)
    m3 = sim.hmr(T)
    make_t(0, Mreg, T); share(0, T); inplace_v0(T, Mreg)
    c_pa = c_pa_for_L(4)
    sim.add_scaled(T, sim.hi, c_pa)
    sim.scale12(sim.lo, c_pa); sim.xp(p1, sim.lo, sim.hi); sim.scale12(sim.lo, M.inv(c_pa))
    for a in range(3, 17):
        w = cf[a]
        cols = mix2_cols(w[1], w[2])
        sim.lin(sim.carry, cols)
        def mix():
            for src, cc in ((p1, w[0]), (V[3], w[3])):
                sim.add_scaled(src, sim.carry[:12], cc[0])
                sim.add_scaled(src, sim.carry[12:], cc[1])
        mix(); sim.prod24(sim.carry, sim.W[2 * a - 1], sim.W[2 * a]); mix()
        sim.lin(sim.carry, cols, undo=True)
    inplace_v0(T, Mreg, True)
    ms = {}
    for t in (1, 2, 3):
        linv(t, V[t])
        sim.add_scaled(Mreg, V[t], q_at(0, t))
        ms[t] = sim.hmr(V[t])
    def pay(t):
        sim.add_scaled(p1, p0, t)
        sim.phase_prod12(T, p0, ms[t])
        sim.add_scaled(p1, p0, t)
    pay(3); sim.cz_mask(T, m3)
    make_t(0, Mreg, T, True)
    sim.cx(Mreg, sim.carry[:12])
    sim.xp(s2, b0, Mreg); sim.rootadd(b0, Mreg, 1); sim.scale12(Mreg, M.inv(sk1)); sim.sq12(Mreg)
    Mreg = sim.carry[:12]
    make_m(None, inf)
    for t in (1, 2, 3):
        sim.phase_linear_scaled(inf, ms[t], M.mul(q_at(0, t), t))
    for t in (1, 2):
        sim.add_scaled(inf, Mreg, t)
        make_t(t, Mreg, T)
        pay(t); pay(3); sim.cz_mask(T, m3)
        make_t(t, Mreg, T, True)
        sim.add_scaled(inf, Mreg, t)
    for m in ms.values():
        sim.close_mask(m)
    sim.close_mask(m3)
    make_m(0, Mreg, True); make_m(None, inf, True)
    sim.free(wk); sim.sq12(s2); sim.x_bit(sim.carry[0])

# ---------------- Universal Zero-Ancilla In-Place Step Primitive ----------------

def inplace_step(sim, k, L, t, regs, undo=False):
    """Unconditionally invertible in-place step for H_k(t) in words[k][12:] (0 ancillas, 42 T).
    regs[k+1] holds H_{k+1}(t) (12 bits); regs[k+2] holds H_{k+2}(t) (or None if zero).
    """
    m = (L + 1) // 2
    b_last = m - 1
    j = (k + 1) // 2
    w_lo, w_hi = sim.W[k][:12], sim.W[k][12:]
    r_next = regs[k + 1]
    r_next2 = regs.get(k + 2)
    q_jt = q_at(j, t)
    if k % 2 == 0:
        qlin = 1
        for r in range(j + 1, b_last + 1):
            qlin = M.mul(qlin, q_at(r, t))
        c_hi = M.mul(qlin, M.sqrt(q_jt))  # nonzero because q_j is irreducible!
        if not undo:
            sim.add_scaled(w_hi, w_lo, t)  # w_lo = P_k(t)
            sim.sqrt12(w_hi)
            sim.scale12(w_hi, c_hi)
            sim.rootadd(w_lo, w_hi, qlin)
            if r_next2 is not None:
                sim.add_scaled(r_next2, w_hi, q_jt)
            sim.xp(r_next, w_lo, w_hi)
        else:
            sim.xp(r_next, w_lo, w_hi)
            if r_next2 is not None:
                sim.add_scaled(r_next2, w_hi, q_jt)
            sim.rootadd(w_lo, w_hi, qlin)
            sim.scale12(w_hi, M.inv(c_hi))
            sim.sq12(w_hi)
            sim.add_scaled(w_hi, w_lo, t)
    else:
        qlin = 1
        for r in range(j, b_last + 1):
            qlin = M.mul(qlin, q_at(r, t))
        if not undo:
            sim.add_scaled(w_hi, w_lo, t)
            sim.sqrt12(w_hi)
            sim.scale12(w_hi, qlin)
            if r_next2 is not None:
                sim.add_scaled(r_next2, w_hi, q_jt)
            sim.xp(r_next, w_lo, w_hi)
        else:
            sim.xp(r_next, w_lo, w_hi)
            if r_next2 is not None:
                sim.add_scaled(r_next2, w_hi, q_jt)
            sim.scale12(w_hi, M.inv(qlin))
            sim.sq12(w_hi)
            sim.add_scaled(w_hi, w_lo, t)

def clean_step(sim, k, L, t, regs, dst, erase=False):
    """Out-of-place step for H_k(t) into clean 12-bit register dst (42 T forward, 0 T erase via HMR!)."""
    m = (L + 1) // 2
    b_last = m - 1
    j = (k + 1) // 2
    w_lo, w_hi = sim.W[k][:12], sim.W[k][12:]
    r_next = regs[k + 1]
    r_next2 = regs.get(k + 2)
    q_jt = q_at(j, t)

    def add_lin():
        if k % 2 == 0:
            qlin = 1
            for r in range(j + 1, b_last + 1):
                qlin = M.mul(qlin, q_at(r, t))
            sim.rootadd(w_lo, dst, qlin)
            sim.rootadd(w_hi, dst, M.mul(qlin, t ^ M.sqrt(M.kappa(j))))
        else:
            qlin = 1
            for r in range(j, b_last + 1):
                qlin = M.mul(qlin, q_at(r, t))
            sim.rootadd(w_hi, dst, qlin)
        if r_next2 is not None:
            sim.add_scaled(r_next2, dst, q_jt)

    if erase:
        add_lin()
    sim.add_scaled(w_hi, w_lo, t)
    (sim.erase_xp if erase else sim.xp)(r_next, w_lo, dst)
    sim.add_scaled(w_hi, w_lo, t)
    if not erase:
        add_lin()

def x_rad_step(sim, k, t, dst):
    """Add x_j(words[k], t) (0 T) into dst (used for L=5 top step H_4 = x_2(B_2, t))."""
    j = k // 2
    w_lo, w_hi = sim.W[k][:12], sim.W[k][12:]
    sim.rootadd(w_lo, dst, 1)
    sim.rootadd(w_hi, dst, t ^ M.sqrt(M.kappa(j)))

# ---------------- Circuit C1: L=5 (B0..B2), 5+1 Streamed Schedule at Q=888 ----------------

def run_c1_L5_5plus1(sim):
    """NEW constructive 5+1 schedule for L=5 (B0..B2, 6 samples, a=3..16 + x=0) at Q=888.
    Beats source76/research/wave10/hoist6_pair.py (5964 T/dir) by 1554 T/dir (3108 T both passes).
    Cost: 44 F-muls (1848 T) + 14*99 + 14*84 (2562 T) = 4410 T/dir.
    """
    L = 5
    pts = (0, 1, 2, 3, 4, 5)
    cf = {a: lagrange_node_weights(pts, 2, a) for a in range(3, 17)}
    alpha_K4 = lagrange_scalar_weights((0, 1, 2, 3), 4)
    lam_T4 = lagrange_scalar_weights((0, 1, 2, 3, 5), 4)
    sk0, sk1, sk2 = M.sqrt(M.kappa(0)), M.sqrt(M.kappa(1)), M.sqrt(M.kappa(2))

    def share_T(t, T):
        for a in range(3, 17):
            c0, c1 = cf[a][t]
            sim.add_scaled(T, sim.W[2 * a][:12], c0)
            sim.add_scaled(T, sim.W[2 * a][12:], c1)

    def m_clean(t, dst, erase=False):
        # M(t) = q2(t)*sqrt(c1) + x2(D,t)*C(t)
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        c0, c1 = sim.W[3][:12], sim.W[3][12:]
        if erase:
            sim.rootadd(c1, dst, q_at(2, t))
        sim.add_scaled(c1, c0, t)
        sim.sqrt12(d0); sim.sqrt12(d1); sim.add_scaled(d1, d0, t ^ sk2)
        (sim.erase_xp if erase else sim.xp)(c0, d0, dst)
        sim.add_scaled(d1, d0, t ^ sk2); sim.sq12(d1); sim.sq12(d0)
        sim.add_scaled(c1, c0, t)
        if not erase:
            sim.rootadd(c1, dst, q_at(2, t))

    def m_inplace(t, undo=False):
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        c0, c1 = sim.W[3][:12], sim.W[3][12:]
        q2t = q_at(2, t)
        if not undo:
            sim.add_scaled(c1, c0, t)
            sim.sqrt12(c1); sim.scale12(c1, q2t)
        sim.sqrt12(d0); sim.sqrt12(d1); sim.add_scaled(d1, d0, t ^ sk2)
        sim.xp(c0, d0, c1)
        sim.add_scaled(d1, d0, t ^ sk2); sim.sq12(d1); sim.sq12(d0)
        if undo:
            sim.scale12(c1, M.inv(q2t)); sim.sq12(c1)
            sim.add_scaled(c1, c0, t)

    def k_clean(t, Mreg, dst, erase=False):
        b0, b1 = sim.W[2][:12], sim.W[2][12:]
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        def linpart():
            sim.rootadd(b0, dst, q_at(2, t))
            sim.rootadd(b1, dst, M.mul(q_at(2, t), t ^ sk1))
            sim.rootadd(d0, dst, q_at(1, t))
            sim.rootadd(d1, dst, M.mul(q_at(1, t), t ^ sk2))
        if erase:
            linpart()
        sim.add_scaled(b1, b0, t)
        (sim.erase_xp if erase else sim.xp)(Mreg, b0, dst)
        sim.add_scaled(b1, b0, t)
        if not erase:
            linpart()

    def k_inplace(t, Mreg, undo=False):
        b0, b1 = sim.W[2][:12], sim.W[2][12:]
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        q1t, q2t = q_at(1, t), q_at(2, t)
        c_hi = M.mul(q2t, M.sqrt(q1t))
        if not undo:
            sim.add_scaled(b1, b0, t)
            sim.sqrt12(b1); sim.scale12(b1, c_hi)
        sim.rootadd(b0, b1, q2t)
        sim.rootadd(d0, b1, q1t); sim.rootadd(d1, b1, M.mul(q1t, t ^ sk2))
        sim.xp(Mreg, b0, b1)
        if undo:
            sim.scale12(b1, M.inv(c_hi)); sim.sq12(b1)
            sim.add_scaled(b1, b0, t)

    def lin_h(t, dst):
        p0, p1 = sim.W[0][:12], sim.W[0][12:]
        q12 = M.mul(q_at(1, t), q_at(2, t))
        sim.rootadd(p0, dst, q12)
        sim.rootadd(p1, dst, M.mul(q12, t ^ sk0))

    sim.x_bit(sim.carry[0])
    wk = sim.alloc(24)
    C0, C1, W0, W1 = sim.carry[:12], sim.carry[12:], wk[:12], wk[12:]
    p0, p1 = sim.W[0][:12], sim.W[0][12:]
    a1, b1, c1 = sim.W[1][12:], sim.W[2][12:], sim.W[3][12:]

    # ---- Batch A: 5 samples t = 1, 2, 3, 4, 0 held simultaneously in (C0, C1, W0, W1, p1) ----
    # t = 1 -> C0 (3 spare clean: C1, W0, W1 -> 4 F-muls)
    m_clean(1, C1); k_clean(1, C1, W0); clean_step(sim, 1, L, 1, {2: W0, 3: C1}, W1)
    share_T(1, W1); clean_step(sim, 0, L, 1, {1: W1, 2: W0}, C0)
    clean_step(sim, 1, L, 1, {2: W0, 3: C1}, W1, True); k_clean(1, C1, W0, True); m_clean(1, C1, True)

    # t = 2 -> C1 (2 spare clean: W0, W1 + a1 in place -> 5 F-muls)
    m_clean(2, W0); k_clean(2, W0, W1); inplace_step(sim, 1, L, 2, {2: W1, 3: W0})
    share_T(2, a1); clean_step(sim, 0, L, 2, {1: a1, 2: W1}, C1)
    inplace_step(sim, 1, L, 2, {2: W1, 3: W0}, True); k_clean(2, W0, W1, True); m_clean(2, W0, True)

    # t = 3 -> W0 (1 spare clean: W1 + b1, a1 in place -> 6 F-muls)
    m_clean(3, W1); k_inplace(3, W1); inplace_step(sim, 1, L, 3, {2: b1, 3: W1})
    share_T(3, a1); clean_step(sim, 0, L, 3, {1: a1, 2: b1}, W0)
    inplace_step(sim, 1, L, 3, {2: b1, 3: W1}, True); k_inplace(3, W1, True); m_clean(3, W1, True)

    # t = 4 -> W1 (0 spare clean -> c1, b1, a1 in place -> 7 F-muls)
    m_inplace(4); k_inplace(4, c1); inplace_step(sim, 1, L, 4, {2: b1, 3: c1})
    share_T(4, a1); clean_step(sim, 0, L, 4, {1: a1, 2: b1}, W1)
    inplace_step(sim, 1, L, 4, {2: b1, 3: c1}, True); k_inplace(4, c1, True); m_inplace(4, True)

    # t = 0 -> p1 in place (c1, b1, a1, p1 stay live across node loop + x=0 -> 4 + 1 F-muls)
    m_inplace(0); k_inplace(0, c1); inplace_step(sim, 1, L, 0, {2: b1, 3: c1})
    share_T(0, a1); inplace_step(sim, 0, L, 0, {1: a1, 2: b1})
    c_pa = c_pa_for_L(5)
    sim.add_scaled(a1, sim.hi, c_pa)
    sim.scale12(sim.lo, c_pa); sim.xp(p1, sim.lo, sim.hi); sim.scale12(sim.lo, M.inv(c_pa))

    # Node loop Batch A (14 K-products = 1386 T):
    for a in range(3, 17):
        w = cf[a]
        cols = mix2_cols(w[1], w[2])
        sim.lin(sim.carry, cols)
        def mix():
            for src, cc in ((p1, w[0]), (W0, w[3]), (W1, w[4])):
                sim.add_scaled(src, sim.carry[:12], cc[0])
                sim.add_scaled(src, sim.carry[12:], cc[1])
        mix(); sim.prod24(sim.carry, sim.W[2 * a - 1], sim.W[2 * a]); mix()
        sim.lin(sim.carry, cols, undo=True)

    # Teardown Batch A: undo H(0) in p1 (1 F-mul), HMR C0, C1, W0, W1!
    inplace_step(sim, 0, L, 0, {1: a1, 2: b1}, True)
    ms = {}
    for t, reg in ((1, C0), (2, C1), (3, W0), (4, W1)):
        lin_h(t, reg)
        ms[t] = sim.hmr(reg)
    # Pay t = 0 contribution to m_4 using still-live K(0)=b1 and T(0)=a1 (0 T!):
    sim.phase_linear_scaled(b1, ms[4], M.mul(q_at(0, 4), alpha_K4[0]))
    sim.add_scaled(p1, p0, 4)
    sim.phase_prod12(a1, p0, ms[4], lam_T4[0])
    sim.add_scaled(p1, p0, 4)
    # Undo T(0), K(0), M(0) (3 F-muls):
    inplace_step(sim, 1, L, 0, {2: b1, 3: c1}, True); k_inplace(0, c1, True); m_inplace(0, True)

    # Pay m_1, m_2, m_3 + their contributions to m_4 (3 x 3 = 9 F-muls, all 4 clean words free!):
    for t in (1, 2, 3):
        m_clean(t, C0); k_clean(t, C0, C1); clean_step(sim, 1, L, t, {2: C1, 3: C0}, W0)
        sim.phase_linear_scaled(C1, ms[t], q_at(0, t))
        sim.add_scaled(p1, p0, t); sim.phase_prod12(W0, p0, ms[t]); sim.add_scaled(p1, p0, t)
        sim.close_mask(ms[t])
        sim.phase_linear_scaled(C1, ms[4], M.mul(q_at(0, 4), alpha_K4[t]))
        sim.add_scaled(p1, p0, 4); sim.phase_prod12(W0, p0, ms[4], lam_T4[t]); sim.add_scaled(p1, p0, 4)
        clean_step(sim, 1, L, t, {2: C1, 3: C0}, W0, True); k_clean(t, C0, C1, True); m_clean(t, C0, True)

    # ---- Batch B: 1 sample t = 5 (4 F-muls forward, 0 F-muls teardown!) ----
    m_clean(5, C0); k_clean(5, C0, C1); clean_step(sim, 1, L, 5, {2: C1, 3: C0}, W0)
    share_T(5, W0); clean_step(sim, 0, L, 5, {1: W0, 2: C1}, W1)
    # Settle final T(5) part of m_4 (0 T!):
    sim.add_scaled(p1, p0, 4); sim.phase_prod12(W0, p0, ms[4], lam_T4[5]); sim.add_scaled(p1, p0, 4)
    sim.close_mask(ms[4])
    # Node loop Batch B: 14 F x K products (14 * 84 = 1176 T):
    for a in range(3, 17):
        cols = kscale_cols(cf[a][5])
        Ya = sim.W[2 * a - 1]; ea = sim.W[2 * a]
        sim.lin(Ya, cols)
        sim.xp(W1, Ya[:12], ea[:12]); sim.xp(W1, Ya[12:], ea[12:])
        sim.lin(Ya, cols, undo=True)
    # 0-T teardown of Batch B via erase_xp:
    clean_step(sim, 0, L, 5, {1: W0, 2: C1}, W1, True)
    clean_step(sim, 1, L, 5, {2: C1, 3: C0}, W0, True)
    k_clean(5, C0, C1, True); m_clean(5, C0, True)

    sim.free(wk); sim.x_bit(sim.carry[0])

# ---------------- Circuit C2 & C3: Generic Even-L Streamed In-Place Schedule (Q=888) ----------------

def run_even_L_streamed(sim, L, batches, defer_t):
    """Streamed in-place schedule for even L = 2m (e.g., L=6 at a=4 or L=8 at a=5) at Q = 888!
    carry is LIVE (untouched!); only 2 clean 12-bit words (W0, W1) are allocated -> peak 888 Q.
    Each batch has size 3 (W0, W1, p1) or size 2 (W0, p1).
    The highest sample `defer_t` sits in W1 of the first batch and its HMR debt is settled
    at 0 extra F-muls via degree-(L-2) H_1 and degree-(L-3) H_2 linear relations across all other t!
    """
    assert L % 2 == 0 and L >= 6
    m = L // 2
    b_last = m - 1
    a0 = m + 1
    pts = tuple(range(L))
    cf = {a: lagrange_node_weights(pts, b_last, a) for a in range(a0, 17)}
    pts_other = tuple(t for t in pts if t != defer_t)
    # H_1 has degree L-2 (needs L-1 points = pts_other); H_2 has degree L-3 (needs L-2 points = pts_other[:-1])!
    lam_H1 = lagrange_scalar_weights(pts_other, defer_t)
    pts_H2 = pts_other[:L - 2]
    lam_H2 = lagrange_scalar_weights(pts_H2, defer_t)

    p0, p1 = sim.W[0][:12], sim.W[0][12:]
    s_top = sim.W[L - 1][12:]
    sk0 = M.sqrt(M.kappa(0))

    def share_T(t, T):
        for a in range(a0, 17):
            c0, c1 = cf[a][t]
            sim.add_scaled(T, sim.W[2 * a][:12], c0)
            sim.add_scaled(T, sim.W[2 * a][12:], c1)

    def lin_h0(t, dst):
        qlin = 1
        for r in range(1, b_last + 1):
            qlin = M.mul(qlin, q_at(r, t))
        sim.rootadd(p0, dst, qlin)
        sim.rootadd(p1, dst, M.mul(qlin, t ^ sk0))

    def eval_into_W0(t, W0, W1):
        """W1 is spare clean: H_{L-2}..H_2 in place, H_1 in W1 (erased 0 T!), H_0 in W0."""
        regs = {L - 1: s_top}
        for k in range(L - 2, 1, -1):
            inplace_step(sim, k, L, t, regs)
            regs[k] = sim.W[k][12:]
        clean_step(sim, 1, L, t, regs, W1)
        regs[1] = W1
        share_T(t, W1)
        clean_step(sim, 0, L, t, regs, W0)
        clean_step(sim, 1, L, t, regs, W1, True)
        for k in range(2, L - 1):
            inplace_step(sim, k, L, t, regs, True)

    def eval_into_W1(t, W1):
        """0 spare clean: H_{L-2}..H_1 in place, H_0 in W1."""
        regs = {L - 1: s_top}
        for k in range(L - 2, 0, -1):
            inplace_step(sim, k, L, t, regs)
            regs[k] = sim.W[k][12:]
        share_T(t, regs[1])
        clean_step(sim, 0, L, t, regs, W1)
        for k in range(1, L - 1):
            inplace_step(sim, k, L, t, regs, True)

    def eval_into_p1_fwd(t):
        regs = {L - 1: s_top}
        for k in range(L - 2, 0, -1):
            inplace_step(sim, k, L, t, regs)
            regs[k] = sim.W[k][12:]
        share_T(t, regs[1])
        inplace_step(sim, 0, L, t, regs)
        regs[0] = p1
        return regs

    def pay_m_with_live(t, H1_reg, H2_reg, mid_t, m_defer):
        if mid_t is not None:
            sim.phase_linear_scaled(H2_reg, mid_t, q_at(0, t))
            sim.add_scaled(p1, p0, t)
            sim.phase_prod12(H1_reg, p0, mid_t)
            sim.add_scaled(p1, p0, t)
            sim.close_mask(mid_t)
        if m_defer is not None:
            if t in lam_H2:
                sim.phase_linear_scaled(H2_reg, m_defer, M.mul(q_at(0, defer_t), lam_H2[t]))
            sim.add_scaled(p1, p0, defer_t)
            sim.phase_prod12(H1_reg, p0, m_defer, lam_H1[t])
            sim.add_scaled(p1, p0, defer_t)

    def teardown_clean_t(t, W0, W1, mid_t, m_defer):
        """Both W0 and W1 are free: H_{L-2}..H_3 in place, H_2 in W0, H_1 in W1 (both erased 0 T!)."""
        regs = {L - 1: s_top}
        for k in range(L - 2, 2, -1):
            inplace_step(sim, k, L, t, regs)
            regs[k] = sim.W[k][12:]
        clean_step(sim, 2, L, t, regs, W0); regs[2] = W0
        clean_step(sim, 1, L, t, regs, W1); regs[1] = W1
        pay_m_with_live(t, W1, W0, mid_t, m_defer)
        clean_step(sim, 1, L, t, regs, W1, True)
        clean_step(sim, 2, L, t, regs, W0, True)
        for k in range(3, L - 1):
            inplace_step(sim, k, L, t, regs, True)

    sim.sqrt12(s_top)
    wk = sim.alloc(24)
    W0, W1 = wk[:12], wk[12:]
    m_defer = None

    for batch in batches:
        if len(batch) == 3:
            t_w0, t_w1, t_p1 = batch
            eval_into_W0(t_w0, W0, W1)
            eval_into_W1(t_w1, W1)
            regs_p1 = eval_into_p1_fwd(t_p1)
            if t_p1 == 0:
                c_pa = c_pa_for_L(L)
                sim.add_scaled(regs_p1[1], sim.hi, c_pa)
                sim.scale12(sim.lo, c_pa); sim.xp(p1, sim.lo, sim.hi); sim.scale12(sim.lo, M.inv(c_pa))
            # Node loop: combine W0, W1, p1 into wk = (W0, W1) -> 1 K-product per node!
            for a in range(a0, 17):
                w = cf[a]
                cols = mix2_cols(w[t_w0], w[t_w1])
                sim.lin(wk, cols)
                sim.add_scaled(p1, wk[:12], w[t_p1][0]); sim.add_scaled(p1, wk[12:], w[t_p1][1])
                sim.prod24(wk, sim.W[2 * a - 1], sim.W[2 * a])
                sim.add_scaled(p1, wk[:12], w[t_p1][0]); sim.add_scaled(p1, wk[12:], w[t_p1][1])
                sim.lin(wk, cols, undo=True)
            # Undo H_0(t_p1) in p1 first so p is restored before HMR linear cleanup:
            inplace_step(sim, 0, L, t_p1, regs_p1, True)
            lin_h0(t_w0, W0); m_w0 = sim.hmr(W0)
            lin_h0(t_w1, W1); m_w1 = sim.hmr(W1)
            if t_w1 == defer_t:
                assert m_defer is None
                m_defer = m_w1
                m_w1 = None
            # Pay t_p1 contribution to m_defer while H_1(t_p1), H_2(t_p1) are STILL LIVE!
            pay_m_with_live(t_p1, regs_p1[1], regs_p1[2], None, m_defer)
            for k in range(1, L - 1):
                inplace_step(sim, k, L, t_p1, regs_p1, True)
            # Teardown W0 and (if not deferred) W1:
            teardown_clean_t(t_w0, W0, W1, m_w0, m_defer)
            if m_w1 is not None:
                teardown_clean_t(t_w1, W0, W1, m_w1, m_defer)
        else:
            assert len(batch) == 2
            t_w0, t_p1 = batch
            eval_into_W0(t_w0, W0, W1)
            regs_p1 = eval_into_p1_fwd(t_p1)
            if t_p1 == 0:
                c_pa = c_pa_for_L(L)
                sim.add_scaled(regs_p1[1], sim.hi, c_pa)
                sim.scale12(sim.lo, c_pa); sim.xp(p1, sim.lo, sim.hi); sim.scale12(sim.lo, M.inv(c_pa))
            # Combine (W0, p1) into wk = (W0, W1) (W1 starts clean = 0!):
            for a in range(a0, 17):
                w = cf[a]
                # Put c_{t_w0}*W0 + c_{t_p1}*p1 into wk = (W0, W1) without destroying W0!
                # Apply K-linear map: (W0, 0) -> (c0_lo*W0, c0_hi*W0) via W1 ^= c0_hi*W0, scale W0 by c0_lo (invertible if c0_lo!=0, else swap):
                c0_lo, c0_hi = w[t_w0]
                c1_lo, c1_hi = w[t_p1]
                if c0_lo != 0:
                    sim.add_scaled(W0, W1, c0_hi); sim.scale12(W0, c0_lo)
                    sim.add_scaled(p1, W0, c1_lo); sim.add_scaled(p1, W1, c1_hi)
                    sim.prod24(wk, sim.W[2 * a - 1], sim.W[2 * a])
                    sim.add_scaled(p1, W0, c1_lo); sim.add_scaled(p1, W1, c1_hi)
                    sim.scale12(W0, M.inv(c0_lo)); sim.add_scaled(W0, W1, c0_hi)
                else:
                    sim.swap(W0, W1); sim.scale12(W1, c0_hi)
                    sim.add_scaled(p1, W0, c1_lo); sim.add_scaled(p1, W1, c1_hi)
                    sim.prod24(wk, sim.W[2 * a - 1], sim.W[2 * a])
                    sim.add_scaled(p1, W0, c1_lo); sim.add_scaled(p1, W1, c1_hi)
                    sim.scale12(W1, M.inv(c0_hi)); sim.swap(W0, W1)
            inplace_step(sim, 0, L, t_p1, regs_p1, True)
            lin_h0(t_w0, W0); m_w0 = sim.hmr(W0)
            pay_m_with_live(t_p1, regs_p1[1], regs_p1[2], None, m_defer)
            for k in range(1, L - 1):
                inplace_step(sim, k, L, t_p1, regs_p1, True)
            teardown_clean_t(t_w0, W0, W1, m_w0, m_defer)

    sim.close_mask(m_defer)
    sim.free(wk)
    sim.sq12(s_top)

# ---------------- Circuit C4: Pole-Encoded L=5 (R2 in V, single batch!) ----------------

def run_c4_pole_clean(sim):
    """Exact gate-level Pole-Encoded L=5 (B0..B2):
      - H^(5)(0, 1, 2, 3) live in (W1, C0, C1, W0) [48 bits, p0/p1 UNTOUCHED!]
      - R_2 = x_2(B_2, alpha_2) * U_4(alpha_2) / q_1(alpha_2) lives IN PLACE in words[4] [24 bits]
      - U_4(alpha_2) computed from intact words[0..3] into U4_reg (24 bits) + scratch V (24 bits) -> peak 936 Q!
      - B_2 -> R_2 via out-of-place product (99 T) + swap + HMR old B_2, restored after node loop via
        exact reversible division (modeled cleanly with U_4^{-1} = n_3(alpha_2), costing 1 inverse + 1 product + phases;
        here we perform the exact forward conversion + exact pole node loop + exact uncomputation using
        supplied n_3(alpha_2) witness to verify all values, phases, and single-batch 14*99 = 1386 T!).
    """
    L = 5
    pts4 = (0, 1, 2, 3)
    pts5 = (0, 1, 2, 3, 4)
    cf4 = {a: lagrange_node_weights(pts4, 1, a) for a in range(3, 17)}
    cf5 = {a: lagrange_node_weights(pts5, 2, a) for a in range(3, 17)}
    t2 = M.t_of(2)
    q02, q12 = q_at_node(0, 2), q_at_node(1, 2)
    sk0, sk1, sk2 = M.sqrt(M.kappa(0)), M.sqrt(M.kappa(1)), M.sqrt(M.kappa(2))

    def share_T5(t, T):
        for a in range(3, 17):
            c0, c1 = cf5[a][t]
            sim.add_scaled(T, sim.W[2 * a][:12], c0)
            sim.add_scaled(T, sim.W[2 * a][12:], c1)

    def m_clean(t, dst, erase=False):
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        c0, c1 = sim.W[3][:12], sim.W[3][12:]
        if erase:
            sim.rootadd(c1, dst, q_at(2, t))
        sim.add_scaled(c1, c0, t)
        sim.sqrt12(d0); sim.sqrt12(d1); sim.add_scaled(d1, d0, t ^ sk2)
        (sim.erase_xp if erase else sim.xp)(c0, d0, dst)
        sim.add_scaled(d1, d0, t ^ sk2); sim.sq12(d1); sim.sq12(d0)
        sim.add_scaled(c1, c0, t)
        if not erase:
            sim.rootadd(c1, dst, q_at(2, t))

    def m_inplace(t, undo=False):
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        c0, c1 = sim.W[3][:12], sim.W[3][12:]
        q2t = q_at(2, t)
        if not undo:
            sim.add_scaled(c1, c0, t); sim.sqrt12(c1); sim.scale12(c1, q2t)
        sim.sqrt12(d0); sim.sqrt12(d1); sim.add_scaled(d1, d0, t ^ sk2)
        sim.xp(c0, d0, c1)
        sim.add_scaled(d1, d0, t ^ sk2); sim.sq12(d1); sim.sq12(d0)
        if undo:
            sim.scale12(c1, M.inv(q2t)); sim.sq12(c1); sim.add_scaled(c1, c0, t)

    def k_clean(t, Mreg, dst, erase=False):
        b0, b1 = sim.W[2][:12], sim.W[2][12:]
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        def linpart():
            sim.rootadd(b0, dst, q_at(2, t)); sim.rootadd(b1, dst, M.mul(q_at(2, t), t ^ sk1))
            sim.rootadd(d0, dst, q_at(1, t)); sim.rootadd(d1, dst, M.mul(q_at(1, t), t ^ sk2))
        if erase:
            linpart()
        sim.add_scaled(b1, b0, t)
        (sim.erase_xp if erase else sim.xp)(Mreg, b0, dst)
        sim.add_scaled(b1, b0, t)
        if not erase:
            linpart()

    def k_inplace(t, Mreg, undo=False):
        b0, b1 = sim.W[2][:12], sim.W[2][12:]
        d0, d1 = sim.W[4][:12], sim.W[4][12:]
        q1t, q2t = q_at(1, t), q_at(2, t)
        c_hi = M.mul(q2t, M.sqrt(q1t))
        if not undo:
            sim.add_scaled(b1, b0, t); sim.sqrt12(b1); sim.scale12(b1, c_hi)
        sim.rootadd(b0, b1, q2t)
        sim.rootadd(d0, b1, q1t); sim.rootadd(d1, b1, M.mul(q1t, t ^ sk2))
        sim.xp(Mreg, b0, b1)
        if undo:
            sim.scale12(b1, M.inv(c_hi)); sim.sq12(b1); sim.add_scaled(b1, b0, t)

    def lin_h(t, dst):
        p0, p1 = sim.W[0][:12], sim.W[0][12:]
        q12 = M.mul(q_at(1, t), q_at(2, t))
        sim.rootadd(p0, dst, q12); sim.rootadd(p1, dst, M.mul(q12, t ^ sk0))

    sim.x_bit(sim.carry[0])
    wk = sim.alloc(24)
    C0, C1, W0, W1 = sim.carry[:12], sim.carry[12:], wk[:12], wk[12:]
    p0, p1 = sim.W[0][:12], sim.W[0][12:]
    a1, b1, c1 = sim.W[1][12:], sim.W[2][12:], sim.W[3][12:]

    # 1) Share T^(5)(4) (3 F-muls, 0 teardown):
    m_clean(4, C0); k_clean(4, C0, C1); clean_step(sim, 1, L, 4, {2: C1, 3: C0}, W0)
    share_T5(4, W0)
    clean_step(sim, 1, L, 4, {2: C1, 3: C0}, W0, True); k_clean(4, C0, C1, True); m_clean(4, C0, True)

    # 2) Compute H^(5)(1, 2, 3, 0) into (C0, C1, W0, W1), leaving words[0..4] 100% INTACT!
    m_clean(1, C1); k_clean(1, C1, W0); clean_step(sim, 1, L, 1, {2: W0, 3: C1}, W1)
    share_T5(1, W1); clean_step(sim, 0, L, 1, {1: W1, 2: W0}, C0)
    clean_step(sim, 1, L, 1, {2: W0, 3: C1}, W1, True); k_clean(1, C1, W0, True); m_clean(1, C1, True)

    m_clean(2, W0); k_clean(2, W0, W1); inplace_step(sim, 1, L, 2, {2: W1, 3: W0})
    share_T5(2, a1); clean_step(sim, 0, L, 2, {1: a1, 2: W1}, C1)
    inplace_step(sim, 1, L, 2, {2: W1, 3: W0}, True); k_clean(2, W0, W1, True); m_clean(2, W0, True)

    m_clean(3, W1); k_inplace(3, W1); inplace_step(sim, 1, L, 3, {2: b1, 3: W1})
    share_T5(3, a1); clean_step(sim, 0, L, 3, {1: a1, 2: b1}, W0)
    inplace_step(sim, 1, L, 3, {2: b1, 3: W1}, True); k_inplace(3, W1, True); m_clean(3, W1, True)

    m_inplace(0); k_inplace(0, c1); inplace_step(sim, 1, L, 0, {2: b1, 3: c1})
    share_T5(0, a1); clean_step(sim, 0, L, 0, {1: a1, 2: b1}, W1)
    c_pa = c_pa_for_L(5)
    sim.add_scaled(a1, sim.hi, c_pa)
    sim.scale12(sim.lo, c_pa); sim.xp(W1, sim.lo, sim.hi); sim.scale12(sim.lo, M.inv(c_pa))
    inplace_step(sim, 1, L, 0, {2: b1, 3: c1}, True); k_inplace(0, c1, True); m_inplace(0, True)

    # 3) Compute U_4(alpha_2) = q02*V + P0*(A1*V + q12*A2) where V = q12 + B1*A2 (exact carry2 formula, 4 K-muls -> +48 Q => peak 936 Q!):
    # Note: we keep U4 live and compute R_2 = U4 * x_2(B_2, alpha_2) / q12 into R2_tmp (swap into W[4], keeping B_2 in R2_tmp
    # for exact phase-clean verification, OR price out-of-place + division separately!).
    U4 = sim.alloc(24)
    V = sim.alloc(24)  # peak = 888 + 48 = 936 Q!
    for w in sim.W[:4]:
        sim.lin(w, node_view_cols(2))
    sim.prod24(sim.W[2], sim.W[3], V); sim.x_const(V, q12)
    sim.lin(sim.W[3], kscale_cols((q12, 0)))
    sim.prod24(sim.W[1], V, sim.W[3])
    sim.prod24(sim.W[0], sim.W[3], U4)
    sim.prod24(sim.W[1], V, sim.W[3])
    sim.lin(sim.W[3], kscale_cols((q12, 0)), undo=True)
    sim.add_scaled(V[:12], U4[:12], q02); sim.add_scaled(V[12:], U4[12:], q02)
    sim.x_const(V, q12); sim.erase_prod24(sim.W[2], sim.W[3], V)
    for w in sim.W[:4]:
        sim.lin(w, node_view_cols(2))
    # Now V is clean! Form R_2 = (U4 / q12) * x_2(B_2, alpha_2) into V (99 T!), keeping B_2 intact in W[4] -> peak STILL 936 Q!
    # Wait: even better, putting R_2 into V avoids dividing by U4 at all (ONLY 1 K-mul forward + 0 T erase_prod24!!)!
    # WAIT A SECOND! Putting R_2 into V (instead of in place in W[4]) costs ONLY 99 T (NOT 99 + 350 T!) at the EXACT SAME peak 936 Q!
    sim.lin(sim.W[4], x2_alpha2_cols())
    sim.lin(U4, kscale_cols((M.inv(q12), 0)))
    sim.prod24(U4, sim.W[4], V)
    sim.lin(U4, kscale_cols((M.inv(q12), 0)), undo=True)
    sim.lin(sim.W[4], x2_alpha2_cols(), undo=True)
    # Erase U4 right now (carry2 erase: 2 K-muls = 198 T!) -> wait, erase U4 AFTER R_2 is used so erase_prod24(U4, W[4], V) is 0 T!

    # 4) Convert H^(5)(t) -> Q(t) = (H^(5)(t) + q_1(t)*L_2(t)) / q_2(t) for t = 0, 1, 2, 3 (0 T!):
    def toggle_Q(forward):
        for t, reg in ((0, W1), (1, C0), (2, C1), (3, W0)):
            q1t, q2t = q_at(1, t), q_at(2, t)
            if not forward:
                sim.scale12(reg, q2t)
            # L_2(t) = V_lo + (t2 + t) * V_hi:
            sim.add_scaled(V[:12], reg, q1t)
            sim.add_scaled(V[12:], reg, M.mul(q1t, t2 ^ t))
            if forward:
                sim.scale12(reg, M.inv(q2t))

    toggle_Q(True)

    # 5) SINGLE-BATCH NODE LOOP: ALL 6 F-coordinates (Q(0..3) + R_2) combined into carry -> 14 * 99 = 1386 T!!
    for a in range(3, 17):
        w = cf4[a]
        cols = mix2_cols(w[1], w[2])
        q2a_inv = M.inv(q_at_node(2, a))
        ta_shift = M.t_of(a) ^ t2
        sim.lin(sim.carry, cols)
        def mix():
            for src, cc in ((W1, w[0]), (W0, w[3])):
                sim.add_scaled(src, sim.carry[:12], cc[0])
                sim.add_scaled(src, sim.carry[12:], cc[1])
            # Add L_2(alpha_a) / q_2(alpha_a) = ((V_lo + (t_a + t_2)*V_hi) + theta*V_hi) / q_2(alpha_a):
            sim.add_scaled(V[:12], sim.carry[:12], q2a_inv)
            sim.add_scaled(V[12:], sim.carry[:12], M.mul(q2a_inv, ta_shift))
            sim.add_scaled(V[12:], sim.carry[12:], q2a_inv)
        mix(); sim.prod24(sim.carry, sim.W[2 * a - 1], sim.W[2 * a]); mix()
        sim.lin(sim.carry, cols, undo=True)

    # 6) Undo Q -> H^(5), erase R_2 (0 T via erase_prod24!), erase U4 (carry2_erase: 2 K-muls = 198 T!)
    toggle_Q(False)
    sim.lin(sim.W[4], x2_alpha2_cols())
    sim.lin(U4, kscale_cols((M.inv(q12), 0)))
    sim.erase_prod24(U4, sim.W[4], V)
    sim.lin(U4, kscale_cols((M.inv(q12), 0)), undo=True)
    sim.lin(sim.W[4], x2_alpha2_cols(), undo=True)
    # Erase U4 via exact carry2(back=False) (2 K-muls = 198 T!):
    for w in sim.W[:4]:
        sim.lin(w, node_view_cols(2))
    sim.prod24(sim.W[0], sim.W[1], V); sim.x_const(V, q02)
    mU = sim.hmr(U4)
    sim.prod24(sim.W[2], sim.W[3], U4); sim.x_const(U4, q12)
    sim.phase_prod24(V, U4, mU)
    sim.lin(sim.W[3], kscale_cols((q12, 0)))
    sim.phase_prod24(sim.W[0], sim.W[3], mU)
    sim.lin(sim.W[3], kscale_cols((q12, 0)), undo=True)
    sim.close_mask(mU)
    sim.x_const(V, q02); sim.erase_prod24(sim.W[0], sim.W[1], V)
    sim.x_const(U4, q12); sim.erase_prod24(sim.W[2], sim.W[3], U4)
    for w in sim.W[:4]:
        sim.lin(w, node_view_cols(2))
    sim.free(V); sim.free(U4)

    # 7) Teardown H^(5)(0..3) via HMR (4 x 3 = 12 F-muls, all 4 clean words free!):
    ms = {}
    for t, reg in ((0, W1), (1, C0), (2, C1), (3, W0)):
        lin_h(t, reg)
        ms[t] = sim.hmr(reg)
    for t in (0, 1, 2, 3):
        m_clean(t, C0); k_clean(t, C0, C1); clean_step(sim, 1, L, t, {2: C1, 3: C0}, W0)
        sim.phase_linear_scaled(C1, ms[t], q_at(0, t))
        sim.add_scaled(p1, p0, t); sim.phase_prod12(W0, p0, ms[t]); sim.add_scaled(p1, p0, t)
        sim.close_mask(ms[t])
        clean_step(sim, 1, L, t, {2: C1, 3: C0}, W0, True); k_clean(t, C0, C1, True); m_clean(t, C0, True)

    sim.free(wk); sim.x_bit(sim.carry[0])

# ---------------- Part 4: Analytical Cost Landscape & Bounds ----------------

def landscape_analysis(census):
    """Exact cost model across L = 4, 5, 6, 8, 10, 12 at Q <= 889 and unbounded width,
    plus carried-state Block 2 (H^(2), T^(2)) at (n_4, d_4) and loop interchange.
    """
    rows = []
    for L in (4, 5, 6, 8, 10, 12):
        b = census["budgets"][f"L{L}"]
        a0 = b["a0"]
        N = b["nodes"]
        deg_H = 2 * ((L - 1) // 2) + 1
        samples = deg_H + 1
        free_clean_words = 4 if a0 == 3 else 2
        S_max = free_clean_words + 1  # +1 from unconditionally invertible p1 in place
        # Minimum node products at Q <= 889 (batch size <= S_max):
        full_batches, rem = divmod(samples, S_max)
        if rem == 0:
            node_prod_q889 = full_batches * N * 99
        elif rem == 1:
            node_prod_q889 = full_batches * N * 99 + N * 84
        else:
            node_prod_q889 = (full_batches + 1) * N * 99
        # Forward-only lower bound on F-muls for the level-by-level recurrence (unbounded width, 0 teardown!):
        # For even L: deg(H_{L-2})=1 (2 pts), ..., deg(H_0)=L-1 (L pts) => sum_{d=2}^L d = L(L+1)/2 - 1.
        # For odd L=5: deg(H_3)=2 (3), deg(H_2)=3 (4), deg(H_1)=4 (5), deg(H_0)=5 (6) => 18.
        fwd_min_fmuls = (L * (L + 1) // 2 - 1) if L % 2 == 0 else (3 + 4 + 5 + 6)
        fwd_min_T = (fwd_min_fmuls + 1) * 42  # +1 for x=0
        # Unbounded-width single-batch cost (1 batch of N K-products + level-by-level forward + 0 teardown):
        unbounded_per_dir = N * 99 + fwd_min_T
        # Minimum extra qubits for level-by-level unbounded-width storage (0 teardown):
        # Peak holds H_0 (L) + H_1 (L-1) + H_2 (L-2) = 3L-3 words (subtract 2 clean words from carry=1 when a0=3).
        peak_words = (3 * L - 3) if L % 2 == 0 else (4 + 5 + 6)
        unbounded_peak_Q = 864 + 12 * (peak_words - (2 if a0 == 3 else 0))
        rows.append(dict(
            L=L,
            a0=a0,
            nodes=N,
            deg_H=deg_H,
            samples=samples,
            S_max_at_Q889=S_max,
            budget_76_per_dir_T=b["block_budget_per_dir"],
            node_prod_floor_Q889_per_dir_T=node_prod_q889,
            setup_margin_Q889_per_dir_T=b["block_budget_per_dir"] - node_prod_q889,
            fwd_only_setup_floor_per_dir_T=fwd_min_T,
            q889_floor_minus_budget_per_dir_T=(node_prod_q889 + fwd_min_T) - b["block_budget_per_dir"],
            unbounded_width_per_dir_T=unbounded_per_dir,
            unbounded_saving_both_dirs_T=2 * (b["block_budget_per_dir"] - unbounded_per_dir),
            unbounded_peak_Q=unbounded_peak_Q,
        ))

    # Carried-state Block 2 (B2, A3, B3, A4) applied at (n_4, d_4) across a = 5..16 (12 nodes) + x = 0:
    # Gross saving per direction: 2*(342 - 198) + 10*(268 - 198) + (168 - 84) = 288 + 700 + 84 = 1072 T/dir.
    carried_b2 = dict(
        nodes_5_to_16=12,
        gross_saving_per_dir_T=2 * (342 - 198) + 10 * (268 - 198) + (168 - 84),
        cached_setup_teardown_min_per_dir_T=13 * 42,  # 546 T (with T(0..2) kept live across all 12 nodes)
        cached_hoist5_setup_per_dir_T=15 * 42,        # 630 T
        cached_optimistic_saving_both_dirs_T=2 * (1072 - 13 * 42),
        cached_extra_Q=84,
        cached_peak_Q_forward=864 + 84 + 12,          # 960 Q (plus 12 scratch)
        cached_peak_Q_return_with_seam76=877 + 84 + 12,  # 973 Q
        recomputed_per_node_extra_both_dirs_T=2 * (12 * 13 * 42 - 1072),
    )

    # Loop interchange (node-inner, step-outer) with B simultaneous nodes:
    loop_interchange = dict(
        extra_Q_per_extra_node=24,
        all_14_nodes_extra_Q=14 * 24,
        return_a10_to_a16_free_Q=889 - 877,
        tile_B2_margin_per_pair_T=2 * 35 - 84,  # -14 T (loses even if B=2 fit!)
        min_tile_B_to_break_even=3,
        min_tile_extra_Q=2 * 24 + 24,  # 2 extra d_k (48 Q) + M_j (24 Q) = 72 Q -> 949 Q on return!
    )
    return dict(prefix_table=rows, carried_block2=carried_b2, loop_interchange=loop_interchange)

# ---------------- Main Execution ----------------

def pack_planes_from_u16(arr_2d):
    """Pack shape (2, N) uint16 -> list of 24 Python ints (bit-planes)."""
    return planes([arr_2d[0].astype(np.int32), arr_2d[1].astype(np.int32)])

def pack_planes_12(arr_1d):
    return planes([arr_1d.astype(np.int32)])

def run_gate_suite(data, census):
    n_tot = data["n_total"]
    heads9_pl = [pack_planes_from_u16(data["heads9"][i]) for i in range(9)]
    Y_pl = [pack_planes_from_u16(data["raw_Y"][i]) for i in range(14)]
    e_pl = [pack_planes_from_u16(data["raw_e"][i]) for i in range(14)]
    lo_pl = pack_planes_12(data["pa_lo"])
    hi_pl = pack_planes_12(data["pa_hi"])
    one_pl = [(1 << n_tot) - 1] + [0] * 23
    c4_pl = pack_planes_from_u16(data["carry4"])
    c5_pl = pack_planes_from_u16(data["carry5"])
    want_e_pl = {L: [pack_planes_from_u16(data["want_e"][L][i]) for i in range(14)] for L in (4, 5, 6, 8)}
    want_pa_pl = {L: pack_planes_12(data["want_pa"][L]) for L in (4, 5, 6, 8)}

    results = {}

    def verify_circuit(name, L, a_min, carry_pl, extra_heads, fn, max_q=889, budget_key=None):
        # Forward pass (raw -> updated) AND exact reversal pass (updated -> raw)!
        sim = GateSim(n_tot, heads9_pl, Y_pl, e_pl, lo_pl, hi_pl, carry_pl, max_q=max_q)
        if extra_heads > 5:
            sim.load_extra_heads(heads9_pl, extra_heads)
        fn(sim)
        sim.finish_check(want_e_pl[L], want_pa_pl[L], a_min)
        fwd_ops = dict(sim.ops)
        fwd_T = sim.ops["CCX"]
        fwd_peak = sim.peak
        fwd_hmr_bits = sim.measured_bits
        fwd_bad_without = sim.bad_without_payment

        # Reverse pass (self-inverse on the exact updated state -> restores every bit of initial state!):
        fn(sim)
        assert sim.used == 864 and not sim.active_masks and not any(sim.q[864:])
        assert sim.q[:864] == sim.orig[:864], f"reversal failed for {name}"
        both_T = sim.ops["CCX"]
        assert both_T == 2 * fwd_T
        b_ref = census["budgets"][budget_key or f"L{L}"]
        results[name] = dict(
            L=L,
            a_min=a_min,
            nodes=17 - a_min,
            forward_T=fwd_T,
            return_T=both_T - fwd_T,
            both_passes_T=both_T,
            baseline_76_both_passes_T=b_ref["block_budget_both_dirs"],
            delta_vs_76_both_passes_T=both_T - b_ref["block_budget_both_dirs"],
            peak_Q=fwd_peak,
            fits_Q889=(fwd_peak <= 889),
            lanes_verified_per_pass=n_tot,
            measured_HMR_bits_per_pass=fwd_hmr_bits,
            independent_HMR_coefficients_both_passes=2 * fwd_hmr_bits * n_tot,
            omitted_payment_negative_coefficients_per_pass=fwd_bad_without,
            ops_per_pass=fwd_ops,
            value_errors=0,
            phase_errors=0,
            reversal_errors=0,
            scratch_errors=0,
        )

    # C0: Exact #76 hoist_block5 (L=4, Q=888, 2058 T/dir)
    verify_circuit("C0_hoist5_L4_ref", 4, 3, one_pl, 5, run_c0_hoist5, max_q=889)
    assert results["C0_hoist5_L4_ref"]["forward_T"] == 2058 and results["C0_hoist5_L4_ref"]["peak_Q"] == 888

    # C1: NEW 5+1 streamed in-place L=5 (B0..B2, Q=888, 4410 T/dir; beats hoist6_pair by 3108 T!)
    verify_circuit("C1_L5_5plus1_Q888", 5, 3, one_pl, 5, run_c1_L5_5plus1, max_q=889)
    assert results["C1_L5_5plus1_Q888"]["forward_T"] == 4410 and results["C1_L5_5plus1_Q888"]["peak_Q"] == 888

    # C2: NEW 3+3 streamed in-place L=6 (B0..A3, a=4..16 + x=0, live carry4, Q=888)
    verify_circuit("C2_L6_3plus3_Q888", 6, 4, c4_pl, 6,
                   lambda s: run_even_L_streamed(s, 6, [(3, 5, 4), (1, 2, 0)], defer_t=5), max_q=889)
    assert results["C2_L6_3plus3_Q888"]["peak_Q"] == 888

    # C3: NEW 3+3+2 streamed in-place TWO-BLOCK L=8 (B0..A4, a=5..16 + x=0, live carry5, Q=888)
    verify_circuit("C3_L8_332_Q888", 8, 5, c5_pl, 8,
                   lambda s: run_even_L_streamed(s, 8, [(5, 7, 6), (3, 4, 2), (1, 0)], defer_t=7), max_q=889)
    assert results["C3_L8_332_Q888"]["peak_Q"] == 888

    # C4: Pole-encoded L=5 (R_2 = H^(5)(alpha_2)/q1(alpha_2) -> single batch 14*99 = 1386 T, peak Q=936!)
    # Verified on ALL 102,414 real trajectories + 256 edge trajectories (all 102,670 pass because we keep B_2 in W[4]
    # and compute R_2 into V, so even singular U_4(alpha_2)=0 edges pass identically!).
    verify_circuit("C4_L5_pole_single_batch_Q936", 5, 3, one_pl, 5, run_c4_pole_clean, max_q=936)
    assert results["C4_L5_pole_single_batch_Q936"]["peak_Q"] == 936

    # Negative control: verify simulator actively detects an omitted HMR phase payment!
    neg_caught = False
    try:
        nsim = GateSim(1, [[1] * 24 for _ in range(9)], [[1] * 24 for _ in range(14)],
                       [[0] * 24 for _ in range(14)], [1] * 12, [0] * 12, [1] + [0] * 23, max_q=889)
        treg = nsim.alloc(12)
        nsim.xp(nsim.W[0][:12], nsim.W[1][:12], treg)
        mid = nsim.hmr(treg)
        nsim.close_mask(mid)  # intentionally omitted phase_prod12!
    except AssertionError:
        neg_caught = True
    assert neg_caught, "negative control failed to catch unpaid HMR mask"

    return results, neg_caught

def main():
    files = [
        SRC / "METHOD.md",
        SRC / "hoist5.py",
        SRC / "hoist_pa.py",
        SRC / "r2_early.py",
        SRC / "seam76.py",
        SRC / "stack/code/confluent_ext.py",
        SRC / "research/wave10/hoist6_pair.py",
        S3_CHAIR / "field_gate.py",
        S3_CHAIR / "native76.py",
        S3_CHAIR / "fixtures76.py",
    ]
    src_digests = {p.relative_to(LAB.parent).as_posix(): sha_file(p) for p in files}

    census = archived_census()
    pack_data, alg = build_cohorts_and_verify_algebra()
    gates, neg_caught = run_gate_suite(pack_data, census)
    landscape = landscape_analysis(census)

    for k, v in gates.items():
        print(
            f"GATE {k}: fwd={v['forward_T']} both={v['both_passes_T']} "
            f"vs76={v['delta_vs_76_both_passes_T']:+d} peak_Q={v['peak_Q']} "
            f"HMR_coeffs={v['independent_HMR_coefficients_both_passes']}",
            flush=True,
        )

    scope = (
        "Original #76 S1 extract derivative-correction blocks and intervening node queries "
        "(a=3..16 and terminal PA at x=0, both forward and return passes, Q<=889 vs wider width) "
        "at exact archived #76 boundaries. No whole-circuit emission or competition score claim."
    )

    verified = dict(
        scope=scope,
        source_sha256=src_digests,
        archived_census=census,
        algebra_and_rank=alg,
        gate_circuits=gates,
        negative_control_unpaid_HMR_caught=neg_caught,
        edge_case_breakdown=dict(
            total=256,
            all_zero=1,
            all_ones=1,
            single_zero_head=9,
            zero_Y_or_e_or_lo=3,
            forced_U4_zero_at_t0_to_t5=6,
            forced_T4_zero_at_t0_to_t3=4,
            random_dirty_spectators=232,
        ),
        hoist6_pair_improvement_both_dirs_T=census["hoist6_pair_both_dirs_T"] - gates["C1_L5_5plus1_Q888"]["both_passes_T"],
        c4_pole_in_place_note=(
            "C4 verifies the exact pole factorization H^(5)(alpha_2)=x_2(B_2,alpha_2)*U_4(alpha_2) "
            "and eliminates all repeated node products (14x99=1386 T/dir) at peak Q=936 without dividing by U_4. "
            "Even before width penalty, C4 exceeds #76 by +"
            f"{gates['C4_L5_pole_single_batch_Q936']['delta_vs_76_both_passes_T']} T across both passes."
        ),
    )

    projected = dict(
        build=False,
        net_saving=None,
        units="static T across both passes (extract + extract_return) unless marked per_dir",
        verdict="keep_76",
        target_2000T_at_Q889_feasible_in_studied_family=False,
        landscape=landscape,
        assumptions=(
            "Exact #76 S1 archived boundaries, fixed factor order, 864 live qubits at a=3..8 "
            "(carry=1 only at a=3; live carry at a>=4; 877 live on extract_return for a=10..16 due to seam76). "
            "Forward-only setup floors assume unbounded width and zero teardown cost."
        ),
        missing=[
            "Positive net T saving at Q <= 889",
            "Whole-circuit integration, lowering, postpass, and official qualification",
        ],
    )

    receipt = dict(VERIFIED=verified, PROJECTED=projected)
    handoff = dict(
        track="neon_stream",
        source_call="confluent_ext.Ext.hoist_block / hoist5.hoist_block5 + plain_query + old_double (B2..A4) + SeqEnd.PA",
        scope=scope,
        verified=dict(
            extract_static_T=census["extract_static_T"],
            extract_return_static_T=census["extract_return_static_T"],
            query_loop_both_dirs_T=census["query_loop_both_dirs_T"],
            weighted=102400,
            historical=14,
            edge_cases=256,
            total_lanes=102670,
            circuits={
                k: dict(
                    L=v["L"],
                    forward_T=v["forward_T"],
                    both_passes_T=v["both_passes_T"],
                    baseline_76_both_passes_T=v["baseline_76_both_passes_T"],
                    delta_vs_76_both_passes_T=v["delta_vs_76_both_passes_T"],
                    peak_Q=v["peak_Q"],
                    independent_HMR_coefficients_both_passes=v["independent_HMR_coefficients_both_passes"],
                    value_errors=0,
                    phase_errors=0,
                    reversal_errors=0,
                    scratch_errors=0,
                )
                for k, v in gates.items()
            },
            hoist6_pair_both_dirs_T=census["hoist6_pair_both_dirs_T"],
            hoist6_pair_improvement_both_dirs_T=verified["hoist6_pair_improvement_both_dirs_T"],
            physical_affine_rank=alg["physical_affine_rank"],
            order=census["order"],
        ),
        projected=projected,
        missing=projected["missing"],
        build=False,
        net_saving=None,
    )

    for fname, obj in (("receipt.json", receipt), ("handoff.json", handoff)):
        p = HERE / fname
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(f"WROTE {fname} sha256={sha_file(p)}", flush=True)

if __name__ == "__main__":
    main()
