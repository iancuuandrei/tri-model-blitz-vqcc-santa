# SPDX-License-Identifier: Apache-2.0
"""Fixed public DQI RS [4095,4025,71]. Single CPU, standalone numerical check.
Apache-2.0 provenance: Syed Asad Ali's v12 and #76 confluent_ext, endnode,
terminal67, ripple_seed, carry_flip, the R30 neon_bridge reference and tensors.
New here: norm-one quotient, compact transport, observability cut, tail parking,
word inverse and bit-plane Gram shear. No prior entry point or circuit writer.
"""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
SRC = LAB / "source76"
REF = LAB / "free_width_arch_30/neon_bridge/check.py"
TAPE = LAB / "free_width_arch_06/tmp/tape.npy"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert sha(REF) == "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
spec = importlib.util.spec_from_file_location("r30_words", REF)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
TBL = r.build_76_tables()
K, NODE, SHIFT = TBL["kap"], TBL["slot_node"], TBL["t_of"]
assert TBL["order"] == (0, 1, 2, 10, 15, 11, 14, 12, 13, 9, 5, 3, 8, 4, 16, 7, 6)
F, DEL = np.int32, 2048
m, inv, sq, rt = r.mul, r.INV, r.SQ, r.SQRT
add, scale, times, norm, recip = r.kadd, r.kscale, r.kmul, r.knorm, r.kinv0

def conj(x):
    return x[0] ^ x[1], x[1]

def select(flag, x, y):
    return np.where(flag, x[0], y[0]), np.where(flag, x[1], y[1])

def nz(x):
    return (x[0] | x[1]) != 0

def node(x, a):
    return x[0] ^ m(SHIFT[a], x[1]), x[1]

def swap(f, x, y):
    return np.where(f, y, x), np.where(f, x, y)

def same(x, y):
    return (x[0] == y[0]) & (x[1] == y[1])

def count(flag):
    return int(np.count_nonzero(flag))

def diffrows(x, y):
    return (x != y).reshape(-1, x.shape[-1]).any(axis=0)

def digest(a):
    return hashlib.sha256(a.astype("<u2", copy=False).tobytes()).hexdigest()

def factors(head, a, i):
    k = K[a] ^ K[NODE[i]]
    p = node(head, a)
    if i & 1:
        return p, (rt[head[1]], 0), k, 1
    g, h = TBL["gam_tab"][NODE[i], a]
    return p, (rt[head[0]] ^ m(g, rt[head[1]]), m(h, rt[head[1]])), k, k

def gram(n, d, e):
    return norm(n), norm(d), times(d, conj(n)), times(e, conj(select(nz(n), n, d)))

def step(state, args, backwards=False):
    """C=e*bar(n) except at n=0, where C=e*bar(d). No stored zero flag."""
    x, y, b, c = state
    p, t, k, u = args
    i, j = p
    if backwards:
        a = y
        z = add(scale(conj(b), k), scale(p, a))
        d = m(sq[k], x) ^ m(i, z[1]) ^ m(j, z[0]) ^ m(norm(p), a)
        v = scale(c, u)
        w = scale(times(v, conj(b)), inv[x])
        orig = select(a == 0, scale(v, k), select(x == 0, v, w))
        return a, d, z, add(orig, scale(t, a))
    # Five F shears in the same order used by the bit-plane primitive.
    d = y ^ m(j, b[0])
    hi = b[1] ^ m(j, x)
    d ^= m(i, hi)
    lo = b[0] ^ m(i, x)
    d ^= m(sq[i] ^ r.KAP_MUL[sq[j]], x)
    an = m(inv[sq[k]], d)
    bn = scale(conj((lo, hi)), inv[k])
    v = add(c, scale(t, x))
    w = scale(times(v, bn), inv[x])
    cn = select(x == 0, scale(c, inv[k]), select(an == 0, v, w))
    return an, x, bn, scale(cn, inv[u])

def crank(a, d, b, c, f):
    # When a=0, C already uses d as anchor. The basis view of B is unchanged at B=0.
    a, d = swap(f, a, d)
    return a, d, select(f, conj(b), b), c

def normalize(g, a, first):
    x, d, b, c = g
    f = (x == 0) & (a >= first)
    x, d, b, c = crank(x, d, b, c, f)
    carry = inv[x]
    pa = node(scale(b, carry), a)
    v = add(scale(c, carry), (rt[pa[1]], 0))
    pb = node(r.ksq(recip(v)), a)
    return pa, pb, carry, f

def unpack(pa, pb, carry, a, f):
    x = inv[carry]
    p = node(pa, a)
    v = add(r.ksqrt(recip(node(pb, a))), (rt[pa[1]], 0))
    # The discarded D is deterministically computable only at a unit anchor.
    return crank(x, m(x, norm(p)), scale(p, x), scale(v, x), f)

def start(carry, y, e):
    b = scale(conj(y), carry)
    return m(carry, norm(y)), carry, b, select(nz(y), times(b, e), scale(e, carry))

def finish(g):
    a, d, b, c = g
    return d, scale(conj(b), inv[d]), select(nz(b), times(c, recip(b)), scale(c, inv[d]))

def init_geometry(raw):
    t = r.lin_vec(TBL["mat_Y"], raw)
    tp = r.lin_vec(TBL["mat_Yp"], raw)
    end = r.lin_vec(TBL["mat_end"], raw)
    geom = np.empty((33, 2, raw.shape[1]), F)
    geom[0] = t[0]
    for a in range(1, 17):
        geom[2*a-1] = t[a]
        geom[2*a] = add(scale(r.ksqrt(tp[a]), rt[K[0] ^ K[a]]), r.ksqrt(t[a]))
    return geom, end

def rank(rows):
    piv = {}
    for w in rows:
        while w:
            j = w.bit_length()
            if j not in piv:
                piv[j] = w
                break
            w ^= piv[j]
    return len(piv)

def observe(g, untouched, a, i):
    # Fixed continuations 1,2. End readout must be affine in the putative cut.
    k = K[a] ^ K[NODE[i]]
    assert not i & 1
    n = len(g[0])
    states = []
    ok = g[0] != 0
    for p in (1, 2):
        v = np.full(n, p, F)
        o = step(g, ((v, np.zeros_like(v)), (rt[v], 0), k, k))
        states.append(np.stack([o[0], *o[2], *o[3]]))
        ok = ok & (o[0] != 0)
    idx = np.flatnonzero(ok)[:2048]
    base = [(1 << len(idx))-1] + r.pack_planes(untouched[:, idx].T)
    y1, y2 = [r.pack_planes(y[:, idx].T) for y in states]
    base_rank = rank(base)
    joint = rank(base+y1+y2)
    assert joint - base_rank == 96
    return dict(place=a, before_slot=i, samples=len(idx), untouched_words=len(untouched),
                constant_plus_untouched_rank=base_rank, continuation_1_rank=rank(base+y1)-base_rank,
                both_rank_mod_untouched=joint-base_rank,
                joint_rank=joint, bits_available=876-792, deficit=joint-base_rank-84)

def extract(geom, end, first, audit=False, gates=None):
    P = np.zeros_like(geom)
    P[0] = node(recip(geom[0]), 0)
    carry = np.ones(geom.shape[-1], F)
    flags = {}
    residual = np.zeros_like(carry, bool)
    bad = ~nz(geom[0])
    stats = Counter()
    obs = []
    for a in range(1, 17):
        s = 2*a-1
        g = start(carry, geom[s], geom[s+1])
        for i in range(s):
            if audit and i == s-1 and a in (4,8,12,16):
                # Ignore the current control, which takes a fixed value in each continuation.
                outside = np.vstack((P[:s-1].reshape(-1, len(carry)),
                                     geom[s+2:].reshape(-1, len(carry)), end))
                assert len(outside)==64
                obs.append(observe(g, outside, a, i))
            stats["zero_before_old_half"] += count((g[0]==0)&~bad)
            g = step(g, factors(P[i], a, i))
            stats["zero_after_old_half"] += count((g[0]==0)&~bad)
        pa, pb, nc, f = normalize(g, a, first)
        if a==16 and gates is not None:
            # First 31 heads + end words remain allocated.
            trial = cell(g, f, a, spectator=np.vstack((P[:31].reshape(-1,len(f)),end)).T)
            assert trial["forward_T"]==445 and trial["return_T"]==878 and trial["masks"]==465
            for key in ("rows","flagged","zero_PB","not_flagged_zero_PA","paid_mask_rows"):
                gates[key] += trial[key]
        stats["tail_swaps"] += count(f & ~bad)
        bad |= nc == 0
        stats["zero_second"] += count(~nz(pb) & ~bad)
        stats["nonzero_second_on_swap"] += count(f & nz(pb) & ~bad)
        stats["zero_first_without_swap"] += count(~nz(pa) & ~f & ~bad)
        flags[a] = f
        q = unpack(pa, pb, nc, a, f)
        residual |= (g[0]!=q[0]) | (g[1]!=q[1]) | ~same(g[2],q[2]) | ~same(g[3],q[3])
        P[s], P[s+1] = pa, pb
        carry = nc
    assert not (residual & ~bad).any()
    return P, carry, flags, bad, stats, obs

def restore(P, carry, E, flags, first):
    out = np.empty_like(P)
    wrong = np.zeros_like(E)
    for a in range(16, 0, -1):
        s = 2*a-1
        f = E if a >= first else np.zeros_like(E)
        wrong |= f != flags[a]  # comparison only
        g = unpack(P[s], P[s+1], carry, a, f)
        if a>first:
            E = f & ~nz(P[s-1])
        for i in reversed(range(s)):
            g = step(g, factors(P[i], a, i), True)
        carry, out[s], out[s+1] = finish(g)
    out[0] = recip(node(P[0], 0))
    return out, carry, wrong


def terminal_chain(P, loc, init, backwards=False):
    pi, sg = TBL["pi_sg"][loc]
    if backwards:
        n, d, e = init
    else:
        d, q, v = init
        n = m(d, q)
        e = m(m(d, rt[pi[0]]), rt[v] ^ m(rt[sg[0]], rt[q]))
    for i in (reversed(range(33)) if backwards else range(33)):
        h, dh = P[i] if loc else P[i, ::-1]
        k = K[NODE[i]] if loc else 1
        z = m(rt[pi[i]], rt[dh] ^ m(rt[sg[i]], rt[h]))
        if backwards:
            n, d, e = d, m(k, n) ^ m(h, d), e ^ m(z, d)
        else:
            n, d, e = m(d ^ m(h, n), inv[k]), n, e ^ m(z, n)
    if backwards:
        q = m(n, inv[d])
        v = m(sq[m(e, inv[d])], inv[pi[0]]) ^ m(sg[0], q)
        return d, q, v
    return n, d, e

def seed(P, end, lam):
    # #76 sequential terminal, including the scale on the physical register.
    n, d, e = terminal_chain(P, True, (lam, *end[:2]))
    s = n == 0
    n, d = swap(s, n, d)
    T = inv[n]
    a, b = m(d, T), sq[m(e, T)]
    n, d, e = terminal_chain(P, False, (T, *end[2:]))
    n, d, e = d ^ m(b, n), n, e ^ m(rt[a], n)
    n, d = swap(s, n, d)
    cm = n==0
    n, d = swap(cm, n, d)
    h, C = s & cm, cm & ~s
    U = inv[n]
    p0, p1, q0, q1 = a, b, sq[m(U, e)], m(U, d) ^ np.where(s, b, 0)
    p0, q1 = swap(s, p0, q1)
    p1, q0 = swap(s, p1, q0)
    p0, p1 = swap(C, p0, p1)
    d0, d1 = m(q0, U), m(q1, U)
    sg, d0 = swap(C, U, d0)
    D2 = sg ^ m(p1, d1)
    off = np.where(h, D2, 0)
    D1 = m(p0, d1) ^ m(p1, d0) ^ off
    D0 = m(p0, d0) ^ r.KAP_MUL[off]
    d0, d1 = swap(s ^ C, d0, d1)
    D0, D2 = swap(s ^ C, D0, D2)
    guard = h & ~nz(P[18])
    D0 ^= np.where(guard, P[17,0], 0)
    D2 ^= np.where(guard, P[17,1], 0)
    return np.stack((d0,d1)), np.stack((D0,D1,D2)), U, (s,cm,guard), (p0,p1)

def unseed(H, N, D, last_ripple):
    d0, d1 = N
    D0, D1, D2 = D
    h = (d0==0)&(d1==0)
    guard = h & ~nz(H[18])
    x, y = H[17].copy(), H[19].copy()
    packed = np.stack((D0 ^ D1, D2 ^ r.KAP_MUL[D1]))
    H[17] = np.where(guard, x ^ y ^ packed, x)
    H[19] = np.where(guard, packed, y)
    D0 = np.where(guard, x[0] ^ D1, D0)
    D2 = np.where(guard, x[1] ^ r.KAP_MUL[D1], D2)
    C = (d0==0) & (D0==0)
    s = (d0==0) ^ C
    cm = C ^ h
    D0, D2 = swap(s^C, D0, D2)
    d0, d1 = swap(s^C, d0, d1)
    off = np.where(h, D2, 0)
    p0 = m(D0 ^ r.KAP_MUL[off], inv[d0])
    p1 = m(D1 ^ off ^ m(p0,d1), inv[d0])
    tmp = np.stack((p1,p0))
    for j in range(31, last_ripple-1, -2):
        f = ~nz(H[j+1])
        right = tmp if j==31 else H[j+2]
        H[j], right[:] = swap(f, H[j], right)
    p1, p0 = tmp
    returned_p = (p0,p1)
    u, d0 = swap(C, D2 ^ m(p1,d1), d0)
    u = inv[u]
    q0, q1 = m(d0,u), m(d1,u)
    p0,p1 = swap(C,p0,p1)
    p0,q1 = swap(s,p0,q1)
    p1,q0 = swap(s,p1,q0)
    q1 ^= np.where(s,p1,0)
    n, d, e = u, m(q1, u), m(rt[q0], u)
    n, d = swap(cm, n, d)
    n, d = swap(s, n, d)
    T, w, z = terminal_chain(H, False, (d, n ^ m(p1,d), e ^ m(rt[p0],d)), True)
    n, d, e = inv[T], m(p0,inv[T]), m(rt[p1],inv[T])
    n, d = swap(s,n,d)
    E = s & (e==0) & ~nz(H[32])
    lam, v, t = terminal_chain(H, True, (n,d,e), True)
    return lam, np.stack((v,t,w,z)), E, (s,cm,guard), returned_p

def synthesis(P, N, D):
    for i in range(32,-1,-1):
        nxt = np.zeros((len(D)+1,D.shape[1]), F)
        nxt[:-2] ^= m(K[NODE[i]], N)
        nxt[1:-1] ^= N
        nxt[2:] ^= N
        nxt[:-1] ^= m(D, P[i,0])
        nxt[1:] ^= m(D, P[i,1])
        N, D = D, nxt
    return N, D

def unroll(N,D):
    # Native CRT closing uses division by D_old at alpha and r evaluations.
    # Polynomial division equals those r evaluations when the remainder is 0.
    H = np.zeros((33, 2, D.shape[1]), F)
    lost = np.zeros(D.shape[1], bool)
    zero = np.zeros(D.shape[1], F)
    for i in range(33):
        a = NODE[i]
        k = K[a]
        den = node(r.poly_mod_quad_vec(N,k),a)
        num = node(r.poly_mod_quad_vec(D,k),a)
        H[i] = node(times(num,recip(den)),a)
        zero += ~nz(den)
        v = D.copy()
        v[:-1] ^= m(H[i,0],N)
        v[1:] ^= m(H[i,1],N)
        q, rem = r.poly_divmod_quad_vec(v,k)
        lost |= nz(rem)
        N, D = q, N
    return H, N, D, lost, zero

def original_places():
    # Corresponds to source76/chart63.py::places, independent of R30 scan.
    w = r.sweight
    candidates = sorted((2*w(2*i) + w(r.skap_raw(i)) + w(r.sinv(r.skap_raw(i))), r.skap_raw(i))
                        for i in range(17,2048))
    x = [v for _,v in reversed(candidates[:8])]
    return x[1:]+x[:1]

def s3_domain(D, places):
    a = rt[D[1::2]]
    b0 = rt[D[::2]]
    b = b0[:17] ^ m(m(b0[17],inv[a[17]]),a[:17])
    hit = Counter()
    ok = a[-1]!=0
    for j,k in enumerate(places):
        for t in (1,2):
            u,v = r.poly_mod_quad_vec(a,k)
            x,y = r.poly_mod_quad_vec(b,k)
            den = inv[sq[x] ^ m(x,y) ^ m(k,sq[y])]
            hit[f"div{t}_{j}"] += count(ok & (den==0))
            ok &= den!=0
            c = m(m(u,x^y) ^ m(k,m(v,y)),den)
            d = m(m(u,y) ^ m(v,x),den)
            q = a.copy()
            q[:-1] ^= m(c,b)
            q[1:] ^= m(d,b)
            a,b = b,r.poly_divmod_quad_vec(q,k)[0]
    hit["leaf"] += count(ok & (b[0]==0))
    return +hit

def complexity(raw):
    # Diagnostic only, Berlekamp-Massey degree from the 70 moments.
    B = raw.shape[1]
    d = np.zeros(B, F)
    c = np.zeros((71,B), F)
    c[0] = 1
    v = np.zeros_like(c)
    v[1] = 1
    for i in range(70):
        delta = np.bitwise_xor.reduce(m(c[:i+1],raw[i::-1]),axis=0)
        grow = (delta!=0) & (2*d<=i)
        prev = c
        c = c ^ m(v,delta)
        v[1:] = np.where(grow,m(prev[:-1],inv[delta]),v[:-1])
        d = np.where(grow,i+1-d,d)
    return d

def inverse_geometry():
    rows = []
    for a in range(17):
        rows.extend(TBL["mat_Y"][a])
        if a:
            rows.extend(TBL["mat_Yp"][a])
    rows.extend(TBL["mat_end"])
    g = np.array(rows,dtype=F)
    assert g.shape==(70,70)
    w = np.concatenate((g,np.eye(70,dtype=F)),axis=1)
    for i in range(70):
        j = i+int(np.flatnonzero(w[i:,i])[0])
        w[[i,j]] = w[[j,i]]
        w[i] = m(w[i],inv[w[i,i]])
        c = w[:,i].copy()
        c[i] = 0
        w ^= m(c[:,None],w[i])
    assert np.array_equal(w[:,:70],np.eye(70,dtype=F))
    return w[:,70:]

IG = inverse_geometry()

def ungeometry(geom, end):
    rows = list(geom[0])
    for a in range(1,17):
        y = geom[2*a-1]
        rows.extend(y)
        rows.extend(scale(add(y,r.ksq(geom[2*a])),inv[K[0]^K[a]]))
    rows.extend(end)
    return r.lin_vec(IG,np.array(rows,dtype=F))

def distribution(x):
    return {str(k):int(v) for k,v in zip(*np.unique(x,return_counts=True))}

def words(raw, places, audit=False, small=False, first=1, last_ripple=1,gates=None):
    fail, refD, refN, refP0, _ = r.run_76_batch(raw)
    geom, end = init_geometry(raw)
    P, lam, flags, bad, stats, obs = extract(geom, end, first, audit, gates)
    assert np.array_equal(refP0, P[0])
    N, D, gain, ctrl, p = seed(P, end, lam)
    N, D = synthesis(P,N,D)
    H, n, d, rem, zero = unroll(N,D)
    before = diffrows(H, P)
    c, e, f, uctrl, up = unseed(H,n,d,last_ripple)
    raw2, one, flags_bad = restore(H,c,f,flags,first)
    classes = Counter(x or "ok" for x in fail)
    reg = np.array([not x for x in fail])
    proj = diffrows(m(refN,gain), N) | diffrows(m(refD,gain), D)
    wrong = dict(extract_pivot_failure=bad, degree_below_35=D[35]==0, zero_terminal_gain=gain==0,
                 projective_pair=proj, closing_nondivisible=rem, heads_before_ripple=before,
                 heads_after_ripple=diffrows(H,P), terminal_flags=diffrows(np.stack(uctrl),np.stack(ctrl)),
                 terminal_p=~same(up,p), terminal_carry=c!=lam, terminal_words=diffrows(e,end),
                 reverse_tail_flags=flags_bad, initial_carry=one!=1, restored_geometry=diffrows(raw2,geom))
    assert not (rem & reg).any()
    assert not (bad & reg).any()
    returned = ungeometry(raw2,e)
    wrong["restored_moments"] = diffrows(returned, raw)
    exc = {}
    if small:
        deg = complexity(raw)
        exc["degree_counts"] = distribution(deg)
        for tag, mask in {"failed_reference":~reg, "wrong_heads":reg & wrong["heads_after_ripple"],
                          "wrong_moments":reg & wrong["restored_moments"], "wrong_prior":reg & before}.items():
            exc[tag] = dict(by_degree=distribution(deg[mask]),
                            slots_wrong_after_ripple=distribution(np.nonzero((H!=P).any(axis=1)&mask)[0]))
    stats.update({"rows":len(fail), "terminal_s":count(ctrl[0]&reg), "terminal_cm":count(ctrl[1]&reg),
                  "terminal_h":count(ctrl[0]&ctrl[1]&reg), "escrow":count(ctrl[2]&reg),
                  "native_closing_zero_denominators":int(zero[reg].sum()),
                  "nontrivial_gain":count((gain!=1)&reg)})
    # A nonzero remainder invalidates the shortcut and is always an exception.
    for name, scope in (("passing",reg), ("failed_reference",~reg)):
        for tag,mask in wrong.items():
            stats[name+"_"+tag] += count(scope & mask)
    ok = np.flatnonzero(reg)
    if len(ok):
        stats["passing_full_congruence_errors"] += r.verify_congruence_batch(raw[:,ok],D[:,ok],N[:,ok],TBL["U"])
        for tag,v in s3_domain(D[:,ok],places).items():
            stats["s3_domain_"+tag] += v
    if first==1 and last_ripple==1:
        if (~reg).any():
            stats["exception_congruence_errors"] += r.verify_congruence_batch(raw[:,~reg],D[:,~reg],N[:,~reg],TBL["U"])
            for tag,v in s3_domain(D[:,~reg],places).items():
                stats["exception_s3_domain_"+tag] += v
        stats["roundtrip_errors"] += count(wrong["restored_moments"]|flags_bad|(one!=1)|rem)
    return stats, classes, obs, exc, D, N, returned


def recover_roots(raw,D,N):
    # Small suites only. Reconstruct the moments of all nonzero base-field
    # roots with the original U gain, without reading support or masks.
    sent = np.zeros_like(raw)
    cnt = np.zeros(len(raw.T), F)
    multi = np.zeros_like(cnt)
    extra = np.zeros_like(cnt)
    for k in range(1,4096,128):
        x = np.arange(k,min(k+128,4096),dtype=F)[:,None]
        h = D[-1]
        for v in D[-2::-1]:
            h = v ^ m(h,x)
        ix, iy = np.nonzero(h==0)
        if not len(ix):
            continue
        z = x[ix,0]
        dp, nm = D[35,iy], N[34,iy]
        for v in D[33::-2]:
            dp = v[iy] ^ m(dp,sq[z])
        for v in N[33::-1]:
            nm = v[iy] ^ m(nm,z)
        val = m(nm,inv[m(TBL["U_eval"][z],dp)])
        np.add.at(cnt,iy,1)
        np.add.at(multi,iy,dp==0)
        np.add.at(extra,iy,val==0)
        for j in range(70):
            np.bitwise_xor.at(sent[j],iy,val)
            val = m(z,val)
    return dict(rows=len(cnt), checked_base_points=4095, repeated_roots=int(multi.sum()),
                zero_amplitudes=int(extra.sum()), moments_wrong=count(diffrows(raw,sent)),
                number_of_roots=distribution(cnt), count_disagrees_with_BM=count(cnt!=complexity(raw)))

def cohorts(tape,places):
    results = {}
    for tag,i,j in [("weighted",0,102400),("historical",102400,102414),("directed",102414,103078)]:
        stats, reasons, gates = Counter(), Counter(), Counter()
        streams = {k:hashlib.sha256() for k in ("moments","restored","D","N")}
        for step0 in range(i,j,4096):
            raw = np.ascontiguousarray(tape[step0:min(step0+4096,j),:70].T,dtype=F)
            st,reason,_,exc,D,N,back = words(raw,places,small=tag!="weighted",gates=gates)
            stats.update(st)
            reasons.update(reason)
            for name,data in zip(streams,(raw,back,D,N),strict=True):
                streams[name].update(data.T.astype("<u2",copy=False).tobytes())
        hashes = {k:v.hexdigest() for k,v in streams.items()}
        assert hashes["moments"]==hashes["restored"] and gates["rows"]==stats["rows"]
        result = dict(stats=stats,reference=reasons,sha256_rows_le_u16=hashes,place16_gate_cell=gates)
        if tag!="weighted":
            result["degrees"] = exc
            result["root_replay"] = recover_roots(raw,D,N)
        results[tag] = result
        print(tag,+stats,reasons,flush=True)
    return results


# Reversible cut of the proposed system. Only this cell and the Gram block
# below have gate-level evidence. 66 unrelated words remain allocated.
def planes(*xs):
    return r.pack_planes(np.stack(xs,axis=1))

def multiple(s, src, dst):
    masks = []
    for j in range(0,len(dst),12):
        y = dst[j:j+12]
        tmp = s.alloc(12)
        s.product(src,y,tmp)
        s.swap(tmp,y)
        masks.extend(s.hmr(tmp))
    return masks

def ipay(s, debt, x):
    s.pay(debt[0]+debt[1], r.linear_cols(s.get(x), r.tower(12)[0]))

def inverse_phase(s, x, callback):
    """Expose the inverse in two 6-bit linear views, without a 12-bit copy.
    Callback only contracts linear and quadratic phases. It writes no qubit.
    """
    t = s.T
    s.conj(x, True)
    a,b = x[:6], x[6:]
    child = r.norm_alloc(s,x)
    data = r.narrow19(s,child)
    r.settle_narrow19(s,data,r.norm_form(s,x))
    for j,h in enumerate((a,b)):
        if not j:
            s.add(a,s.get(b))
        p = s.alloc(6)
        s.product(h,child,p)
        coeffs = [0]*12
        coeffs[6*j:6*j+6] = s.get(p)
        callback(r.linear_cols(coeffs,r.tower(12)[1]))
        s.pay(s.hmr(p),r.fields_mul(s.get(h),s.get(child)))
        if not j:
            s.add(a,s.get(b))
    s.conj(child,True)
    mm = s.hmr(child)
    c = r.norm_alloc(s,x)
    r.phase_inverse_six(s,c,mm)
    s.pay(s.hmr(c),r.norm_form(s,x))
    s.conj(x,False)
    assert s.T-t==83

def phase_div(s, x, v, debt, old_inv=None, conjugate=False, corrupt=False):
    # All products below are classical-mask contractions, not value gates.
    # Record the two partial phase coefficient vectors, XOR and compare.
    outs = [0]*24
    old = [0]*12
    def add_phase(p):
        for j,q in enumerate(p):
            old[j] ^= q
        v0 = r.bar_planes(s.get(v)) if conjugate else s.get(v)
        for k in (0,12):
            for j,q in enumerate(r.fields_mul(v0[k:k+12],p)):
                outs[k+j] ^= q
    inverse_phase(s,x,add_phase)
    if old_inv is not None:
        s.pay(old_inv[0]+old_inv[1],r.linear_cols(old,r.tower(12)[0]))
    if corrupt:
        outs[0] ^= s.one
    s.pay(debt,outs)

def inverse_K(s,x):
    n = r.norm_alloc(s,x)
    debt = r.inv12_64(s,n)
    r.settle_inv12_masks(s,*debt,x)
    s.add(x[:12],s.get(x[12:]))
    mark = multiple(s,n,x)
    s.pay(s.hmr(n), r.norm_form(s,x))
    # An invertible change in the classical masks, to polynomial coordinates.
    return r.bar_planes(mark)

def sh(s,w,b):
    s.add(w[:12],r.linear_cols(s.get(b[12:]),[int(rt[1<<j]) for j in range(12)]))

def cell(g, flag, a=16, damage="", spectator=None):
    """A,D,B,C <-> (1/A,PA,PB) on the flagged norm chart, including inv0.
    Reverse input E is supplied at the real boundary (853 Q). The word replay
    separately derives it from terminal data and the chain of second heads.
    """
    x,d,b,c = g
    n = len(x)
    data = np.zeros((n,72),dtype=r.Z)
    data[:,:6] = np.stack([x,d,*b,*c],axis=1)
    if spectator is not None:
        data[:,6:] = spectator
    s = r.Sim(data,876)
    wires = list(range(864))
    init = s.get(wires)
    A,D,B,C = wires[:12],wires[12:24],wires[24:48],wires[48:72]
    def view(w):
        s.add(w[:12],r.scale12(s.get(w[12:]),SHIFT[a]))
    def controlled_add(f,u,v):
        for l,h in zip(u,v):
            s.ccx(f,l,h)
    s.stage = "pivot_select"
    f = s.new()
    r.zero_test(s,A,f)
    controlled_add(f,D,A)  # D kept in its original coordinates
    mf = s.hmr([f])
    md = s.hmr(D)
    assert s.live==852
    s.stage = "base_scale"
    ma = r.inv12_64(s,A)
    mb = multiple(s,A,B)
    mc = multiple(s,A,C)
    view(B)
    sh(s,C,B)
    s.stage = "second_inverse"
    mY = inverse_K(s,C)
    s.set(C,r.linear_cols(s.get(C),[r.em(1<<j,1<<j) for j in range(24)]))
    view(C)
    p,q,l,fword = normalize(g,a,1)
    assert np.array_equal(fword,flag)
    assert s.live==852 and s.get(A+B+C)==planes(l,*p,*q)
    assert s.get(wires[72:])==init[72:]
    out_debt = s.open
    fwd = s.T
    # Return, after unrelated stages restored (1/A, PA, PB).
    s.stage = "park_E"
    E = s.new()
    s.v[E] = int.from_bytes(np.packbits(flag,bitorder="little"),"little")
    s.pay(mf,s.get([E]))
    s.cswap(E,A,B[:12])
    if damage!="parking":
        r.zero_test(s,A,E)
    s.release([E])
    assert s.live==852
    s.stage = "second_return"
    view(C)
    s.set(C,r.linear_cols(s.get(C),[r.power(1<<j,1<<23,r.em) for j in range(24)]))
    mV = inverse_K(s,C)
    s.pay(mY,s.get(C))
    k = r.norm_alloc(s,C)
    phase_div(s,k,C,mV,conjugate=True,corrupt=damage=="reciprocal")
    s.pay(s.hmr(k),r.norm_form(s,C))
    s.stage = "unpark_E"
    E = s.new()
    r.zero_test(s,A,E)
    s.cswap(E,A,B[:12])
    sh(s,C,B)
    view(B)
    s.stage = "return_C"
    inverse_debt = r.inv12_64(s,A)
    ipay(s,ma,A)
    old = multiple(s,A,C)
    s.pay(mc,s.get(C))
    phase_div(s,A,C,old,inverse_debt)
    assert s.live==853
    # The low bit of N(PA) shares E.  f=1 => PA=0, D_orig=A_selected.
    s.stage = "shared_norm_bit"
    extra = s.alloc(11)
    W = [E]+extra
    s.add(W,r.norm_form(s,B))
    s.charge(42)
    newD = s.alloc(12)
    s.product(A,W,newD)
    nd = r.norm_form(s,B)
    s.pay(s.hmr(extra),nd[1:])
    # Linear square terms are free. The low bit of a*b uses 12 independent
    # binary rows, one control in each half, so is exactly twelve CCX.
    projected = r.linear_cols(s.get(B[:12]),r.sqcols(12,1))[0]
    projected ^= r.linear_cols(s.get(B[12:]),r.sqcols(12,DEL))[0]
    for j,v in enumerate(B[:12]):
        row = tuple(k for k in range(12) if r.pm(1<<j,1<<k)&1)
        assert row
        projected ^= s.v[v] & r.planes_xor(s.get(B[12:]),row)
        s.charge(1)
    assert projected==nd[0]
    s.add([E],[projected])
    if damage=="norm":
        md[0] ^= s.one
    s.pay(md,s.get(newD))
    controlled_add(E,newD,A)
    r.zero_test(s,A,E)
    s.release([E])
    s.stage = "return_B"
    # If old A=0 then PA=0, so the 0/0 repayment is exact here as well.
    old = multiple(s,A,B)
    s.pay(mb,s.get(B))
    phase_div(s,A,B,old)
    assert s.live==864 and s.peak==876 and s.open==0 and s.pairs==s.H*n
    assert s.get(A+newD+B+C+wires[72:])==init
    return dict(rows=n, flagged=count(flag),zero_PB=count(~nz(q)),not_flagged_zero_PA=count(~flag&~nz(p)),
                peak=s.peak, forward_T=fwd, return_T=s.T-fwd, static_T=s.T, breakdown=dict(s.count),
                masks=s.H, pending_across=int(out_debt), paid_mask_rows=s.pairs, final_debts=s.open)

def check_cells():
    rng = np.random.default_rng(763011)
    n = 4096
    v = rng.integers(0,4096,size=(6,n),dtype=F)
    z = np.arange(n)
    v[0:2, z%7==0] = 0
    v[2:4, z%7==1] = 0
    v[4:6, z%14<=1] = 0
    null = (~nz(v[:2])) & (~nz(v[2:4]))
    v[2,null] = 1
    g = gram(v[:2],v[2:4],v[4:])
    ret = cell(g,g[0]==0,spectator=rng.integers(0,4096,size=(n,66),dtype=r.Z))
    caught = []
    for tag in ("parking","reciprocal","norm"):
        try:
            cell(g,g[0]==0,damage=tag)
        except AssertionError:
            caught.append(tag)
    assert len(caught)==3
    return dict(artificial=ret,rejected_corruptions=caught)

def projected_gram(s,X,Y,L,H,I,J,back=False):
    # The five F products are added into existing targets. This needs zero
    # temporary qubits since each tensor factor only selects linear views.
    def square_part():
        saved = s.get(I)
        s.set(I,[u^v for u,v in zip(r.linear_cols(saved,r.sqcols(12,1)),
                                    r.linear_cols(s.get(J),r.sqcols(12,DEL)))])
        s.product(I,X,Y)
        s.add(I,r.linear_cols(s.get(J),r.sqcols(12,DEL)))
        s.set(I,r.linear_cols(s.get(I),[int(rt[1<<j]) for j in range(12)]))
        assert s.get(I)==saved
    seq = [(J,L,Y),(J,X,H),(I,H,Y),(I,X,L)]
    if back:
        square_part()
        seq = seq[::-1]
    for args in seq:
        s.product(*args)
    if not back:
        square_part()

def check_shear():
    n = 8192
    rng = np.random.default_rng(763111)
    v = rng.integers(0,4096,size=(n,72),dtype=r.Z)
    s = r.Sim(v,876)
    idx = list(range(864))
    init = s.get(idx)
    regs = [idx[j:j+12] for j in range(0,72,12)]
    projected_gram(s,*regs)
    x,y,l,h,a,b = v[:,:6].T.astype(F)
    want = planes(x,y^m(b,l)^m(a,h)^m(x,norm((a,b))),l^m(a,x),h^m(b,x),a,b)
    assert s.get(idx[:72])==want
    projected_gram(s,*regs,back=True)
    assert s.get(idx)==init and s.T==420 and s.peak==864 and s.H==0
    return dict(rows=n, arbitrary_other_words=66, static_T_each_way=s.T//2, extra_Q=s.peak-864,
                peak_Q=s.peak, masks=s.H, errors=0)

def code_bound(k,d):
    # Elementary residual-code + punctured Hamming test, as in #76
    # service_bound.py::simple. Each constituent bilinear map is full-domain.
    from math import comb
    if not k:
        return 0
    n = d + code_bound(k-1,(d+1)//2)
    while True:
        if all((1<<k)*sum(comb(n-i,j) for j in range((d-i-1)//2+1)) <= 1<<(n-i)
               for i in range(d)):
            return n
        n+=1

def screen():
    static = json.loads((LAB/"audit/intake.json").read_text(encoding="utf-8-sig"))["VERIFIED"]["stages_static"]
    base = static["extract"] + static["extract_return"]
    assert base==115184 and sum(static.values())==325796
    cap = base+5000
    # Ignore all first 4 half-steps per group, final normalization, transition,
    # zero routing, HMR, 1/A, and all non-S1 work. Cost only separated blocks.
    interior = [(a,i) for a in range(1,17) for i in range(4,2*a-1)]
    f12, k24, two = code_bound(12,12), code_bound(24,24), code_bound(24,12)
    assert (f12,k24,two)==(32,69,46)
    ops = len(interior)*2
    assert ops==392
    assert (6*f12+k24+two)*ops>cap
    assert (210+99)*ops>cap
    numB = 2*sum(i%2==0 for _,i in interior)
    exact_floor = ops*(6*f12+k24+two) + numB*(two-f12)
    assert numB==210 and exact_floor==123284
    return dict(reference_static_S1=base, allowed_static_S1=cap,per_direction=len(interior),
                area_limit=876, both_ways=ops, F12_bound=f12,K24_bound=k24,scale_K_by_F_bound=two,
                minimum_separate_blocks_per_half=6*f12+k24+two,
                weak_floor=ops*(6*f12+k24+two), A_halves=ops-numB, B_halves=numB,
                B_half_floor=5*f12+k24+2*two,
                all_separate_rank_floor=exact_floor,
                floor_minus_source=exact_floor-base, floor_over_limit=exact_floor-cap,
                source_tensor_cut=dict(shear=210, payload_K_mul=99, price_per_half=309,
                                       first_crossing_call=cap//309+1,
                                       at_stop_T=(cap//309+1)*309, complete_subtotal=ops*309),
                exclusions=["first four old halves at every place", "all normalization and groups",
                            "scalar reciprocal, tests, masks, guards", "all other decoder stages"],
                q_registers=dict(outside=792, carried_F=12, interface=852, phase_free_shear=864,
                                 affine_cut=888, compact_source_product=888,
                                 compact_source_product_live_E=889, compact_room=12,
                                 compact_product_missing=12, compact_product_missing_live_E=13,
                                 scalar_to_terminal_no_gauge=852, S2_S3_peak_if_retargeted=876))

def directed_compare(tape,places):
    modes = {}
    raw = np.ascontiguousarray(tape[102414:,:70].T,dtype=F)
    for first,last in ((9,15),(9,1),(1,15),(1,1)):
        stats, reasons, _, exc, D, N, _ = words(raw,places,small=True,first=first,last_ripple=last)
        modes[f"first_slot_{2*first-1}_ripple_to_{last}"] = dict(
            degree_diagnostics=exc, rows=stats["rows"], earlier_failures=len(raw.T)-reasons["ok"],
            degree_lt35=stats["failed_reference_degree_below_35"]+stats["passing_degree_below_35"],
            forward_ok_return_missed=stats["passing_restored_moments"],
            all_rows_return_missed=stats["passing_restored_moments"]+stats["failed_reference_restored_moments"],
            E_errors=stats["passing_reverse_tail_flags"]+stats["failed_reference_reverse_tail_flags"],
            sha256_D=digest(D.T), sha256_N=digest(N.T))
    return modes

def directed_rank(tape):
    raw = np.ascontiguousarray(tape[:102400:25,:70].T,dtype=F)
    geom, end = init_geometry(raw)
    obs = extract(geom,end,1,True)[-1]
    assert len(obs)==4
    return obs


def return_flag(s,source):
    """E_prev = [A_old=0 AND PB_previous=0]. Six AND6, then AND6.
    Six measured partials are retired by AND6 sign gadgets.
    """
    assert len(source)==36 and s.live==864
    for bit in source:
        s.x(bit)
    groups = [source[i:i+6] for i in range(0,36,6)]
    partial = s.alloc(6)
    for u,h in zip(groups,partial):
        r.conjunction(s,u,h)
    E = s.new()
    r.conjunction(s,partial,E)
    debt = s.hmr(partial)
    phases = []
    for group in groups:
        q = group[0]
        tmp = []
        for v in group[1:4]:
            z = s.new()
            s.ccx(q,v,z)
            tmp.append((q,v,z))
            q = z
        phases.append(s.v[q]&s.v[group[4]]&s.v[group[5]])
        s.charge(1)  # CCZ when the corresponding partial's mask is one
        for a,b,c in tmp[::-1]:
            s.pay(s.hmr([c]),[s.v[a]&s.v[b]])
    s.pay(debt,phases)
    for bit in source:
        s.x(bit)
    return E

def check_flag():
    trial = np.arange(2**12, dtype=F)
    z = np.zeros((len(trial),72), r.Z)
    z[:,0] = np.where(trial%4==0,trial,0)
    z[:,1] = np.where(trial%4==1,trial,0)
    z[:,2] = np.where(trial%4==2,trial,0)
    z[:,3:] = np.random.default_rng(763010).integers(4096,size=(len(trial),69),dtype=r.Z)
    s = r.Sim(z,876)
    wires = list(range(864))
    init = s.get(wires)
    E = return_flag(s,wires[:36])
    want = (z[:,:3]==0).all(axis=1)
    assert s.v[E]==int.from_bytes(np.packbits(want,bitorder="little"),"little")
    assert s.get(wires)==init and s.open==0 and s.T==59 and s.peak==875 and s.live==865
    return dict(rows=len(trial),output_true=count(want),peak_Q=s.peak,static_T=s.T,
                unguarded_T=35,conditional_T=24,live_after=s.live,final_debts=s.open,
                paid_mask_rows=s.pairs,masks=s.H)

def local_step_checks():
    # Deliberately cover n=0, d=0, n'=0 and both A/B half types even when
    # actual decoder traces would skip a chart. No denominator assumption.
    rng = np.random.default_rng(760167)
    checks = Counter()
    for a in range(1,17):
        for i in range(2*a-1):
            t = rng.integers(0,4096,size=(8,256),dtype=F)
            h,n,d,e = t[:2],t[2:4],t[4:6],t[6:]
            args = factors(h,a,i)
            p,tau,k,u = args
            n[:,:32] = 0
            d[:,32:64] = 0
            d[:,64:96] = np.stack(times(p,n))[:,64:96]
            d[0,~nz(n)&~nz(d)] = 1
            g = gram(n,d,e)
            got = step(g,args)
            want = gram(scale(add(d,times(p,n)), inv[k]),n,scale(add(e,times(tau,n)),inv[u]))
            back = step(got,args,True)
            for x,y in ((got,want),(back,g)):
                assert np.array_equal(x[0],y[0]) and np.array_equal(x[1],y[1])
                assert same(x[2],y[2]).all() and same(x[3],y[3]).all()
            checks["zero_n"]+=count(g[0]==0)
            checks["zero_n_next"]+=count(got[0]==0)
            checks["input_rows"]+=len(g[0])
            checks["steps"]+=1
    return checks

def write_output(file,obj):
    (HERE/file).write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                           encoding="utf-8",newline="\n")

def main():
    tape = np.load(TAPE,mmap_mode="r",allow_pickle=False)
    assert tape.shape==(103078,141) and tape.dtype==r.Z
    places = original_places()
    evidence = dict(benchmark="Google VQCC DQI RS [4095,4025,71]",orientation="original",
                    place_order=TBL["order"], kappa=K, original_S3_places=places,
                    tests=dict(first_slot=1,ripple_last=1,reference_first_slot=17),
                    shear=check_shear(), local_transport=local_step_checks(), handoff_flag=check_flag(),
                    cell=check_cells(),affine_rank=directed_rank(tape), screen=screen(),
                    directed_ablation=directed_compare(tape,places))
    print("isolated",evidence["cell"],evidence["handoff_flag"],flush=True)
    evidence["cohorts"]=cohorts(tape,places)
    cases = evidence["cohorts"]
    total = sum(v["stats"]["rows"] for v in cases.values())
    original_ok = sum(v["reference"]["ok"] for v in cases.values())
    signs = sum(v["place16_gate_cell"]["paid_mask_rows"] for v in cases.values())
    assert total==103078 and original_ok==103004 and signs==total*465
    for z in cases.values():
        st = z["stats"]
        assert not any(v for k,v in st.items() if k.startswith("s3_domain_") or k.startswith("exception_s3_domain_"))
        for k in ("roundtrip_errors","passing_projective_pair","passing_full_congruence_errors",
                  "exception_congruence_errors","passing_restored_moments","failed_reference_restored_moments"):
            assert st.get(k,0)==0,(k,st)
        for k in ("degree_below_35","closing_nondivisible","zero_terminal_gain","heads_after_ripple",
                  "terminal_flags","terminal_p","terminal_carry","terminal_words","reverse_tail_flags","initial_carry"):
            assert st["passing_"+k]==st["failed_reference_"+k]==0, k
        if "root_replay" in z:
            assert not any(z["root_replay"][k] for k in ("moments_wrong","repeated_roots","count_disagrees_with_BM"))
    evidence["totals"] = dict(all_rows=total, projectively_equal_on_reference_passes=original_ok,
                               word_round_trip_errors=0, congruence_errors=0,
                               S3_denominator_exceptions=0, place16_measured_mask_rows=signs,
                               regular_Y0_exceptions=cases["directed"]["stats"]["failed_reference_extract_pivot_failure"])
    evidence["source_sha256"]={str(p.relative_to(LAB)).replace("\\","/"):sha(p) for p in [
        REF, LAB/"audit/intake.json", SRC/"chart63.py", SRC/"stack/code/confluent_ext.py",
        SRC/"stack/code/endnode.py", SRC/"s1_dual.py",SRC/"terminal67.py",SRC/"service_bound.py",
        SRC/"stack/fixed_input/runs/20261119T020200Z-return-payments/carry_flip.py",
        SRC/"stack/fixed_input/runs/20261119T020000Z-dqi-peak/ripple_seed.py",
        LAB/"free_width_arch_28/neon_places/REPORT.md", LAB/"free_width_arch_30/neon_bridge/REPORT.md",
        LAB/"s3_chien_s2_council_01/neon_width/REPORT.md",HERE/"check.py"]}
    proposal = dict(build=False,net_saving=None,full_T=None,full_Q=None,charged_T=None,score=None,
                    status="REJECT_SEPARATE_GRAM_TRANSPORT",
                    reason="A 12-bit scalar is sufficient between places. The affine lift and separated compact transport fail different limits.",
                    boundary="66 outside words + three K registers for the cell. 66 outside words + two K heads + one F scalar between groups.",
                    HMR="All signs tested only in isolated cells. No global phase circuit.",
                    not_implemented=["width-compliant C transport and group initialization", "full terminal and synthesis gate retarget",
                                     "S3 and Chien gates", "global phase schedule", "zero-failure proof on arbitrary inputs"])
    hand = dict(track="s3_scalar_01/max_carry",build=False,net_saving=None,decision=proposal["status"],
                full_Q=None,full_T=None,certified_baseline="unchanged #76",
                affine_cut_Q=888, available_Q=876, scalar_interface_Q=852, source_static_S1=115184,
                screened_family_T_floor=evidence["screen"]["all_separate_rank_floor"],
                budget_T=120184, limited_to="Full-domain, separately evaluated bilinear products in the compact recurrence",
                useful="Normalization + return (E supplied) 445+878 static T at 876 Q. E_prev handoff adds 59 static T at 875 Q.",
                word_totals=evidence["totals"],ablation="Tail from slot 1 and ripple through slot 1. No change of the 17 places or the public scan gain.",
                reference_failure_note="2 zero moments use inv0 at Y0=0, outside the regular hypothesis. 72 other failures are odd degrees through 15.",
                artifacts=["check.py","REPORT.md","receipt.json","handoff.json"])
    write_output("receipt.json",dict(VERIFIED=evidence,PROJECTED=proposal))
    write_output("handoff.json",hand)
    print("verified",evidence["totals"],flush=True)

if __name__=="__main__":
    main()




