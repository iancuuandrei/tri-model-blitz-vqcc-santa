# SPDX-License-Identifier: Apache-2.0
r"""Isolated max_cartier, fixed public [4095,4025,71] error correction only.
Run from this directory using python -I -B ..\guard.py check.py.

Read-only provenance within dqi_v3_research:
* free_width_arch_30/neon_bridge/check.py (Apache-2.0), original #76 S1/S2.
* council/chair/projective.py and free_width_arch_10/chair/dense_scan.py
  (Apache-2.0), independent weighted-input oracle sampling convention.
* source76/tower_terms.json, 42-term binary multiplication tensor.
* s3_chien_s2_council_01/RESULTS.json and archived #76 RESULTS.json, baseline.
Only the pinned bridge is imported. No previous main is run.
"""
from pathlib import Path
from collections import Counter
import hashlib, importlib.util, json, math, sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
assert HERE == Path.cwd() and sys.dont_write_bytecode and sys.flags.isolated
BRIDGE = LAB / "free_width_arch_30/neon_bridge/check.py"
TAPE = LAB / "free_width_arch_06/tmp/tape.npy"
TENSOR = LAB / "source76/tower_terms.json"
ARCHIVE = LAB.parent / "dqi_astra76_grandfusion_q889/RESULTS.json"
STAGES = LAB / "s3_chien_s2_council_01/RESULTS.json"


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def raw(x):
    return np.ascontiguousarray(x, dtype='<u2').tobytes()


def sha(x):
    return hashlib.sha256(raw(x)).hexdigest()


SOURCE = {p.name: digest(p) for p in (BRIDGE, TAPE, TENSOR)}
assert SOURCE['check.py'] == '1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d'
assert SOURCE['tape.npy'] == '70082bc1642a7616e25172628a15b395afe34f3e8c20c435c3ced7b657352799'
assert SOURCE['tower_terms.json'] == 'a1ce898c26f4de8c9f00be6e6854ac3da37180ab5efd040fb42fcb3cb7fcc344'
spec = importlib.util.spec_from_file_location('public_original_chart', BRIDGE)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
Z = np.int32
mul, inv, sq, E, lg = B.mul, B.INV, B.SQ, B.EXP, B.LOG
red = np.bitwise_xor.reduce
U = np.array(B.build_76_tables()['U'], dtype=Z)
XU = mul(B.ELTS, B.build_76_tables()['U_eval'])
assert len(U) == 69 and XU[1:].all()
TRACE = np.array([B.gf_trace12(i) for i in range(4096)], dtype=np.uint8)
assert TRACE.max() == 1


def zeros(*s):
    return np.zeros(s, dtype=Z)


def twopower(a, k):
    while k > 1:
        assert k % 2 == 0
        a, k = sq[a], k // 2
    return a


def ev(p, x):
    y = 0
    for a in p[::-1]:
        y = mul(y, x) ^ a
    return y


def degree(p):
    return np.where(p != 0, np.arange(len(p))[:, None], -1).max(axis=0)


def hist(a):
    x, n = np.unique(a, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(x, n)}


def moment_table(x, e, size=70):
    out = zeros(size, x.shape[1])
    v = e
    for j in range(size):
        v = mul(v, x)
        out[j] = red(v, axis=0)
    return out


def weighted_oracle():
    # Test oracle only. Compare every symbol against the immutable tape.
    j = np.arange(36, dtype=np.float64)
    g = np.sqrt(j[1:] * (4096 - j[1:]))
    w = np.linalg.eigh(np.diag(j * (64 / math.sqrt(2016*2080))) +
                       np.diag(g, 1) + np.diag(g, -1))[1][:, -1] ** 2
    rng = np.random.default_rng(0x76D310)
    counts = np.bincount(rng.choice(36, size=102400, p=w / w.sum()), minlength=36)
    start = 0
    for k, count in enumerate(counts):
        for i in range(0, int(count), 4096):
            n = min(4096, int(count) - i)
            x = E[np.stack([rng.choice(4095, size=k, replace=False) for _ in range(n)]).T]
            e = rng.integers(1, 4096, (k, n), dtype=Z)
            yield start, x, e
            start += n
    assert start == 102400


def bm_oracle(s):
    # Independent reference for historical and directed inputs only.
    # Minimal recurrence followed by evaluation of its simple rational poles.
    p, b = [1] + [0]*70, [1] + [0]*70
    k = 0
    r = last = 1
    for i, a in enumerate(s):
        delta = int(a)
        for j in range(1, k+1):
            delta ^= B.smul(p[j], int(s[i-j]))
        if not delta:
            r += 1
            continue
        old = p.copy()
        fac = B.sdiv(delta, last)
        for j in range(71-r):
            p[j+r] ^= B.smul(fac, b[j])
        if 2*k <= i:
            b, k, last, r = old, i+1-k, delta, 1
        else:
            r += 1
    assert k <= 35 and p[k] and not any(p[k+1:])
    if not k:
        assert not s.any()
        return zeros(0), zeros(0)
    a = np.array(p[:k+1][::-1], dtype=Z)
    x = np.flatnonzero(ev(a, B.ELTS) == 0).astype(Z)
    assert len(x) == k and x.all()
    num = np.array([red(mul(a[j+1:], s[:k-j])) for j in range(k)], dtype=Z)
    e = mul(ev(num, x), inv[mul(x, ev(a[1::2], sq[x]))])
    assert e.all()
    return x, e


def oracle_batches(tape):
    for pos, x, e in weighted_oracle():
        yield 'weighted', np.arange(pos, pos+x.shape[1]), x, e
    for label, lo, hi in (('historical', 102400, 102414), ('directed', 102414, 103078)):
        groups = {}
        for pos in range(lo, hi):
            x, e = bm_oracle(tape[pos, :70])
            groups.setdefault(len(x), []).append((pos, x, e))
        for k in sorted(groups):
            pos, xs, es = zip(*groups[k])
            yield label, np.array(pos), np.stack(xs, axis=1), np.stack(es, axis=1)


def simple_pair(x, e):
    """Coprime A and R from the oracle only, R/A = sum w/(X+x)."""
    k, n = x.shape
    a, r = zeros(k+1, n), zeros(k+1, n)
    a[0] = 1
    for j in range(k):
        w = mul(XU[x[j]], e[j])
        low = mul(x[j], r[:j+1]) ^ mul(w, a[:j+1])
        r[1:j+2] = r[:j+1]
        r[0] = 0
        r[:j+1] ^= low
        low = mul(x[j], a[:j+1])
        a[1:j+2] = a[:j+1]
        a[0] = 0
        a[:j+1] ^= low
    assert (a[-1] == 1).all() and not r[-1].any()
    return a, r[:-1]


def product(a, b, step=1, cap=None):
    """Batched a(t)*b(t^step), ascending coefficient order."""
    l = len(a) + step*(len(b)-1)
    if cap is not None:
        l = min(l, cap)
    y = zeros(l, a.shape[1])
    for i, v in enumerate(b):
        p = i*step
        if p >= l:
            break
        m = min(l-p, len(a))
        y[p:p+m] ^= mul(a[:m], v)
    return y


def divmono(f, a):
    k = len(a)-1
    w = f.copy()
    for j in range(len(f)-1, k-1, -1):
        w[j-k:j] ^= mul(a[:-1], w[j])
    return w[k:], w[:k]


def check_pair(d, n, x, e):
    a, r = simple_pair(x, e)
    pad, err = divmono(d, a)
    good_d = ~err.any(axis=0) & (degree(d) >= 0)
    good_n = ~(n ^ product(r, pad)).any(axis=0)
    good = good_d & good_n
    regular = good & (d[-1] != 0)
    return good, regular, pad


def exceptional(pad, x):
    # Every active pole is disjoint from F iff F(x_i) != 0.
    # Test all field elements below on every distinct normalized F.
    hit = int(np.count_nonzero((ev(pad, x) == 0).any(axis=0)))
    z = (pad[0] == 0)
    # Count distinct normalized pads first. This is diagnostic only.
    return hit, z, mul(pad, inv[pad[-1]]).T.astype('<u2')


def pad_profile(pad_counts):
    profiles = Counter()
    for key, cnt in pad_counts.items():
        p = np.frombuffer(key, dtype='<u2').astype(Z)
        assert p[-1] == 1
        zeros_at = np.flatnonzero(ev(p, B.ELTS) == 0)
        mult0 = int(np.flatnonzero(p)[0])
        profiles[(len(p)-1, mult0, len(zeros_at[zeros_at > 0]))] += cnt
    return [{'degree': d, 'mult_zero': e, 'distinct_nonzero_roots': v, 'rows': cnt}
            for (d,e,v),cnt in sorted(profiles.items())]


def update_hist(out, name, data):
    out.setdefault(name, Counter()).update(hist(data))


def check_tensor():
    terms = read(TENSOR)['terms']
    assert len(terms) == 42
    columns = []
    for i in range(12):
        for j in range(12):
            prod = 0
            for u, v, w in terms:
                if ((u >> i) & (v >> j) & 1):
                    prod ^= w
            assert prod == B.smul(1 << i, 1 << j)
            columns.append(prod)
    # Every HMR sign is the corresponding coefficient times an
    # independent random bit. Check all 12 bit covectors separately.
    for b in range(12):
        for i in range(12):
            for j in range(12):
                z = sum(((w >> b) & (u >> i) & (v >> j)) & 1 for u,v,w in terms)
                assert (z & 1) == ((columns[12*i+j] >> b) & 1)
    return {'terms': len(terms), 'bilinear_basis_pairs': 144, 'individual_sign_columns': 1728}


def field_rank(v):
    a = (v if len(v) <= v.shape[1] else v.T).copy()
    i = 0
    for j in range(a.shape[1]):
        p = np.flatnonzero(a[i:, j])
        if not len(p):
            continue
        p = int(p[0]+i)
        a[[i,p]] = a[[p,i]]
        a[i,j:] = mul(a[i,j:], inv[a[i,j]])
        a[i+1:,j:] ^= mul(a[i+1:,j,None], a[i,j:])
        i += 1
        if i == len(a):
            break
    return i


def effective_matrix(c, k):
    # 4096 terms, including the duplicate s_4095 = s_0 if used.
    indices = np.arange(min(4096, 35*k))[:, None] + k*np.arange(4096//k)
    return np.append(c, Z(0))[np.minimum(indices, 4096)]


def right_filter(h, f, start, stop):
    y = zeros(len(h), stop-start)
    for j in np.flatnonzero(f):
        y ^= mul(f[j], h[:,start-j:stop-j])
    return y


def left_filter(h, f, stop, width):
    y = zeros(stop-70, width)
    for j in np.flatnonzero(f):
        y ^= mul(f[j], h[70-j:stop-j, :width])
    return y


def protected_slice(c, k):
    # Allowed shifts lift all 70 original linear moments + a duplicate
    # endpoint. The resulting change vanishes on the selected submatrix.
    h = effective_matrix(c, k)
    m = 4096//k
    if k <= 8:
        out = right_filter(h, twopower(U, k), 70, m-35)
        return out, dict(axis="columns", start=70, stop=m-35)
    r, stop, width = max((min(s-70, (4095-s)//k+1), s, (4095-s)//k+1)
                         for s in range(71, len(h)+1))
    out = left_filter(h, U, stop, width)
    assert r == min(out.shape)
    return out, dict(axis="rows", start=70, stop=stop, width=width)


def coefficient_form(a):
    # Fourier inverse on the 4095 nonzero field coordinates. The order 4095
    # equals one as a field element. No changes to the given moment ordering.
    f = zeros(4096)
    w = mul(a[1:], inv[XU[1:]])
    z = E[4095-lg[1:]]
    for j in range(4095):
        f[j] = red(w)
        w = mul(w, z)
    assert np.array_equal(mul(XU, ev(f, B.ELTS)), a)
    return f


def public_masks():
    # A fully dense coefficient test with a closed-form contraction on
    # the CPU. The algorithm for general masks is checked separately.
    t = 111 + 35*np.arange(8)
    a, b = E[41:49], E[137:145]
    step = (a[None,:] ^ np.where(np.arange(512)[:,None] <= t, b[None,:], 0)).ravel()
    assert len(step) == 4096 and step.all()
    mstep = mul(ev(step, B.ELTS), XU)
    # Independent arbitrary all-nonzero public functionals, deterministic test only.
    rng = np.random.default_rng(76350816)
    masks = zeros(4096)
    masks[1:] = rng.integers(1,4096,4095,dtype=Z)
    c = coefficient_form(masks)
    # A numerical cross-check for the entire symbolic moment correction rule.
    lin = rng.integers(0,4096,70,dtype=Z)
    delta = coefficient_form(mul(B.ELTS, ev(lin, B.ELTS)))
    delta[0] ^= 57
    delta[-1] ^= 57
    results = {}
    for power in range(13):
        k = 1 << power
        h = effective_matrix(c, k)
        filt, desc = protected_slice(c,k)
        other, _ = protected_slice(c ^ delta,k)
        assert np.array_equal(filt, other), (k,desc,np.argwhere(filt != other)[:12],filt.shape)
        rank = field_rank(h)
        protected = field_rank(filt)
        tt = field_rank(c.reshape(-1,k))
        assert rank == min(h.shape) and protected == min(filt.shape)
        assert tt == min(k, 4096//k)
        results[k] = dict(tt_rank=tt, folded_shape=list(h.shape), folded_rank=rank,
                          protected_rank=protected, binary_phase_rank_floor=12*protected,
                          protected_block=list(filt.shape), filter=desc,
                          uniform_rank_drop_prob_less_than_2_to_minus=12*abs(filt.shape[0]-filt.shape[1])+11)
    assert field_rank(effective_matrix(step, 8)) == 280
    assert field_rank(protected_slice(step, 8)[0]) == 280
    return (t,a,b,step,mstep,c,masks), dict(
        test_seed=76350816, arbitrary_mask_sha=sha(masks), arbitrary_coeff_sha=sha(c),
        arbitrary_nonzero_sites=4095, step_coeff_sha=sha(step), step_mask_sha=sha(mstep),
        step_nonzero_sites=int(np.count_nonzero(mstep)), step_nonzero_coefficients=4096,
        step_k8_protected_rank=280, masks_only_in_test=True, splits=results)


def reciprocal(d, m):
    """h=1/d mod t^m, h=d*h^2, shared by every section. d[0]=D35."""
    assert d[0].all() and (m & (m-1)) == 0
    h = zeros(m, d.shape[1])
    h[0] = inv[d[0]]
    if m > 1:
        h[1] = mul(d[1], sq[h[0]])
    r = 1
    while 2*r < m:
        row = sq[h[:2*r]]
        for j in range(min(18, 2*r)):
            i = max(j,r)
            h[2*i:4*r:2] ^= mul(d[2*j], row[i-j:2*r-j])
            h[2*i+1:4*r:2] ^= mul(d[2*j+1], row[i-j:2*r-j])
        r *= 2
    return h


def prefix(d, p, k):
    """p=n on entry, returns n*d^(k-1) mod t^4096 with implicit holes."""
    j = 1
    while j < k:
        p = product(p, twopower(d, j), j, cap=4096)
        j *= 2
    return p


def step_contraction(l, h, pars):
    t, a, b = pars[:3]
    partial = np.bitwise_xor.accumulate(twopower(h, 8), axis=0)
    # i=8s+r. Slice weights are a_r + b_r [j+s<=t_r].
    ends = np.arange(35)[:,None]
    proj = mul(a[None,:,None],partial[511-ends])
    proj ^= mul(b[None,:,None],partial[t[None,:]-ends])
    return red(mul(l,proj.reshape(l.shape)), axis=0)


def apply_matrix(h, v):
    assert h.shape[1] == len(v)
    out = zeros(len(h), v.shape[1])
    for i, row in enumerate(h):
        p = np.flatnonzero(row)
        out[i] = red(mul(row[p,None],v[p]), axis=0)
    return out


def evaluate_sections(d, n, klist, c, exact):
    # Direct application of generic folded matrices. No step-mask shortcut.
    h = reciprocal(d,4096//min(klist))
    f = n
    k = 1
    answers = {}
    while k <= max(klist):
        if k in klist:
            right = twopower(h[:4096//k],k)
            v = apply_matrix(effective_matrix(c,k),right)
            answers[k] = red(mul(f,v),axis=0)
            assert np.array_equal(answers[k], exact)
        if k < max(klist):
            f = product(f,twopower(d,k),k,cap=4096)
        k *= 2
    return answers


def explicit_quotient(d,n):
    # Long division only in the independent diagnostic, in original X.
    # Return floor-degree stats and the full remainder on *every* lane.
    deg = degree(d)
    m = d.shape[1]
    result = zeros(4096,m)
    divisible = np.zeros(m, bool)
    proper = degree(n) < deg
    for z in np.unique(deg):
        idx = np.flatnonzero(deg == z)
        if z < 0:
            continue
        w = zeros(4096+35,len(idx))
        w[1:36] = n[:,idx]
        w[4096:] ^= n[:,idx]
        den = d[:z+1,idx]
        for j in range(4096+34,z-1,-1):
            w[j] = mul(w[j], inv[den[-1]])
            w[j-z:j] ^= mul(den[:-1],w[j])
        divisible[idx] = ~w[:z].any(axis=0)
        result[:,idx] = w[z:z+4096]
    return result, divisible, proper


def synthetics():
    # A removable repeated pole at 1, an actual double pole, a quadratic
    # nonsplit pole, a pole at 0, and a proper rational with deg D<35.
    f = [1]
    for _ in range(34):
        f = B.poly_mul_scalar(f, [1,1])
    t = [([1,1], [1], f),
         ([1,0,1], [1], [0]*33+[1]),
         ([2048,1,1], [1], [0]*33+[1]),
         ([0,1], [1], f),
         ([1,1], [1], [1])]
    d, n = zeros(36,len(t)), zeros(35,len(t))
    for j,(a,b,factor) in enumerate(t):
        u,v = B.poly_mul_scalar(a,factor), B.poly_mul_scalar(b,factor)
        d[:len(u),j], n[:len(v),j] = u,v
    q, div, proper = explicit_quotient(d,n)
    assert div.tolist() == [True,False,False,True,True] and proper.all()
    assert q[0,0] == 0 and (q[1:,0] == 1).all()
    assert q[0,3] == q[-1,3] == 1 and not q[1:-1,3].any()
    assert np.array_equal(q[:,4],q[:,0]) and d[35,4] == 0
    return {'cases':['cancelled_repeated_1','double_pole','irreducible_pole',
                     'pole_at_zero','D_leading_degree_one'],
            'divisible':div.tolist(),'degree_D':degree(d).tolist(),
            'q_at_zero_when_divisible':[0,None,None,1,0]}


def affine_rank(a):
    """Exact binary elimination on affine differences, 5 pivot bits per table."""
    bits = 12*len(a)
    shifts = np.arange(12, dtype=np.uint16)
    tables = [[None]*32 for _ in range((bits+4)//5)]
    used = [[0] for _ in tables]
    for v in tables:
        v[0] = 0
    rank = 0
    for start in range(1, a.shape[1], 96):
        diff = (a[:,start:start+96].T ^ a[:,0]).astype(np.uint16)
        rawbits = ((diff[:,:,None] >> shifts) & 1).reshape(len(diff),-1)
        for row in np.packbits(rawbits, axis=1, bitorder='little'):
            v = int.from_bytes(row,'little')
            while v:
                block = (v.bit_length()-1)//5
                pivot = v >> (5*block)
                tab = tables[block]
                yy = tab[pivot]
                if yy is not None:
                    v ^= yy
                    continue
                new = []
                for key in used[block]:
                    tab[key^pivot] = tab[key]^v
                    new.append(key^pivot)
                used[block].extend(new)
                rank += 1
                break
        if rank == bits:
            break
    return rank


def measured_spans(dn):
    # Each witness is a set of actual input rows, sampled without referring
    # to the support, the public mask or pivot labels. H_j^k has the same
    # binary span as H_j. The first 512 of 1120 L32 coordinates suffice.
    assert dn.shape == (71,12800)
    out = {}
    for k, lc, hc in ((8,280,512), (16,560,256), (32,512,0)):
        a = np.empty((71+lc+hc,dn.shape[1]),np.uint16)
        a[:71] = dn
        for start in range(0,dn.shape[1],512):
            sl = slice(start,start+512)
            d = dn[:36,sl][::-1].astype(Z)
            p = dn[36:,sl][::-1].astype(Z)
            a[71:71+lc,sl] = prefix(d,p,k)[:lc]
            if hc:
                a[71+lc:,sl] = reciprocal(d,hc)
        r = affine_rank(a)
        out[k] = dict(sample_count=dn.shape[1], row_stride=8, dn_words=71, left_words=lc,
                      reciprocal_words=hc, binary_affine_rank=r, bits=len(a)*12,
                      features_sha256=hashlib.sha256(memoryview(a)).hexdigest())
        del a
        print("VERIFIED binary span", k, r, '/', (71+lc+hc)*12,flush=True)
    return out


def score_info():
    ar = read(ARCHIVE)
    stages = read(STAGES)
    t = stages['VERIFIED']['reconstructed_means']
    s = t['converter']+t['converter_return']+t['chien']
    v = dict(score_B=ar['official_mean_score']/1e9, charged_T=ar['official_mean_T'],
             Q=ar['Q'], circuit_sha256=ar['sha256'])
    assert ar['build'] == 76 and v['Q'] == 889 and abs(s-132891.804150)<0.000001
    ratio = stages['PROJECTED']['R0']
    assert abs(ratio*889**2*v['charged_T']/1e9 - v['score_B']) < 1e-8
    return v, ratio, v['charged_T']-s


def sweep_table(spans, public):
    """A restricted lower bound with free HMR, arbitrary scratch sharing.
    Each epoch realizes a formal bilinear slice of rank <= Q-865 and
    exposes every specified bit of the selected side to linear readout
    somewhere in the epoch. Epoch intervals must be disjoint.
    """
    assert all(v['binary_affine_rank'] == v['bits'] for v in spans.values())
    _, ratio, base = score_info()
    rows = []
    end = math.ceil(math.sqrt(310e9/(ratio*base)))
    for k, arm, n in [(4,'H',512),(8,'L',280),(8,'H',512),
                      (16,'L',560),(16,'H',256),(32,'L',512)]:
        r = public['splits'][k]['binary_phase_rank_floor']
        def bound(q):
            scratch = q-865
            epochs = -(-r//scratch)
            born = max(0,12*n-scratch)
            return (ratio*q*q*(base+epochs*born)/1e9,q,epochs,born)
        score, q, epochs, fresh = min(bound(q) for q in range(889, end+1))
        q0 = bound(889)
        rows.append(dict(k=k, side=arm, independent_words=n, phase_rank_bits=r,
                         Q889_epochs=q0[2], Q889_min_T=q0[2]*q0[3], Q889_floor_B=q0[0],
                         best_floor_B=score, minimizing_Q=q, epochs=epochs, new_bits=fresh))
    return dict(other_stages_T=base, R0=ratio, last_width_checked=end,
                zero_block_first_Q_over_300=math.floor(math.sqrt(300e9/(ratio*base)))+1,
                retained_spectators=13, scans=rows)



def replay(pars):
    tape = np.load(TAPE,mmap_mode='r',allow_pickle=False)
    assert tape.shape == (103078,141) and tape.dtype == np.uint16
    obs = {}
    pads = {}
    picked = np.empty((71,12800),np.uint16)
    filled = np.zeros(12800,bool)
    invalid = []
    selected = []
    digests = {name:hashlib.sha256() for name in ('D_N','ids','test_word','moment_table')}
    seen = np.zeros(len(tape),bool)
    counts = Counter()
    for cohort, ids, x, e in oracle_batches(tape):
        assert not seen[ids].any()
        seen[ids] = True
        s = np.ascontiguousarray(tape[ids,:70].T,dtype=Z)
        assert np.array_equal(s, moment_table(x,e))
        # The sole source of every evaluated D,N. No oracle arguments.
        why, D, N, _, bridge_stats = B.run_76_batch(s)
        ok = np.array([not r for r in why])
        good, reg, pad = check_pair(D,N,x,e)
        ok_n = int(ok.sum())
        assert np.all(reg[ok])
        if cohort not in obs:
            obs[cohort] = dict(rows=0,accepted=0, nonzero_incidents=0,
                     source_counts=Counter(), bridge_stats=Counter(),
                     flagged_rows_with_correct_fraction=0, accepted_constant_D_zero=0,
                     accepted_support_pad_intersections=0,accepted_zero_moment_rows=0,
                     accepted_coefficient_disagreements=0, traced_ones=0)
            pads[cohort] = Counter()
        out = obs[cohort]
        out['rows'] += len(ids)
        out['accepted'] += ok_n
        out['source_counts'].update(r or 'accepted' for r in why)
        out['bridge_stats'].update(bridge_stats)
        out['flagged_rows_with_correct_fraction'] += int(good[~ok].sum())
        out['accepted_constant_D_zero'] += int(np.count_nonzero(D[0,ok] == 0))
        out['accepted_zero_moment_rows'] += int(np.count_nonzero(~s[:,ok].any(axis=0)))
        out['nonzero_incidents'] += x.shape[0]*ok_n
        update_hist(out,'weight_all',np.full(len(ids),len(x)))
        update_hist(out,'degree_D_all',degree(D))
        update_hist(out,'degree_N_all',degree(N))
        update_hist(out,'degree_D_accepted',degree(D[:,ok]))
        update_hist(out,'degree_N_accepted',degree(N[:,ok]))
        if (~ok).any():
            for i in np.flatnonzero(~ok):
                invalid.append((cohort,int(ids[i]),why[i],D[:,i],N[:,i],bool(good[i]),x.shape[0]))
        digests['D_N'].update(raw(np.vstack([D,N]).T))
        digests['moment_table'].update(raw(s.T))
        if not ok_n:
            continue
        overlap, z, normalized = exceptional(pad[:,ok],x[:,ok])
        out['accepted_support_pad_intersections'] += overlap
        assert not overlap and np.array_equal(z,D[0,ok] == 0)
        pads[cohort].update(row.tobytes() for row in normalized)
        if cohort == 'weighted':
            index = (ids % 8 == 0)
            assert ok.all()
            picked[:,ids[index]//8] = np.vstack([D[:,index],N[:,index]])
            filled[ids[index]//8] = True
        # The following coefficient reversal is just local storage for the
        # expansion in t=1/X. No moment vector is reversed or transformed.
        d, n = D[::-1,ok], N[::-1,ok]
        h = reciprocal(d,512)
        l = prefix(d,n,8)
        f = step_contraction(l,h,pars)
        expected = red(mul(pars[4][x[:,ok]],e[:,ok]),axis=0)
        assert np.array_equal(f,expected)
        out['traced_ones'] += int(TRACE[f].sum())
        digests['ids'].update(np.array(ids[ok],'<u4').tobytes())
        digests['test_word'].update(raw(f))
        sample = ok & ((ids % 800 == 0) if cohort == 'weighted' else np.ones(len(ids),bool))
        if sample.any():
            for col in np.flatnonzero(sample):
                selected.append((cohort,D[:,col],N[:,col],x[:,col],e[:,col],int(ids[col])))
        counts[cohort] += ok_n
        if cohort == 'weighted' and len(ids) >= 3000:
            print("VERIFIED k=8 cumulative",counts[cohort],flush=True)
    assert seen.all() and filled.all()
    for key, group in obs.items():
        group['normalized_pads'] = pad_profile(pads[key])
        group['distinct_normalized_pads'] = len(pads[key])
        assert all(not p['distinct_nonzero_roots'] for p in group['normalized_pads'])
        assert group['accepted'] == counts[key] == sum(pads[key].values())
    assert counts == {'weighted':102400,'historical':14,'directed':590}
    fail = {}
    if invalid:
        src,pos,labels,dd,nn,valid,weights = zip(*invalid)
        q, divisible, proper = explicit_quotient(np.stack(dd,axis=1),np.stack(nn,axis=1))
        for i,key in enumerate(labels):
            g = fail.setdefault(key,Counter())
            g['flagged'] += 1
            g['D35_zero'] += int(not dd[i][-1])
            g['D_identically_zero'] += int(not dd[i].any())
            g['proper'] += int(proper[i])
            g['divisible'] += int(divisible[i])
            g['correct_fraction'] += int(valid[i])
            g['zero_input'] += int(not weights[i])
        print("VERIFIED source flags",len(invalid),"nonzero remainders",int((~divisible).sum()),flush=True)
        assert len(invalid) == 74 and sum(valid) == 2 and int(divisible.sum()) == 2
        assert np.array_equal(divisible,np.array(weights)==0)
        assert proper.all()
    return dict(cohorts=obs,flagged=fail,
                accepted=sum(counts.values()), flagged_total=len(invalid),
                moment_order='original 70 columns', arbitrary_support_used_in_algorithm=False,
                k8_full_field_comparisons=sum(counts.values()), failed_field_comparisons=0,
                digests={k:v.hexdigest() for k,v in digests.items()}),picked,selected


def verify_dense(selected, pars):
    # Compare complete quotient and coefficients s_0..s_4095 on the
    # diagnostic set, then perform direct arbitrary-mask contractions.
    labels, dd, nn, xs, es, pos = zip(*selected)
    d, n = np.stack(dd,axis=1),np.stack(nn,axis=1)
    x = zeros(35,len(dd))
    e = zeros(35,len(dd))
    for j,(xx,ee) in enumerate(zip(xs,es)):
        x[:len(xx),j],e[:len(ee),j] = xx,ee
    q, div, proper = explicit_quotient(d,n)
    assert div.all() and proper.all() and not q[0].any()
    # Oracle sum_x w_x x^i. Compare all coefficients and the correction.
    s = moment_table(x,mul(e,B.build_76_tables()['U_eval'][x]),4096)
    assert np.array_equal(s[0],s[-1])
    assert np.array_equal(s[:-1],q[:0:-1]) and np.array_equal(s[0]^s[-1],q[0])
    c, masks = pars[-2:]
    target = red(mul(masks[x],e),axis=0)
    assert np.array_equal(target,red(mul(c[:,None],s),axis=0))
    central = [4,8,16,32]
    evaluate_sections(d[::-1],n[::-1],central,c,target)
    uni = [1<<i for i in range(13)]
    sub = np.arange(0,len(dd),17)
    evaluate_sections(d[::-1,sub],n[::-1,sub],uni,c,target[sub])
    # Cartier recurrence at each level, matching all even/odd sections
    # to the same packed coefficient array for multiple rounds.
    idx = np.arange(0,len(dd),41)
    dd, nn = d[::-1,idx], n[::-1,idx]
    levels = {0:nn}
    section_checks = 0
    for bit in (1,2,4,8,16,32):
        nxt = {}
        direct = prefix(dd,nn,bit*2)
        for label,poly in levels.items():
            f = product(poly,twopower(dd,bit))
            for b in (0,1):
                tag = label + bit*b
                g = f[b::2]
                assert np.array_equal(g,direct[tag::2*bit])
                nxt[tag] = g
                section_checks += g.size
        levels = nxt
    return dict(cohorts=dict(Counter(labels)),all_4096_coefficients=len(pos)*4096,
                q_sha256=sha(q.T),mask_contraction_sha256=sha(target),traced_ones=int(TRACE[target].sum()),
                arbitrary_mask_on_splits=central,all_splits=uni,all_split_rows=len(sub),
                explicit_section_rows=len(idx),six_round_section_word_comparisons=section_checks,
                nonzero_remainders=0,coefficient_mismatches=0,fold_mismatches=0)


def lagrange(p):
    # V evaluates at p distinct public scalars. W interpolates. Check a
    # square right inverse, which also proves the adjoint pair W^T,V^T.
    pts = np.arange(p,dtype=Z)
    v = zeros(p,p)
    v[:,0] = 1
    for j in range(1,p):
        v[:,j] = mul(v[:,j-1], pts)
    f = zeros(p+1)
    f[0] = 1
    for j in range(p):
        a = mul(pts[j], f[:j+1])
        f[1:j+2] = f[:j+1]
        f[0] = 0
        f[:j+1] ^= a
    w = zeros(p,p)
    w[-1] = 1
    for j in range(p-2,-1,-1):
        w[j] = f[j+1] ^ mul(pts,w[j+1])
    denom = ev(w,pts)
    assert denom.all()
    w = mul(w,inv[denom])
    assert np.array_equal(apply_matrix(v,w),np.eye(p,dtype=Z))
    return v,w


def test_transpose(dn, pars):
    # Word-level check of both eliminated sides, using arbitrary weights.
    # This never instantiates a physical circuit.
    x = B.ELTS
    p3 = mul(x,sq[x])
    p15 = mul(p3,twopower(p3,4))
    p255 = mul(p15,twopower(p15,16))
    p1023 = mul(p3,twopower(p255,4))
    assert np.array_equal(sq[mul(x,sq[p1023])],inv)
    d, n = dn[:36,::200][::-1].astype(Z), dn[36:,::200][::-1].astype(Z)
    h = reciprocal(d,512)
    l = n
    widths = {}
    c = pars[-2]
    H = effective_matrix(c,8)
    proj = apply_matrix(H,twopower(h,8))
    # Forward left interpolation. Elide the output of the final stage.
    for k in (1,2,4):
        p = 70*k
        v,w = lagrange(p)
        u = mul(apply_matrix(v[:,:len(l)],l),
                apply_matrix(v[:,::k][:,:36],twopower(d,k)))
        assert np.array_equal(apply_matrix(w,u),product(l,twopower(d,k),k))
        l = apply_matrix(w,u)
        if k == 4:
            left_phase = red(mul(u,apply_matrix(w.T,proj)),axis=0)
    target = red(mul(l,proj),axis=0)
    assert np.array_equal(left_phase,target)
    # Right steps use transposed products. For the upper half, transfer
    # all coefficients of the powers h^8 to the phase (inverse Frobenius).
    weights = twopower(apply_matrix(H.T,l),512)
    right_phase = red(mul(weights[:256],h[:256]),axis=0)
    for r in (1,2,4,8,16,32,64,128):
        a = min(18,2*r)
        p = a+r-1
        widths[r] = p
        v,w = lagrange(p)
        z = zeros(p,h.shape[1])
        t = r-a+1
        z[max(0,-t):] = sq[h[max(0,t):2*r]]
        for b in (0,1):
            u = mul(apply_matrix(v[:,:a][:,::-1],d[b:2*a:2]),
                    apply_matrix(w.T,z))
            got = apply_matrix(v[:,:r].T,u)
            assert np.array_equal(got,h[2*r+b:4*r:2])
            if r == 128:
                right_phase ^= red(mul(u,apply_matrix(v[:,:r],weights[2*r+b:4*r:2])),axis=0)
    assert np.array_equal(twopower(right_phase,8),target)
    # A two-step central bridge. A=d^3 used twice, once in n*A,
    # then as A^4 in the phase. No n*d^15 or top half h[256:] is needed.
    v,w = lagrange(106)
    f = apply_matrix(v[:,:36],d)
    # Evaluate d(t)^3 by squaring f in the field.
    a3 = apply_matrix(w,mul(f,sq[f]))
    assert np.array_equal(a3,product(d,sq[d],2))
    v,w = lagrange(140)
    p = apply_matrix(w,mul(apply_matrix(v[:,:35],n),apply_matrix(v[:,:106],a3)))
    assert np.array_equal(p,prefix(d,n,4))
    v,w = lagrange(560)
    weight = apply_matrix(effective_matrix(c,16),twopower(h[:256],16))
    join = mul(apply_matrix(v[:,:140],p),apply_matrix(v[:,::4][:,:106],twopower(a3,4)))
    shared_phase = red(mul(join,apply_matrix(w.T,weight)),axis=0)
    assert np.array_equal(shared_phase,target)
    return dict(rows=len(target),verification="word-level transposition and symbolic bilinear identities",
                fourier_mask_sha=sha(c),target_sha=sha(target),terminal_mismatches=0,
                middle_r_to_products_per_parity=widths,interpolation_sizes=sorted(set([70,140,280,106,560,*widths.values()])),
                inverse_chain_inputs=4096,tensor=check_tensor())


def prices():
    # Formula-level budgets. Neither an emitted implementation nor an
    # official score. Each rank term is priced at 42 CCX or 42 CCZ.
    _, ratio, base = score_info()
    def h(m):
        r = 1
        cost = int(m>=2)
        while 2*r < m:
            cost += 2*(r-1+min(18,2*r))
            r *= 2
        return cost
    def screen(left,right,phase,keep,desc):
        t = 42*(left+right+phase+5)
        q = 865+12*(keep+5)+1  # one clean bit for a public masked form
        return dict(schedule=desc,left_products=left,reciprocal_products=right,
                    inverse_products=5,terminal_trace_triples=phase,total_product_terms=t//42,
                    block_T_envelope=t,retained_words=keep+5,mask_scratch_bits=1,retained_Q=q,
                    retained_score_at_envelope_B=ratio*q*q*(base+t)/1e9,
                    Q_at_300_for_envelope=math.floor(math.sqrt(300e9/(ratio*(base+t)))),
                    Q_at_290_for_envelope=math.floor(math.sqrt(290e9/(ratio*(base+t)))))
    regular = {}
    for k in (1,2,4,8,16,32,64):
        l = 70*(k-1)
        m = 4096//k
        regular[k] = dict(direct_left=l, shared_reciprocal=h(m),
                          total_including_inverse=l+h(m)+5,block_T_envelope=(l+h(m)+5)*42)
    return dict(regular=regular, alternatives=[
        screen(210,h(512),280,210+511,'k8 project final left product into phase'),
        screen(490,h(256),2*145,490+255,'k8 project upper reciprocal half into phase'),
        screen(106+140,h(256),560,106+140+255,'reuse d^3 on both sides of k4-to-k16 bridge')])


def write_json(name, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n'
    path = HERE / name
    path.write_text(text, encoding='utf-8', newline='\n')
    assert path.read_text(encoding='utf-8') == text
    print(name,digest(path),flush=True)


def main():
    certified, _, _ = score_info()
    pars, public = public_masks()
    witness, dn, selected = replay(pars)
    detailed = verify_dense(selected,pars)
    transposed = test_transpose(dn,pars)
    print("VERIFIED transpositions and quotient",detailed['all_4096_coefficients'],flush=True)
    spans = measured_spans(dn)
    table = sweep_table(spans, public)
    assert min(row['best_floor_B'] for row in table['scans']) > 300
    measured = dict(scope="isolated algebra and word-level replay only",source_sha256=SOURCE,
                    own_sha256=digest(Path(__file__)), replay=witness, quotient_examples=synthetics(),
                    arbitrary_contractions=detailed, masks_and_ranks=public,
                    weighted_affine_spans=spans, word_transpositions=transposed)
    forecast = dict(build=False,net_saving=None,physical_candidate=False,
                    assumptions="Neutral error factor from #76 and unchanged other stages. "
                    "Exact product counts are for the stated formulas only, priced at 42 per term.",
                    prices=prices(),sweep_bound=table,
                    restricted_family="Disjoint epochs, 13 inert spectators, D and N accessible by affine maps at each "
                    "boundary. Each epoch conveys at most Q-865 bits of formal bilinear rank, and makes "
                    "the named side linearly readable over time. This does not cover interleaved or partial projections.",
                    mask_law="The rank witnesses are deterministic. Probability bounds require independent uniform "
                    "field masks or their quotient by the free linear correction. No assumption about official draws.",
                    exclusions="No emitted gates, no physical HMR replay, no submission, no official scoring.")
    hand = dict(build=False,net_saving=None,physical_candidate=False,
                scope="max_cartier, original fixed public #76 D,N, Apache-2.0",
                certified_76=certified,weighted_passed=witness['cohorts']['weighted']['accepted'],
                historical_passed=witness['cohorts']['historical']['accepted'],
                directed_passed=witness['cohorts']['directed']['accepted'],
                original_flags=74, flagged_nonpolynomial=72, flagged_zero_input=2,
                arbitrary_4096_coefficients=detailed['all_4096_coefficients'],
                k8_word_mismatches=0,
                k8_k16_protected_ranks=[public['splits'][k]['protected_rank'] for k in (8,16)],
                k8_k16_affine_bits=[spans[k]['binary_affine_rank'] for k in (8,16)],
                projected_smallest_block_T=forecast['prices']['regular'][8]['block_T_envelope'],
                projected_smallest_retained_Q=min(a['retained_Q'] for a in forecast['prices']['alternatives']),
                projected_k8_k16_full_sweep_floors_B=[min(row['best_floor_B'] for row in table['scans'] if row['k']==k)
                                                     for k in (8,16)],
                limitation=forecast['restricted_family'],
                next_open="Compute chosen projections of both sides together without full recomputation or a separated phase cut.")
    write_json('receipt.json',dict(CERTIFIED=certified,VERIFIED=measured,PROJECTED=forecast))
    write_json('handoff.json',hand)


if __name__ == '__main__':
    main()

