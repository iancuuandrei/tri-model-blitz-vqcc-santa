from pathlib import Path

# SPDX-License-Identifier: Apache-2.0
r"""A column of the #76 return walk in its own two registers.

Local fixed VQCC RS[4095,4025,71] circuit research. Only run with
python -I -B ..\guard.py check.py and the assigned CPU environment.
No compiler, circuit files or verifier. See REPORT.md for provenance.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import csv
import hashlib
import importlib.util
import itertools
import json
import os
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
SRC = LAB/"source76"
RUNS = SRC/"stack/fixed_input/runs"
OUTER = RUNS/"20261118T032100Z-dqi-outer-splice"
BLOCK = RUNS/"20261118T033800Z-dqi-block-source"
PENCIL = LAB/"s3_scalar_02/max_pencil/check.py"
BRIDGE = LAB/"free_width_arch_30/neon_bridge/check.py"
BASE = LAB.parent/"dqi_astra76_grandfusion_q889/RESULTS.json"
TAPE = LAB/"free_width_arch_06/tmp/tape.npy"
LEVELS = LAB/"audit/levels.csv"
INTAKE = LAB/"audit/intake.json"
assert HERE == Path.cwd() and os.environ["CUDA_VISIBLE_DEVICES"] == ""


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


# Exactly the same module-only import contract as transport33.py.
assert sha(PENCIL) == "3b52f735d7cb050c1b28686bf25fcef7029c852b278202c5906cbc4bf65f6cec"
assert sha(BRIDGE) == "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
spec = importlib.util.spec_from_file_location("pencil_word_76", PENCIL)
Z = importlib.util.module_from_spec(spec)
try:
    os.chdir(PENCIL.parent)
    spec.loader.exec_module(Z)
finally:
    os.chdir(HERE)
P = Z.word
mm, inv, mul, eq = Z.sm, Z.iv, Z.mul, Z.eq
flat, scale, times = P.flat, P.scale12, P.fields_mul
D, R, delta, beta = Z.d, Z.R, Z.delta, Z.beta
SH = [next(x for x in range(4096) if mm(x, x) ^ x == d ^ 2048) for d in D]
assert list(D) == read(BASE)["converter_places"]


def pair_flat(x):
    return x.transpose(1, 0, 2).reshape(4, -1)


def witness(dn, nn, stats):
    """Produce the compact test fixture and independent full scan port.
    The circuit gets neither the expected outputs nor a copy of the locator.
    """
    ok, gamma, border, even, a, b, r, q, hs, y = Z.split_source(dn, nn, stats)
    if not len(ok):
        return ok, None, None, None
    dn, nn = dn[:, ok], nn[:, ok]
    t = mul(y[8][0], Z.inv[b[8][0]])
    h, eta, z, sig = {}, {}, {}, 0
    for i in reversed(range(8)):
        h[i] = hs[i] ^ mul(q[i], t)
        sig = sig ^ h[i][1]
        t ^= mul(r[i][1], sig)
        cross = 0 if i == 7 else Z.km(q[i], Z.contract(a[i+1], eta, i, i+1), i)
        z[i] = mul(R[i], h[i] ^ cross)
        eta[i] = Z.ratio(z[i], Z.rem(b[i], i)[:, None], i)
    k = Z.pack(a, even, eta, t, gamma, border)
    Z.check_equation(dn, nn, k)
    # This separate reverse oracle starts from K, inverts every Hermite cell,
    # recovers h, and backs through the centre and the split to D,N.
    e, o = P.SQRT[k[::2]], P.SQRT[k[1::2]]
    tau1 = e[-1]
    tau0 = o[-1] ^ mul(gamma, tau1)
    top = e[-2] ^ mul(gamma, tau0) ^ mul(tau1, int(Z.P[0][-2, 0]))
    slots = {}
    back = {}
    cells = []
    for i in range(8):
        A, V = Z.rem(a[0], i), Z.rem(even, i)
        theta = np.array([[int(P.SQRT[D[i]])], [1]], dtype=Z.Z)
        L = V ^ Z.km(theta, A, i)
        E, O = Z.rem(e, i), Z.rem(o, i)
        U = Z.ratio(E ^ Z.km(theta, O, i), L, i)
        W = Z.ratio(O ^ Z.km(A, U, i), L, i)
        slots[i] = np.stack((U ^ Z.km(theta, W, i), W), axis=1)
        eq(slots[i], eta[i])
        top ^= mul(beta[0, i], Z.km(A, W, i)[1])
        cells.extend([E, O])
    eq(top, border)
    eq(np.stack((tau0, tau1)), t)
    for i in range(8):
        raw = Z.km(Z.rem(b[i], i)[:, None], slots[i], i)
        u = 0 if i == 7 else Z.km(q[i], Z.contract(a[i+1], slots, i, i+1), i)
        back[i] = mul(inv(R[i]), raw) ^ u
        eq(back[i], h[i])
    tau = np.stack((tau0, tau1))
    sigma = np.bitwise_xor.reduce([back[i][1] for i in range(8)], axis=0)
    for i in range(8):
        tau ^= mul(r[i][1], sigma)
        sigma ^= back[i][1]
        back[i] ^= mul(q[i], tau)
        eq(back[i], hs[i])
    assert not sigma.any()
    yy = mul(tau, b[8][0])[None]
    aa, bb = a[8], b[8]
    for i in reversed(range(8)):
        yy = Z.by_m(yy, i) ^ Z.lift(back[i], aa[:, None])
        aa, bb = Z.restore(aa, bb, r[i][:, 0], q[i][:, 0], i)
        eq(yy, y[i])
    ev = mul(gamma, aa)
    ev[:-1] ^= bb
    eq(P.SQ[ev], dn[::2])
    eq(P.SQ[aa], dn[1::2])
    un = mul(top, aa)
    un[:-1] ^= yy[:, 0]
    eq(P.SQ[un], nn[::2])
    eq(P.SQ[yy[:, 1]], nn[1::2])

    # The stream below is checked for several different selections of
    # sites removed from the ordinary cross.
    for subset in ((1,), (1, 2, 3), tuple(range(1, 8))):
        word_stream(subset, a, r, q, h, eta, gamma, cells, z, stats)
    # The physical implementation derives all locator controls from A0,B0.
    # No oracle slots, preloaded ratios or redundant projections are inputs.
    x = np.vstack([a[0], b[0], gamma, *(pair_flat(h[j]) for j in range(8)), t, border])
    out = np.vstack([a[0], even, *cells, o[-1], tau1, e[-2]])
    assert not Z.P[0][-2, 0] and x.shape == out.shape == (71, len(ok))
    return ok, x.T.astype("<u2"), out.T.astype("<u2"), k.T.astype("<u2")


def word_stream(subset, a, r, q, h, eta, gamma, cells, z, stats):
    pending = {j:h[j].copy() for j in range(8)}
    retained = {}
    for j in reversed(range(8)):
        c = np.zeros_like(h[j])
        for k, item in retained.items():
            c ^= mul(Z.wt[j, j+1, k], Z.km(Z.rem(a[j+1], k)[:, None], item, k))
        s = mul(R[j], pending[j] ^ Z.km(q[j], c, j))
        eq(s, z[j])
        if j != 0 and j not in subset:
            # The ordinary pivot/cross is unmodified on these positions.
            retained[j] = eta[j]
            continue
        t = Z.km(r[j], s, j)
        for i in reversed(range(j)):
            y = Z.km(q[i], t, i)
            pending[i] ^= mul(Z.wt[i, i+1, j], y)
            diff = y ^ Z.km(q[i], t, j)
            if subset == (1,):
                stats["wrong_place_detected"] += int(np.any(diff, axis=(0, 1)).sum())
            s = mul(delta(i, j), s) ^ y ^ diff
            t = mul(delta(i, j), t) ^ Z.km(r[i], s, j)
        eq(t, Z.km(Z.rem(a[0], j)[:, None], eta[j], j))
        e, o = (s ^ mul(gamma, t)).transpose(1, 0, 2)
        e = e ^ Z.pair(mul(D[j], t[1, 1]), t[0, 1] ^ t[1, 1])
        eq(e, cells[2*j])
        eq(o ^ t[:, 0], cells[2*j+1])


# -------------------- Public linear circuits and binary products --------------------
def linear_sum(vec, w):
    out = [0]*12
    for x, v in zip(vec, w, strict=True):
        if v:
            out = [a ^ b for a,b in zip(out, scale(x, int(v)), strict=True)]
    return out


def add(s, src, dest, factor=1):
    assert set(src).isdisjoint(dest)
    s.add(dest, scale(s.get(src), int(factor)))


def scl(s, x, k):
    assert k
    s.set(x, scale(s.get(x), int(k)))


def native(s, w, i):
    add(s, w[1], w[0], SH[i])


def rotate(s, x, y, i):
    h = int(P.SQRT[D[i]])
    add(s, x[0], y[0], h)
    add(s, x[1], y[0], D[i])
    add(s, x[0], y[1])
    add(s, x[1], y[1], h ^ 1)


def prod(s, x, y, z, j):
    P._cell_prod(s, flat(x), flat(y), flat(z), SH[j])


def mul2(s, x, y):
    """y <- x*y in the native basis. Return 24 old-coordinate signs."""
    tmp = s.alloc(len(y))
    s.product(x, y, tmp)
    s.swap(tmp, y)
    return s.hmr(tmp)


def conjugate(s, x):
    add(s, x[12:], x[:12])


def pay_adj(s, x, y, rec):
    old, adj = rec
    s.pay(old, s.get(y))
    f = times(P.bar_planes(s.get(x)), s.get(y))
    s.pay(adj[0], f[:12])
    s.pay(adj[1], f[12:])


def deferred(s, x, y, key, past=None):
    """Model the identical division entry or source_reentry in held_mask_timing."""
    conjugate(s, x)
    old = mul2(s, x, y)
    conjugate(s, x)
    n = P.norm_alloc(s, x)
    ma, mb = P.inv12_64(s, n)
    P.settle_inv12_masks(s, ma, mb, x)
    if past is not None:
        s.pay(past[1], s.get(n))
    adj = [mul2(s, n, half) for half in (y[:12], y[12:])]
    if past is not None:
        s.pay(past[0], s.get(y))
    s.deferred[key] = (old, adj, s.hmr(n))


def restore_source(s, x, y, key):
    """source_return. 99 T. The measured inverse goes through the probe."""
    old, adj, ni = s.deferred.pop(key)
    phase = mul2(s, x, y)
    pay_adj(s, x, y, (old, adj))
    return phase, ni


# Derive the paired 70-AND phase, including its 42 shared norm corrections,
# from the R30 GF4 evaluation basis and the five identities in
# source76/neon_kernels.py:_build_gf4_group_lift. No generator is imported.
@cache
def phase_plan():
    forms = P.base_forms(12)
    # For 4-bit places the last two factors loop in the opposite order.
    order = list(range(15))
    for k in range(15, 42, 9):
        order.extend(k+3*a+b for b in range(3) for a in range(3))
    rows = [P.tensor_masks(12)[i] for i in order]
    linear = [0]*24
    norm, shared = [], []
    for a in range(0, 42, 3):
        (u, _), (v, _), (w, _) = rows[a:a+3]
        assert u ^ v == w
        # The generic binary reconstruction may differ from a GF4-linear
        # solver. Reconstruct W for the 14 true GF4 products below.
        assert forms[order[a]] == u
        W, V = weights()[a//3]
        p, q, r = u << 12, v << 12, w << 12
        z, t = v << 24, u << 24
        shared.extend([(z^u^r, t^v^p, (W^V)<<12),
                       (z^u^q, t^v^r, V|((W^V)<<12)),
                       (z^w^p, t^u^q, W|(V<<12)),
                       (z^w^q, t^u^r, V|(V<<12)),
                       (z^v^p, t^w^q, W)])
        raw = (W^V) | (W<<12)
        norm.extend([(u,p,W^V,raw),(v,q,W,raw),(w,r,V,raw)])
        for k in range(12):
            z0 = (W if w>>k&1 else 0) ^ (V if u>>k&1 else 0)
            linear[k] ^= z0
            linear[k+12] ^= z0<<12
    assert len(norm) == 42 and len(shared) == 70
    return norm, shared, linear


@cache
def weights():
    masks = P.base_forms(12)
    fs = [(masks[i],masks[i+1]) for i in range(0,15,3)]
    fs += [(masks[k+j], masks[k+3+j]) for k in range(15,42,9) for j in range(3)]
    assert len(fs) == 14
    piv = {}
    for i,j in itertools.product(range(12), repeat=2):
        x = 0
        for p,(u,v) in enumerate(fs):
            a,b,c,d = u>>i&1, v>>i&1, u>>j&1, v>>j&1
            x |= ((a*c ^ b*d) | ((a*d ^ b*c ^ b*d)<<1)) << (2*p)
        val = mm(1<<i,1<<j)
        while x:
            t = x.bit_length()-1
            if t not in piv:
                piv[t] = x,val
                break
            u,v = piv[t]
            x ^= u
            val ^= v
        assert x or not val
    sol = []
    for k in range(28):
        x,v = piv.get(k, (1<<k, 0))
        sol.append(v ^ P.apply_cols(sol,x^(1<<k)))
    return list(zip(sol[::2],sol[1::2]))


def phase_lift(s, x, heads, payload, old_inverse, denominator, previous):
    """Bit-plane realization of restore_divide_fused0 (also used at 1).
    Every AND is available for a linear sign of the physical head. 'paid'
    are classical coefficient checks and are never quantum controls.
    """
    total = s.T
    measured = [mul2(s, x, h) for h in heads]
    conjugate(s, x)
    old = mul2(s, x, denominator)
    conjugate(s, x)
    n = s.alloc(12)
    norm, joint, linear = phase_plan()
    xv = s.get(x)
    paid = [0]*24

    def payterm(bit, w):
        for k in P.bits(w):
            paid[k] ^= bit

    def tag(a, b, cols, weight, into=None):
        assert a != b and a and b
        t = s.alloc(1)
        s.v[t[0]] ^= P.planes_xor(cols, P.bits(a)) & P.planes_xor(cols, P.bits(b))
        s.charge(1)
        if into is not None:
            for k in P.bits(weight[0]):
                s.cx(t[0], into[k])
            payterm(s.v[t[0]], weight[1])
        else:
            payterm(s.v[t[0]], weight)
        s.pay(s.hmr(t), [P.planes_xor(cols, P.bits(a)) & P.planes_xor(cols, P.bits(b))])

    for a,b,w,e in norm:
        tag(a,b,xv,(w,e),n)
    for part, c in ((xv[:12],1),(xv[12:],2048)):
        s.add(n, P.linear_cols(part, P.sqcols(12,c)))
    assert s.get(n) == P.norm_form(s, x)
    ma, mb = P.inv12_64(s, n)
    P.settle_inv12_masks(s, ma, mb, x)
    s.pay(old_inverse, s.get(n))
    adj = [mul2(s, n, half) for half in (denominator[:12], denominator[12:])]
    if payload is not None:
        for h, rec in zip(heads, payload, strict=True):
            pay_adj(s, x, h, rec)
    for val, w in zip(xv, linear, strict=True):
        payterm(val, w)
    for a,b,w in joint:
        tag(a,b,xv+s.get(n),w)
    # Equivalent sign factoring: sum_w phase(mask,conj(w)*h) while w
    # is live, with h unchanged throughout, including norm computation.
    assert paid == times(xv[:12], s.get(n)) + times(xv[12:], s.get(n))
    for h, mask in zip(heads, measured, strict=True):
        s.pay(mask, times(P.bar_planes(paid), s.get(h)))
    s.pay(previous, s.get(denominator))
    assert s.T-total == 557
    return old, adj, s.hmr(n)

# -------------------- Fold one column all the way to the scan cells --------------------
@cache
def outer_terms():
    """Polarized kernel #76, constant only. Basis weights from R30."""
    import ast
    tree = ast.parse((SRC/"polarized_gf16_kernels.py").read_text(encoding="utf-8-sig"))
    leaf, = [ast.literal_eval(t.value) for t in tree.body if isinstance(t, ast.Assign)
             and getattr(t.targets[0], "id", None) == "OUTER2X2_GF4_11"]
    masks = P.base_forms(12)
    fs = [(masks[i],masks[i+1]) for i in range(0,15,3)]
    fs += [(masks[k+j], masks[k+3+j]) for k in range(15,42,9) for j in range(3)]
    terms = []
    for (a,b), w in zip(fs,weights(),strict=True):
        pack = (a,b,a<<12,b<<12)
        outputs = [z<<(12*i) for i in range(4) for z in w]
        for x,y,z in leaf:
            terms.append((P.apply_cols(pack,x), P.apply_cols(pack,y), P.apply_cols(outputs,z)))
    assert len(terms) == 154
    for i,j in itertools.product(range(24),repeat=2):
        test = P.red(o for x,y,o in terms if (x>>i) & (y>>j) & 1)
        assert test == mm(1<<(i%12),1<<(j%12))<<(12*(2*(i//12)+j//12))
    return terms


def reduce4(ac, ad, bc, bd, j):
    return [ac ^ mm(D[j],bd), ad ^ bc ^ bd]


def injection(w, j, i, side, damaged=False):
    """Given the four scalar products (ac,ad,bc,bd), form three destinations.
    y receives qT mod j. h0_even receives qT_even mod i. With the odd row
    processed first it must therefore also receive q*[theta_j T_odd]_j mod i.
    """
    u = [(w>>(12*k))&4095 for k in range(4)]
    y = reduce4(*u,j)
    target = reduce4(*u,i)
    if side:
        k = int(P.SQRT[D[j]])
        ac,ad,bc,bd = u
        other = reduce4(mm(k,ac)^mm(D[j],ad), ac^mm(k^1,ad),
                        mm(k,bc)^mm(D[j],bd), bc^mm(k^1,bd), i)
        if damaged:
            # Tempting, but wrong: reducing at i does not commute with theta_j.
            other = [mm(k,target[0])^mm(D[j],target[1]), target[0]^mm(k^1,target[1])]
    else:
        other,target = target,[0,0]
    return y + [mm(Z.wt[i,i+1,j],x) for x in other+target]


@cache
def inject_terms(j,i,side,damaged=False):
    if side:
        terms = outer_terms()
    else:
        terms = []
        # The second pass needs just two reductions. Use the independent
        # products ac, bd, (a+b)(c+d) in the symmetric tensor quotient.
        for u,w in P.tensor_masks(12):
            terms.extend([(u,u,w^(w<<12)), (u<<12,u<<12,(w<<36)^(w<<12)),
                          (u^(u<<12),u^(u<<12),w<<12)])
        # bd contributes itself to both ad+bc+bd and the Karatsuba cross.
        # ad+bc = (a+b)(c+d) + ac + bd, so the high output is ac + (a+b)(c+d).
        assert len(terms) == 126
    terms = [(x,y,sum(k<<(12*l) for l,k in enumerate(injection(w,j,i,side,damaged))))
             for x,y,w in terms]
    assert all(x and y and w for x,y,w in terms)
    if not damaged:
        for a,b in itertools.product(range(24), repeat=2):
            expected = mm(1<<(a%12),1<<(b%12)) << (12*(2*(a//12)+b//12))
            vec = injection(expected,j,i,side)
            got = P.red(w for x,y,w in terms if (x>>a) & (y>>b) & 1)
            assert got == sum(k<<(12*l) for l,k in enumerate(vec))
    return terms


def inject(s, q, t, y, head, j, i, side, damaged=False):
    w = flat(q)+flat(t)
    out = flat(y+head[0]+head[1])
    assert len(set(w+out)) == 120
    terms = inject_terms(j,i,side,damaged)
    s.emit_mixed(w, out, [(a,b<<24,c) for a,b,c in terms])


def stream(s,j,r,q,h,gamma,H,masks,damaged=False):
    """The scaled head S_j is consumed before r_j is retired."""
    data = h[j]
    rotate(s, data[1], data[0], j)
    for side in (1, 0):
        y = data[side]
        tbits = s.alloc(24)
        t = [tbits[:12], tbits[12:]]
        prod(s, r[j], y, t, j)
        for i in reversed(range(j)):
            for x in y:
                scl(s,x,delta(i,j))
            inject(s,q[i],t,y,h[i],j,i,side,damaged)
            for x in t:
                scl(s,x,delta(i,j))
            prod(s,r[i],y,t,j)
        if side:
            add(s, t[1], H, beta[0,j])
        else:
            add(s, t[0], data[1][0])
            add(s, t[1], data[1][1])
        for z, dst in zip(t, y):
            s.product(gamma,z,dst)
        rotate(s,t,y,j)
        native(s,t,j)
        masks[j,side] = s.hmr(tbits)
    rotate(s, data[1], data[0], j)


def matmul(a,b):
    return np.bitwise_xor.reduce(mul(a[:,:,None],b[None,:,:]),axis=1)


def inverse(m):
    n = len(m)
    a = np.hstack((m,np.eye(n,dtype=Z.Z)))
    for k in range(n):
        p = k + int(np.flatnonzero(a[k:,k])[0])
        a[[k,p]] = a[[p,k]]
        a[k] = mul(a[k], inv(a[k,k]))
        f = a[:,k].copy()
        f[k] = 0
        a ^= mul(f[:,None],a[k])
    eq(a[:,:n],np.eye(n,dtype=Z.Z))
    return a[:,n:]


def grid(n):
    v = np.ones((n,n),dtype=Z.Z)
    for k in range(1,n):
        v[:,k] = mul(v[:,k-1],np.arange(n,dtype=Z.Z))
    return v


def hold(s, rows, weights0):
    """Reversible pivot, no scratch. Coefficients are public."""
    k = next(i for i,w in enumerate(weights0) if w)
    p = rows[k]
    w = int(weights0[k])
    def others():
        for j,c in enumerate(weights0):
            if k != j and c:
                add(s,rows[j],p,c)
    scl(s,p,w)
    others()
    def undo():
        others()
        scl(s,p,inv(w))
    return p, undo


@cache
def pencils(i,js):
    """Pencil for a punctured tail. Denominators still use ALL places.
    Replace A_{i+1} by its CRT interpolant over just js, degree < 2*len(js).
    """
    n = len(js)*2
    length = 16-2*i
    roots = grid(n+1)
    basis = inverse(roots)
    A = np.eye(length, dtype=Z.Z)
    coeff = matmul(inverse(np.vstack([Z.rem(np.eye(n,dtype=Z.Z),j) for j in js])),
                   np.vstack([Z.rem(A,j) for j in js]))
    left = matmul(roots[:,:n],coeff)
    right = []
    for j in js:
        a,b = Z.rem(basis,j)
        right.extend([mul(Z.wt[i,i+1,j],b), mul(Z.wt[i,i+1,j],a^b)])
    right = np.stack(right).T
    # Check every F-bilinear column, original contraction versus new pencil.
    table = np.zeros((2,length,n), dtype=Z.Z)
    for p,(u,v) in enumerate(zip(left,right)):
        z = mul(u[:,None], v[None,:])
        table[0] ^= mul(p^1,z)
        table[1] ^= z
    for k,j in enumerate(js):
        for l in range(2):
            target = Z.km(Z.rem(A,j),np.eye(2,dtype=Z.Z)[:,l,None],j)
            eq(table[:,:,2*k+l], mul(Z.wt[i,i+1,j],target))
    return list(zip(left.tolist(),right.tolist()))


def cross(s,c,q,h,i,js,rev):
    """The probe separates two DIFFERENT sweeps. The return is stock."""
    js = tuple(js)
    for z in (0,1):
        p = h[i][z]
        if rev:
            for a in p:
                scl(s,a,inv(R[i]))
        if not js:
            if not rev:
                for a in p:
                    scl(s,a,R[i])
            continue
        tbits = s.alloc(24)
        t = [tbits[:12],tbits[12:]]
        if len(js) <= 2:
            for j in js:
                P._cell_rem(s,c,D[j])
                wt = Z.wt[i,i+1,j]
                for a in t:
                    scl(s,a,inv(wt))
                prod(s,c[:2],h[j][z],t,j)
                for a in t:
                    scl(s,a,wt)
                P._cell_rem(s,c,D[j])
        else:
            for k,(u,v) in enumerate(pencils(i,js)):
                a,undoa = hold(s,c,u)
                b,undob = hold(s,flat([h[j][z] for j in js]),v)
                # Outputs (1+k,1) of one scalar product.
                add(s,t[1],t[0],k^1)
                s.product(a,b,t[1])
                add(s,t[1],t[0],k^1)
                undob()
                undoa()
        prod(s,q,t,p,i)
        mark = s.hmr(tbits)
        # Exact HMR sign via the original quadratic sites. A controlled CZ
        # for each binary term, with linear CNOT fanout on the mask.
        sign = [0]*24
        for j in js:
            P._cell_rem(s,c,D[j])
            native(s,c[:2],j)
            native(s,h[j][z],j)
            f = times(s.get(flat(c[:2])),s.get(flat(h[j][z])))
            w = Z.wt[i,i+1,j]
            v = [x^y for x,y in zip(f[:12],scale(f[12:],SH[j]))]
            sign = [x^y for x,y in zip(sign,scale(v,w)+scale(f[12:],w))]
            native(s,h[j][z],j)
            native(s,c[:2],j)
            P._cell_rem(s,c,D[j])
        s.pay(mark,sign)
        if not rev:
            for a in p:
                scl(s,a,R[i])

# -------------------- Closed context for the changed calls --------------------
# All matrices below are public invertible changes of coordinates. The
# xform in the harness uses ordinary public 0..15 points. This changes
# only CXs from #76's GF(16) choice. Neither set is a zero of a place.
@cache
def change(n,kind,i,reverse):
    rows = grid(n)
    if kind == "chart":
        rows = np.vstack([Z.rem(np.eye(n,dtype=Z.Z),i),rows[:n-2]])
    back = inverse(rows)
    return (back if reverse else rows).tolist()


def basis(s,v,kind="grid",i=0,reverse=False):
    m = change(len(v),kind,i,reverse)
    assert len(set(flat(v))) == len(v)*12
    before = [s.get(w) for w in v]
    for w,row in zip(v,m):
        s.set(w, linear_sum(before,row))


def xform(s,tail,u,g,up,i):
    if up:
        basis(s,tail)
    for k,target in enumerate(tail):
        t = 1
        weights0 = []
        for _ in g:
            weights0.append(t)
            t = mm(t,k)
        w,undo = hold(s,g,weights0)
        add(s,u[1],u[0],k)
        m = mm(k,k)^k^D[i]
        if up:
            scl(s,target,m)
        s.product(u[0],w,target)
        if not up:
            scl(s,target,inv(m))
        add(s,u[1],u[0],k)
        undo()
    if not up:
        basis(s,tail,reverse=True)


def erase_inverse(s, x, im):
    """Test fixture only. Pay the inverse sign from a source rebuilt to N."""
    n = P.norm_alloc(s,x)
    s.conj(n,True)
    c = P.norm_alloc(s,n)
    rec = P.narrow19(s,c)
    P.settle_narrow19(s,rec,P.norm_form(s,n))
    a,b = s.get(n[:6]),s.get(n[6:])
    t = times([u^v for u,v in zip(a,b)],s.get(c)) + times(b,s.get(c))
    s.pay(im,P.linear_cols(t,P.tower(12)[1]))
    s.conj(c,True)
    debt = s.hmr(c)
    c = P.norm_alloc(s,n)
    P.phase_inverse_six(s,c,debt)
    s.pay(s.hmr(c), P.norm_form(s,n))
    s.conj(n,False)
    s.pay(s.hmr(n), P.norm_form(s,x))


def finish_division(s, x, y, key):
    """Expensive harness closure, external to the changed path.
    It avoids opening any unpaid signs when comparing end-to-end.
    """
    mask,ni = restore_source(s,x,y,key)
    n = P.norm_alloc(s,x)
    ma,mb = P.inv12_64(s,n)
    P.settle_inv12_masks(s,ma,mb,x)
    s.pay(ni,s.get(n))
    # Form each half of x/norm(x) while the other operand is unchanged.
    z = []
    for half in [x[:12],x[12:]]:
        p = s.alloc(12)
        s.product(n,half,p)
        z.extend(s.get(p))
        s.pay(s.hmr(p),times(s.get(half),s.get(n)))
    s.pay(mask,times(P.bar_planes(z),s.get(y)))
    erase_inverse(s,x,s.hmr(n))


def visit(s,key,g,y,i,mode,prior=None):
    """Only public rem/basis changes around calls with K24 native tensors."""
    P._cell_rem(s,g,D[i])
    native(s,g[:2],i)
    native(s,y,i)
    c, t = flat(g[:2]), flat(y)
    if mode == "entry":
        deferred(s,c,t,key,prior)
        rec = None
    elif mode == "post":
        rec = restore_source(s,c,t,key)
    else:
        assert mode == "end"
        finish_division(s,c,t,key)
        rec = None
    native(s,y,i)
    native(s,g[:2],i)
    P._cell_rem(s,g,D[i])
    return rec


def source_post(s,r,e,h,i,streamed):
    if streamed:
        a,b = visit(s,"r"+str(i),e,r,i,"post")
        return a,b,None
    P._cell_rem(s,e,D[i])
    for v in [e[:2],r,*h]:
        native(s,v,i)
    x,y = flat(e[:2]),flat(r)
    old, adj, im = s.deferred.pop("r"+str(i))
    previous = mul2(s,x,y)
    conjugate(s,x)
    olds = [mul2(s,x,flat(u)) for u in h]
    conjugate(s,x)
    n = P.norm_alloc(s,x)
    ma,mb = P.inv12_64(s,n)
    P.settle_inv12_masks(s,ma,mb,x)
    payload = [(k,[mul2(s,n,w) for w in u]) for k,u in zip(olds,h)]
    pay_adj(s,x,y,(old,adj))
    s.pay(im,s.get(n))
    im = s.hmr(n)
    for v in [e[:2],r,*h]:
        native(s,v,i)
    P._cell_rem(s,e,D[i])
    return previous,im,payload


def reenter(s,r,b,h,i,prev):
    P._cell_rem(s,b,D[i])
    for x in [b[:2],r,*h]:
        native(s,x,i)
    record, im, payload = prev
    s.deferred["r"+str(i)] = phase_lift(s,flat(b[:2]),[flat(w) for w in h],
                                        payload,im,flat(r),record)
    for x in [b[:2],r,*h]:
        native(s,x,i)
    P._cell_rem(s,b,D[i])


def terminal(s,a,v,h,H,j,masks,back,fused):
    """Stock 297 T post-jet, or the #76 return with 48 old or T masks."""
    P._cell_rem(s,a,D[j])
    P._cell_rem(s,v,D[j])
    x,b = a[:2], v[:2]
    u,w = h
    rotate(s,x,b,j)
    rotate(s,w,u,j)
    for reg in (x,b,u,w):
        native(s,reg,j)
    A,B,U,W = map(flat,(x,b,u,w))
    if not back:
        assert not fused
        # jet_macros.joint, with the factor at the top trace selected
        # in the #76 native basis (its high component is shift invariant).
        tmp = s.alloc(24)
        s.product(A,W,tmp)
        add(s,tmp[12:],H,beta[0,j])
        for p,q in zip(B,A):
            s.cx(p,q)
        for p,q in zip(U,W):
            s.cx(p,q)
        s.product(A,W,tmp)
        for p,q in zip(B,A):
            s.cx(p,q)
        for p,q in zip(U,W):
            s.cx(p,q)
        s.swap(tmp,W)
        masks[j,1] = s.hmr(tmp)
        masks[j,0] = mul2(s,B,U)
        for p,q in zip(U,W):
            s.cx(p,q)
    else:
        # sequential / npclose from R30. Values are in native place.
        conjugate(s,B)
        mu = mul2(s,B,U)
        conjugate(s,B)
        n = P.norm_alloc(s,B)
        ma,mb = P.inv12_64(s,n)
        P.settle_inv12_masks(s,ma,mb,B)
        old = [mul2(s,n,half) for half in u]
        ni = s.hmr(n)
        s.pay(mu,times(s.get(B),s.get(U)))
        s.product(A,U,W)
        P.npdiv24_880(s,B,W,earlier=(U,old,ni))
        for side,reg in enumerate((U,W)):
            value = times(s.get(A),s.get(reg)) if fused else s.get(reg)
            s.pay(masks.pop((j,side)), value)
    for reg in (x,b,u,w):
        native(s,reg,j)
    rotate(s,w,u,j)
    rotate(s,x,b,j)
    if back:
        scl(s,H,inv(beta[0,j]))
        s.product(x[0],w[1],H)
        add(s,w[1],w[0])
        s.product(x[1],w[0],H)
        add(s,w[1],w[0])
        scl(s,H,beta[0,j])
    P._cell_rem(s,v,D[j])
    P._cell_rem(s,a,D[j])


def unscale_gamma(s,lead,gamma,mask):
    # Test fixture. Preserve the lead, divide gamma by it in two halves.
    s.conj(lead,True)
    add(s,lead[6:],lead[:6])
    s.conj(lead,False)
    old = mul2(s,lead,gamma)
    s.conj(lead,True)
    add(s,lead[6:],lead[:6])
    norm = P.norm_alloc(s,lead)
    child = s.alloc(6)
    add(s,norm,child)
    debt = P.narrow19(s,child)
    P.settle_narrow19(s,debt,s.get(norm))
    s.conj(gamma,True)
    for part in (gamma[:6],gamma[6:]):
        z = mul2(s,child,part)
        s.pay(z,times(s.get(norm),s.get(part)))
    s.conj(gamma,False)
    s.conj(child,True)
    mark = s.hmr(child)
    P.phase_inverse_six(s,norm,mark)
    s.pay(s.hmr(norm),P.norm_form(s,lead))
    s.conj(lead,False)
    s.pay(old,times(s.get(lead),s.get(gamma)))
    s.pay(mask,s.get(gamma))


def fixture(rows,expect,streamed=(1,),broken=None):
    """A closed test circuit on all 71 words + 13 spectator wires.
    The price comparison deliberately excludes the common source wrappers.
    """
    s = P.Sim(rows,889)
    spectators = s.alloc(13)
    for k,j in enumerate(spectators):
        s.cx(37*k,j)
        s.cx(630-k,j)
    assert s.live == 865
    start = s.v.copy()
    w = [list(range(i,i+12)) for i in range(0,852,12)]
    a,b,gamma = w[:18],w[18:35],w[35]
    h = [[w[36+4*j:38+4*j],w[38+4*j:40+4*j]] for j in range(8)]
    t0,t1,H = w[68:]
    r = [a[2*i:2*i+2] for i in range(8)]
    q = [b[2*i:2*i+2] for i in range(7)]
    masks, stages, records, old_r, old_q = {}, {}, {}, {}, {}
    def leg(key,fn,*args):
        assert s.live == 865 and not any(s.v[i] for i in s.spare)
        s.stage = key
        v,hm = s.T,s.H
        ans = fn(s,*args)
        assert s.live == 865
        stages[key] = s.T-v
        records[key] = s.H-hm
        return ans

    def setup(s):
        # The test begins at post-centre payloads and recreates the complete
        # source frontier. The common q7 history is outside this comparison.
        for i in range(8):
            A,B = a[2*i:],b[2*i:]
            basis(s,A,"chart",i)
            visit(s,"r"+str(i),B,r[i],i,"entry")
            if i < 7:
                xform(s,A[2:],r[i],B,False,i)
                basis(s,B,"chart",i)
                visit(s,"q"+str(i),A[2:],q[i],i,"entry")
                xform(s,B[2:],q[i],A[2:],False,i)
    leg("prepare_controls",setup)
    for i in reversed(range(8)):
        A,B = a[2*i:],b[2*i:]
        c,e = A[2:],B[2:]
        if i < 7:
            leg("restore_e"+str(i),xform,e,q[i],c,True,i)
            rest = [j for j in range(i+1,8) if j not in streamed]
            leg("cross"+str(i),cross,c,q[i],h,i,rest,False)
            old_q[i] = leg("post_q"+str(i),visit,"q"+str(i),c,q[i],i,"post")
            basis(s,B,"chart",i,True)
            leg("restore_c"+str(i),xform,c,r[i],B,True,i)
        if i == 0 or i in streamed:
            leg("column"+str(i),stream,i,r,q,h,gamma,H,masks,broken=="shift")
        old_r[i] = leg("post_r"+str(i),source_post,r[i],B,h[i],i,i==0 or i in streamed)
        basis(s,A,"chart",i,True)
    assert not s.deferred
    def border0(s):
        for aa,bb in zip(a,b):
            s.product(aa,gamma,bb)
        s.product(gamma,t0,H)
        s.product(gamma,t1,t0)
        return mul2(s,a[-1],gamma)
    old_gamma = leg("border",border0)
    for j in range(1,8):
        if j not in streamed:
            leg("jet"+str(j),terminal,a,b+[gamma],h[j],H,j,masks,False,False)
    assert s.live == 865 and s.get(spectators) == [start[i] for i in spectators]
    assert len(masks) == 16
    pending = s.open
    if broken == "shift":
        diff = 0
        for v,u in zip(s.v[:852],P.pack_planes(expect)):
            diff |= v ^ u
        return diff.bit_count()
    digest_phase = s.probe(w,expect)
    for j in reversed(range(8)):
        if broken == "mask" and j == 1:
            masks[j,1][0] ^= s.one
        leg("back_jet"+str(j),terminal,a,b+[gamma],h[j],H,j,masks,True,j==0 or j in streamed)
    assert not masks
    def border1(s):
        unscale_gamma(s,a[-1],gamma,old_gamma)
        s.product(gamma,t1,t0)
        s.product(gamma,t0,H)
        for aa,bb in zip(a,b):
            s.product(aa,gamma,bb)
    leg("back_border",border1)
    for i in range(8):
        A,B = a[2*i:],b[2*i:]
        c,e = A[2:],B[2:]
        basis(s,A,"chart",i)
        leg("back_r"+str(i),reenter,r[i],B,h[i],i,old_r[i])
        if i < 7:
            leg("back_c"+str(i),xform,c,r[i],B,False,i)
            basis(s,B,"chart",i)
            leg("back_q"+str(i),visit,"q"+str(i),c,q[i],i,"entry",old_q[i])
            leg("back_cross"+str(i),cross,c,q[i],h,i,range(i+1,8),True)
            leg("back_e"+str(i),xform,e,q[i],c,False,i)
    def finish(s):
        for i in reversed(range(8)):
            A,B = a[2*i:],b[2*i:]
            if i < 7:
                xform(s,B[2:],q[i],A[2:],True,i)
                visit(s,"q"+str(i),A[2:],q[i],i,"end")
                basis(s,B,"chart",i,True)
                xform(s,A[2:],r[i],B,True,i)
            visit(s,"r"+str(i),B,r[i],i,"end")
            basis(s,A,"chart",i,True)
    leg("close_controls",finish)
    assert s.phase == digest_phase
    assert s.v == start and not s.deferred and not s.open
    assert s.peak == 889 and s.H*len(rows) == s.pairs
    assert sum(stages.values()) == s.T and sum(records.values()) == s.H
    forward = sum(stages.get(k,0) for k in ("column1","post_r1","jet1","cross0"))
    backward = sum(stages[k] for k in ("back_jet1","back_r1","back_cross0"))
    assert backward == 2825
    model_fwd = sum(stages.get(p+str(i),0) for i in range(8)
                    for p in (("column","post_r","jet","cross") if i else ("cross",)))
    model_rev = sum(stages.get(p+str(i),0) for i in range(8)
                    for p in (("back_r","back_jet","back_cross") if i else ("back_cross",)))
    assert model_rev == 16169
    if tuple(streamed) in [(),(1,)]:
        assert forward == (2233 if streamed else 2326)
    return dict(T=stages,T_total_test_only=s.T,matched_forward=forward,
                matched_return=backward,matched_pair=forward+backward,
                model_pair=model_fwd+model_rev,model_fwd=model_fwd,model_rev=model_rev,
                peak_Q=s.peak,spectators=len(spectators),HMR=records,open_probe=pending,
                HMR_checks_per_input=s.H,open_end=s.open)

def replay():
    raw = np.load(TAPE,mmap_mode="r",allow_pickle=False)
    assert raw.shape == (103078,141) and raw.dtype == np.uint16
    inp = np.empty((len(raw),71),dtype="<u2")
    out = np.empty_like(inp)
    filled = 0
    groups = {}
    refs = read(PENCIL.with_name("receipt.json"))["VERIFIED"]["groups"]
    for label,lo,hi in (("weighted",0,102400),("historical",102400,102414),("directed",102414,103078)):
        stats = Counter()
        before = Counter()
        begin = filled
        dig = {x:hashlib.sha256() for x in ("moments","D","N","K76")}
        for offset in range(lo,hi,2048):
            m = raw[offset:min(offset+2048,hi),:70].T.astype(Z.Z)
            reasons,d,n,_,_ = P.run_76_batch(m)
            before.update(x for x in reasons if x)
            use = np.flatnonzero([not x for x in reasons])
            dig["moments"].update(m.T.astype("<u2").tobytes())
            if not len(use):
                continue
            d,n = d[:,use],n[:,use]
            dig["D"].update(d.T.astype("<u2").tobytes())
            dig["N"].update(n.T.astype("<u2").tobytes())
            ok, xx, yy, k = witness(d,n,stats)
            if not len(ok):
                continue
            inp[filled:filled+len(ok)] = xx
            out[filled:filled+len(ok)] = yy
            filled += len(ok)
            dig["K76"].update(k.tobytes())
            if offset % 20480 == 0:
                print("WORDS",label,offset,filled,flush=True)
        hashes = {x:v.hexdigest() for x,v in dig.items()}
        assert hashes == refs[label]["digest_u16le_by_row"]
        fail = {k:v for k,v in stats.items() if k.startswith("s3_") and v}
        assert hi-lo == sum(before.values())+sum(fail.values())+filled-begin
        groups[label] = dict(input=hi-lo,pre_S3=dict(before),S3_reject=fail,
                    admitted=filled-begin,digest_u16le=hashes,
                    degree_and_quotient={k:v for k,v in stats.items() if k.startswith("zero_")},
                    omitted_change_of_place=stats["wrong_place_detected"])
        print("WORDS",label,filled-begin,dict(before),fail,stats["zero_lc_any_admitted"],flush=True)
    return inp[:filled],out[:filled],groups


def controls(x,y):
    # First 47 weighted and all historical / directed survivors for local
    # mutation tests. The main runs do not branch on the dataset or lane.
    xx,yy = [np.vstack([v[:47],v[-604:]]) for v in (x,y)]
    nbad = fixture(xx,yy,(1,),"shift")
    assert nbad
    try:
        fixture(xx,yy,(1,),"mask")
    except AssertionError as exc:
        assert exc.args[0][0] == "back_jet1"
        msg = list(exc.args[0])
    else:
        raise AssertionError("altered sign unexpectedly passed")
    return dict(rows=len(xx),wrong_theta_order_changed_outputs=nbad,
                altered_mask_failure=msg)


def count_paths():
    """Enumerate the complete streamed-site choice including all returns."""
    def row(k):
        return 0 if not k else 99+min(99*k,42*(2*k+1))
    with LEVELS.open(encoding="utf-8-sig",newline="") as f:
        costs = [int(x["cross_one_way"]) for x in csv.DictReader(f)]
    assert costs == [2*row(7-i) for i in range(8)]
    base = read(INTAKE)["VERIFIED"]["S3_static"]
    cv,ret = base["converter"],base["converter_return"]
    assert sum(cv.values()) == 41921 and sum(ret.values()) == 47038
    assert cv["direct_cross"]==ret["direct_cross"]==sum(costs)==6600
    assert cv["upper"] == 7*571 and cv["hermite_after_jets"] == 7*297
    assert cv["source_ratio_retire"] == 9*99 and cv["cell0"] == 366
    assert ret["hermite_after_jets"] == 8*810 and ret["upper"] == 8*557
    back = 6600+7*(557+810)
    ref = 6600+7*(571+297)
    table = []
    for mask in range(128):
        stream = tuple(j for j in range(1,8) if mask>>(j-1)&1)
        left = [sum(k not in stream for k in range(i+1,8)) for i in range(8)]
        total = 2*sum(map(row,left))
        total += (7-len(stream))*(571+297)
        total += sum(99+366+j*(2*99+126+154) for j in stream)
        table.append(dict(sites=list(stream),left=left,forward=total,inverse=back,
                          both=total+back,static_delta=total-ref))
    table.sort(key=lambda t:(t["static_delta"],t["sites"]))
    assert table[0]["sites"] == [1] and table[0]["static_delta"] == -93
    return dict(model="Each selected site is streamed through all outer levels on the forward leg. Ordinary cells on others. Every inverse uses the full root cross and all sites. Includes sites 1..7 and every cross; common root cell and other costs held fixed.",
                subsets=len(table),best=table[0],next=table[1:4],
                strictly_better=sum(t["static_delta"]<0 for t in table),
                one_column_per_level=[t for t in table if len(t["sites"])==1],
                through_3=next(t for t in table if t["sites"]==[1,2,3]),
                all=next(t for t in table if len(t['sites'])==7),worst=table[-1],original=ref+back)


def rank_certificate():
    # Flatten the four bilinear coordinates against all six targets. The
    # odd update requires a fourth coordinate not present in the two
    # ordinary reductions. Perturbing theta order removes exactly that row.
    ranks = Counter()
    for j in range(1,8):
        for i in range(j):
            cols = [1<<(12*k) for k in range(4)]
            def rk(side,damaged):
                return Z.rank(np.array([injection(w,j,i,side,damaged) for w in cols]))
            assert (rk(1,False),rk(0,False),rk(1,True)) == (4,3,3)
            ranks["rank4_odd_rank3_even_rank3_damaged"] += 1
            for side in (0,1):
                inject_terms(j,i,side)
    return dict(ranks)


def main():
    x,y,groups = replay()
    assert len(x)==103004
    print("GATE lanes",len(x),flush=True)
    ranks = rank_certificate()
    new = fixture(x,y,(1,))
    print("GATE new",new["matched_pair"],new["open_probe"],new["peak_Q"],flush=True)
    old = fixture(x,y,())
    print("GATE old",old["matched_pair"],old["open_probe"],old["peak_Q"],flush=True)
    paths = count_paths()
    assert paths["best"]["both"] == new["model_pair"]
    assert paths["original"] == old["model_pair"]
    additional = {}
    for key,selection in (("through_3",(1,2,3)), ("all",tuple(range(1,8)))):
        rec = fixture(x,y,selection)
        assert rec["model_pair"] == paths[key]["both"]
        assert rec["T_total_test_only"]-old["T_total_test_only"] == paths[key]["static_delta"]
        for k0 in ("matched_forward","matched_return","matched_pair"):
            del rec[k0]
        additional[key] = rec
        print("GATE",key,rec["model_pair"],rec["open_probe"],rec["peak_Q"],flush=True)
    tests = controls(x,y)
    print("MUTATIONS",tests,flush=True)
    delta_local = new["matched_pair"]-old["matched_pair"]
    assert delta_local == new["T_total_test_only"]-old["T_total_test_only"] == -93
    print("PRICE",paths["best"],paths["through_3"],paths["all"],flush=True)
    print("HMR",old["HMR_checks_per_input"],new["HMR_checks_per_input"],flush=True)
    print("CONTROLS",{k:v['omitted_change_of_place'] for k,v in groups.items()},flush=True)
    common = dict(build=False,net_saving=None,official_run=False)
    sources = [BRIDGE,PENCIL,PENCIL.with_name("receipt.json"),INTAKE,LEVELS,
               SRC/"polarized_gf16_kernels.py", SRC/"jet_macros.py", SRC/"phase_lift.py",
               SRC/"neon_kernels.py", SRC/"fused_cell.py", SRC/"r2_early.py", SRC/"stack/code/npclose.py",
               OUTER/"held_mask_timing.py",OUTER/"held_phase_splice.py", OUTER/"held_pencil.py",
               BLOCK/"emit_finish_member.py",BLOCK/"emit_fusion.py",BLOCK/"emit_pairwalk.py"]
    sha_map = {str(f.relative_to(LAB).as_posix()):sha(f) for f in sources}
    V = dict(scope="Apache-2.0. Fixed public Google Quantum VQCC RS[4095,4025,71]. Original moments, #76 word port and a closed local pair of bit-plane gate tests. No emitted file, Chien or whole-circuit execution.",
             places=list(D),R=R,digest_reference=sha(BASE),source_sha256=sha_map,
             program_sha256=sha(HERE/"check.py"),groups=groups,
             full_port_cases=len(x),gates_original=old,gates_streamed=new,
             larger_gate_tests=additional,projection_ranks=ranks,
             sign_sample_pairs={k:len(x)*v["HMR_checks_per_input"] for k,v in dict(old=old,new=new,**additional).items()},
             mutation=tests,word_stream_subsets=[[1],[1,2,3],list(range(1,8))],
             front_u16le=hashlib.sha256(x.tobytes()).hexdigest(),
             scan_chart_u16le=hashlib.sha256(y.tobytes()).hexdigest(),
             equation="D' K = P0^2 N (mod D); K converted back to N with the unchanged full reverse cross.",
             binary_basis_checks=dict(odd_transfer=28*576,even_transfer=28*576,outer=576),
             pencil_field_basis_checks={"7_sites":16*14,"6_sites":16*12},
             reference_static_pair=5151,changed_static_pair=5058,local_static_delta=delta_local,
             peak_note="No additional projection storage. Two sequential 24-wire scratch blocks per column, never concurrent.",
             error_counts=dict(probe_words=0,local_reverse=0,mask_coefficients=0,polynomial_oracle=0),
             placed_subsets_checked=paths["subsets"],admitted_total=len(x),
             zero_lc_any_admitted=sum(g["degree_and_quotient"]["zero_lc_any_admitted"] for g in groups.values()),
             boundaries="All h post-centre, tau and H. D in (A0,B0,gamma). The harness obtains r0..7, q0..6 and closes all their masks. The common q7 history is omitted after restoration, immediately before consumption of r7. The 71-word probe stores exact D and K up to public invertible basis changes. Preparation, test closure and other unmodified calls are outside the comparison.")
    J = dict(**common,all_subsets=paths,S3_static_if_directly_substituted=88959+delta_local,
             charged_delta=None,score=None,scope="Only a static substitution assuming no overlap. Requalification and any change to conditional charge are unmeasured.")
    hand = dict(**common,name="max_inplace",weighted=groups["weighted"]["admitted"],
                tested=len(x),peak_Q_local=new["peak_Q"],local_pair_old=5151,local_pair_new=5058,
                local_delta_static_T=-93,changed_forward_T=2233,changed_return_T=2825,
                change_in_pending_bits_at_probe=new["open_probe"]-old["open_probe"],
                extended_local_pairs={k:v["model_pair"] for k,v in dict(old=old,best=new,**additional).items()},
                static_forward_root_cross_6=1290,static_reverse_root_cross_7=1458,
                instances_gate_tested_per_layout=len(x),HMR_open_end=0,
                subsets_better=paths["strictly_better"],gate_checks="Matched forward, exact K chart, local probe and fully closed bit-plane reverse with 13 spectators.",
                implementation="Stream S1=B1*eta from before source_to_payloads through m0 directly to final cell 1, adding a correction to h0. Keep six sites on the forward root pencil, unchanged seven on return. Use fused0 mask convention at cell 1 and at reentry 1. No source copy or second dirty-data traversal.",
                cost_limit="Static local only. Neither S3 integration nor score qualification performed.")
    for name,obj in (("receipt.json",dict(VERIFIED=V,PROJECTED=J)),("handoff.json",hand)):
        p = HERE/name
        p.write_text(json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+"\n", encoding="utf-8")
        print(name,sha(p),flush=True)


if __name__ == "__main__":
    main()

