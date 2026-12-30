# SPDX-License-Identifier: Apache-2.0
"""Astra, DQI v3. Algebra only. Run python -I -B cut.py from this directory.
Read-only imports from #76's Apache-2.0 word model. No circuit or verifier.
"""
import csv
import random
import sys
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'source76'
RUNS = SRC / 'stack/fixed_input/runs'
sys.path[:0] = [str(SRC), str(RUNS / '20261118T033800Z-dqi-block-source')]
from compact_finish import M, places, packed, project, mul, add, scale, pad, factors
from finish_fusion import square

p = 4096
ms = places[:8]
def flat(u, v=()):
    """u(t^2)+t v(t^2), no coefficient squaring."""
    z = [0]*(2*max(len(u),len(v)))
    z[::2], z[1::2] = pad(u,len(z)//2), pad(v,len(z)//2)
    return M.trim(z)

def forward(frames, leaf, H, gamma, drop=False):
    a, b = [1], [gamma,1]
    z = scale(flat(factors(0,8)), H)
    for i, (_,_,r,q,_,_,m,h) in enumerate(frames):
        g = add(a, mul(b,flat(r)))
        z = add(z,mul(g,mul(flat(factors(i+1,8)),flat(*h))))
        b = add(mul(b,flat(m.poly)),mul(g,flat(q)) if not(drop and i==0) else [])
        a = mul(g,flat(m.poly))
    c,e = frames[-1][4:6]
    loc = add(mul(b,flat(c)),mul(a,flat(e)))
    return loc,add(z,mul(b,leaf))

def check(D, Y, H, gamma, A, B):
    frames, leaf = project(A,B,Y)
    loc,z = forward(frames,leaf,H,gamma)
    K = packed(frames,leaf,H,gamma)
    assert [M.mul(x,x) for x in loc] == D
    assert [M.mul(x,x) for x in z] == K
    N = add(square(add(Y[0],scale(A,H))),[0]+square(Y[1]))
    assert not M.trim(M.pmod(add(mul(square(A),K),mul(square(factors(0,8)),N)), D))
    assert len(z)<=35
    return forward(frames,leaf,H,gamma,True)[1] != z

def weighted(n):
    weights = ROOT.parents[2]/'00-alphaevolve-arena/council_dqi_v2/scripts_astra/measurements/weights.csv'
    with weights.open(encoding='utf-8-sig') as f:
        w = [float(row['weight_squared']) for row in csv.DictReader(f)]
    assert len(w)==36 and abs(sum(w)-1)<1e-12
    # Chair review. The old physical_locators.dat predates the #76 order.
    # Rebuild the regular padding from that order, including both terminal families.
    import json
    from chart63 import kap
    order=json.loads((ROOT.parent/'dqi_astra76_grandfusion_q889/RESULTS.json').read_text())['extract_order']
    def pad76(k):
        if k==35:return [1]
        z=[0,1] if k%2==0 else [M.inv(2048),M.inv(2048),1]
        for j in range((k+1)//2,17):
            z=mul(z,[kap(order[j]),1,1])
        assert len(z)==36-k
        return z
    rows={k:(w[k],pad76(k)) for k in range(18,36)}
    rng = random.Random(760317)
    ok = neg = low = sing = 0
    for _ in range(n):
        k = rng.choices(range(36), weights=w)[0]
        if k not in rows:
            low += 1
            continue
        D = scale(rows[k][1],rng.randrange(1,p))
        for x in rng.sample(range(1,p),k):
            D = mul(D,[x,1])
        A = [M.sqrt(x) for x in D[1::2]]
        V = [M.sqrt(x) for x in D[::2]]
        gamma = M.div(V[-1],A[-1])
        B = add(V,scale(A,gamma))
        Y = [[rng.randrange(p) for _ in range(17)] for _ in range(2)]
        if any(m.reduce(D)==(0,0) for m in ms):
            sing += 1
            continue
        try:
            neg += check(D,Y,rng.randrange(p),gamma,A,B)
            ok += 1
        except ZeroDivisionError:
            sing += 1
    print('weighted locator attempts, regular, drop detected, no pad, singular:',n,ok,neg,low,sing)
    assert ok>0 and neg==ok

def rank(cols):
    pivots = {}
    for c in cols:
        c = M.trim(c)
        while c:
            j = len(c)-1
            if j not in pivots:
                pivots[j] = scale(c,M.inv(c[-1]))
                break
            c = add(c,scale(pivots[j],c[-1]))
    return len(pivots)

R = list(factors(1,8))
m = flat(ms[0].poly)
def image(L, q):
    # Independent columns. S_i of degree <14, T_i = L S_i mod R + tau_i R.
    g = add([q],[0]+m)
    for j in range(30):
        s, t = [], R
        if j<28:
            s = [0]*(j//2)+[1]
            t = M.pmod(mul(s,L),R)
        u = add(mul(m,flat(s)),mul(g,flat(t)))
        yield [0]*(j%2) + u

def rank_check():
    # Keep one regular child fixed, produce actual regular lifts sharing each subset.
    rng = random.Random(7615)
    E = [rng.randrange(p) for i in range(15)]
    C = [rng.randrange(p) for i in range(15)] + [1]
    assert all(any(j.reduce(E)) for j in ms[1:])
    # CRT using source76's public basis, no field inversion of a polynomial.
    from compact_finish import interp
    def charts(C):
        L = interp(1,8,[j.quotient(j.reduce(C),j.reduce(E)) for j in ms[1:]])
        for q in (1,2):
            A,B = mul(ms[0].poly,C),add(mul(ms[0].poly,E),scale(C,q))
            D = add([0]+square(A),square(B))
            assert all(any(j.reduce(D)) for j in ms)
            Y = [mul(ms[0].poly,[rng.randrange(p) for _ in range(15)]) for _ in range(2)]
            assert check(D,Y,0,0,A,B)
            ff,_ = project(A,B,Y)
            assert ff[0][2:6]==([0,0],[q,0],C,E) and not any(map(any,ff[0][-1]))
        return L
    L = charts(C)
    v = list(image(L,1))
    by_d = {}
    for d in range(8):
        for same in combinations(ms[1:],d):
            step = [1]
            for j in same:
                step = mul(step,j.poly)
            L2 = charts(add(C,step))
            assert [j for j in ms[1:] if j.reduce(L)==j.reduce(L2)] == list(same)
            b = list(image(L2,1))
            dim = rank(v+b)
            assert rank(b)==30 and dim==35-max(0,4*d-23)
            by_d.setdefault(d,[]).append(dim)
    print('directed charts x2 contexts:',2*(1+sum(map(len,by_d.values()))))
    print('shared places, subset count, joint rank:',[(k,len(v),v[0]) for k,v in by_d.items()])
    count = p**14-2*p**13-36*p**12
    excess = 7*(p*p-1)*(p-1)+p**5-1
    assert count>excess  # fixed-context Cauchy-Schwarz bound
    assert 2*count*p**30 * (p**4)**7 > p**44 * (p**4+p*p-1)**7
    print('bits required fixed / independent:',35*12,44*12)

if __name__=='__main__':
    rank_check()
    weighted(256)

