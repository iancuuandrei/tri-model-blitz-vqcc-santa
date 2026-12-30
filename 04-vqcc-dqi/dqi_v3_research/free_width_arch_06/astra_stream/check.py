# SPDX-License-Identifier: Apache-2.0
"""Finite-field information bound for an online stream of DQI offsets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import six as j

from math import comb
from hashlib import sha256
import json
np = j.np
q = 4096
HERE = Path(__file__).resolve().parent
W = comb(q-1,35)*(q-1)**35
# For each 35-set of nonzero nodes, vanishing of one of the first
# 34 leading Hankel determinants excludes at most i/(q-1) of weights.
GOOD = W * (q-1-sum(range(1,35))) // (q-1)


def ceiling(a,b):
    return (a+b-1)//b


def lower_bits(num,den):
    return (ceiling(num,den)-1).bit_length()


def legal_prefix(n):
    # Ordered-pair energy upper bound for the length-n moment map.
    # Shared supports with union smaller than n can only give the diagonal.
    # Choose n independent columns; the remaining weights are nonzero.
    return ceiling(GOOD**2*(q-1)**n, W*(q-1)**n+W**2)


def capacity(m,end):
    """Integer counting, no independent fictitious past/future trials."""
    assert 5<=m<end<=35 and m%2==end%2==1
    L = 2*(end-m)
    d = (m*m+1)//2
    P = q**(2*m)
    # P prefixes u, one diagonal partner, q^L possible continuations.
    energy = P*q**L
    # w = ord(A+A'), t = ord(B+B'). Same four low coefficients.
    # Case w < t+2. If the second rows agree, t may be infinite.
    for w in range(2,m+1):
        agree = w+max(2,w-1)
        partners = d*q**(2*m-agree)
        roots = min(q**L, 2*q**(2*w))
        energy += P*partners*roots
    # Case w >= t+2. Includes identical first rows, t is finite.
    for t in range(2,m):
        partners = d*q**(2*m-2*t-2)
        roots = min(q**L, 2*q**((L+t+2)//2))
        energy += P*partners*roots
    N = legal_prefix(2*end)
    # Collision lower bound on distinct (jets, future f, raw block),
    # quotient by the at most q^(4+L) distinct free transcripts.
    num,den = N*N, energy*q**(4+L)
    bits = lower_bits(num,den)
    assert (1<<bits)*den >= num
    assert not bits or (1<<(bits-1))*den < num
    return bits, energy, N


def frozen(m,end):
    # A summary of the old prefix only; now the decoder may inspect
    # ALL the raw T together. It generates f in time order, without
    # an independent future f oracle or extra information from rows.
    h = end-m
    L = 2*h
    threshold = q**L//2 + q**(L-1)
    many = max(0,ceiling(legal_prefix(2*end)-q**(2*m)*threshold,q**L-threshold))
    # Rank of alpha (B/A) + beta mod z^(h-2), using nonsingular
    # reversed-continuant Hankel minors; d=m-h.
    nullity = max(0,2*m+3-3*h)
    bits = lower_bits(many,q**(4+nullity)) if many else 0
    return bits, many, nullity


def frozen_bounds():
    tab = {}
    stamp = sha256()
    for m in range(5,35,2):
        for end in range(m+2,36,2):
            b,many,k = frozen(m,end)
            tab[m,end] = b
            stamp.update(f'{m},{end},{many},{k},{b}\n'.encode('ascii'))
    def info(a,b):
        n = tab[a,b]
        return dict(start=a,end=b,joins=(b-a)//2,bits=n,words=ceiling(n,12))
    assert {tab[m,m+4] for m in range(5,26,2)}=={59}
    assert tab[17,29]==347
    top = max(tab,key=tab.get)
    return dict(bits_by_start_then_increasing_end={str(a):[tab[a,b] for b in range(a+2,36,2)]
                                                    for a in range(5,35,2)},
                sha256_exact_counts=stamp.hexdigest(),strongest=info(*top),
                selected=[info(*ab) for ab in [(5,9),(7,11),(7,13),(11,29),(15,27),(17,29),(25,29)]],
                scope='Rezumat al trecutului fixat înainte de T, apoi tot blocul brut disponibil. '
                      'Multiplicatorii se formează cronologic. Fără alte citiri ale trecutului.')


def interval_bounds():
    tab = {}
    stamp = sha256()
    for m in range(5,35,2):
        for end in range(m+2,36,2):
            b,C,N = capacity(m,end)
            tab[m,end] = b
            stamp.update(f'{m},{end},{N},{C},{b}\n'.encode('ascii'))
    def info(a,b):
        n = tab[a,b]
        return dict(start=a,end=b,joins=(b-a)//2,bits=n,words=ceiling(n,12),
                    extra_bits=max(0,n-24),extra_words=max(0,ceiling(n,12)-2))
    def packing(key):
        # Max sum of proven lower bounds on disjoint windows. This
        # concerns a fixed schedule of reads, not a sum of per-input maxima.
        dp = {7:(0,[])}
        for e in range(9,36,2):
            best,path = dp[e-2]
            for a in range(7,e,2):
                k,old = dp[a]
                inc = info(a,e)[key]
                if k+inc>best:
                    best,path = k+inc,old+[info(a,e)]
            dp[e] = best,path
        return dict(at_least=dp[35][0],windows=dp[35][1])
    top = max(tab,key=tab.get)
    return dict(field_size=q,weight_35_patterns=str(W),good_patterns_at_least=str(GOOD),
                prefix_58_lower=str(legal_prefix(58)),bounds_count=len(tab),
                sha256_exact_counts=stamp.hexdigest(),
                bits_by_start_then_increasing_end={str(a):[tab[a,b] for b in range(a+2,36,2)]
                                                   for a in range(5,35,2)},
                two_join_windows=[info(m,m+4) for m in range(5,33,2)],
                selected=[info(*ab) for ab in [(5,7),(7,9),(7,11),(7,17),(9,17),(11,29),(17,29),(7,35)]],
                strongest=info(*top),fixed_schedule_extra_history_bits=packing('extra_bits'),
                fixed_schedule_extra_history_words=packing('extra_words'))


def step(a,b,f):
    out = j.blank(len(a)+1,a.shape[-1])
    out[:-1] = j.mul(a,f[0])
    out[1:] ^= j.mul(a,f[1])
    if len(b):
        out[2:] ^= b
    return out


def jet(a,f):
    return np.stack((j.mul(a[0],f[0]), j.mul(a[1],f[0])^j.mul(a[0],f[1])))


def low_pair(next0,f):
    assert np.all(next0)
    return j.mul(f,j.sq(j.I[next0]))


def ab_low(a,b):
    return np.stack((j.mul(a[0],b[0]),j.mul(a[1],b[0])^j.mul(a[0],b[1])))


def known_headers(a,b,f,g):
    # The decoder of the counting proof gets four coefficients and
    # two multipliers per join for free. No old moments enter here.
    c = jet(a,f)
    d = jet(c,g)
    lo = low_pair(c[0],f)
    nxt = low_pair(d[0],g)
    hi = nxt ^ j.mul(lo,j.sq(j.mul(c[1],j.I[c[0]])))
    h = np.vstack((lo,hi))
    x = h.copy()
    x[2:] ^= j.mul(ab_low(a,b),j.sq(x[0]))
    return x,h,d,c


def reference_delta(S,m,a):
    # Oracle check only. This direct projection needs the consumed
    # prefix and is NOT an implementation on the live wires.
    a2 = j.sq(a)
    out = j.blank(4,S.shape[-1])
    for k in (0,1):
        old = S[k:2*m:2][::-1]
        out[k] = np.bitwise_xor.reduce(j.mul(a2[1:],old),axis=0)
        if m>1:
            out[k+2] = np.bitwise_xor.reduce(j.mul(a2[2:],old[:-1]),axis=0)
    out[:2] = j.mul(out[:2],j.I[a2[0]])
    out[2:] ^= j.mul(out[:2],a2[1])
    out[2:] = j.mul(out[2:],j.I[a2[0]])
    return out


def test_headers():
    counts = {m:[0,0,0] for m in j.SITES}
    stamp = sha256()
    cases = 0
    for pos,v in j.batches6():
        level,S,f = v['level'],v['S'],v['f']
        n = len(level)
        assert pos==cases
        cases += n
        a = j.blank(1,n)
        a[0] = 1
        b = a[:0]
        for m in range(1,34):
            a,b = step(a,b,f[m-1]),a
            if m%2==0:
                continue
            active = level>=m
            nr = int(active.sum())
            counts[m][0] += nr
            counts[m][1] += n-nr
            if not nr:
                continue
            sa,aa,bb = S[:,active],a[:,active],b[:,active]
            x,h,_ = j.head6(sa,m,aa,bb)
            old = S[2*m:2*m+4].copy()
            delta = reference_delta(sa,m,aa)
            j.eq(old[:,active]^delta,x)
            # Word shear and its inverse, including occupied inactive lanes.
            physical = old.copy()
            physical[:,active] ^= delta
            lowb = bb[:2] if m>1 else np.vstack((bb,j.blank(1,nr)))
            corr = j.mul(ab_low(aa[:2],lowb),j.sq(physical[0,active]))
            physical[2:,active] ^= corr
            j.eq(physical[:,active],h)
            j.eq(physical[:,~active],old[:,~active])
            stamp.update(j.canonical_bytes(physical))
            physical[2:,active] ^= corr
            physical[:,active] ^= delta
            j.eq(physical,old)
            ok = level[active]>=m+2
            counts[m][2] += int(ok.sum())
            if not ok.any():
                continue
            p = f[m][:,active][:,ok]
            r = f[m+1][:,active][:,ok]
            # Replay of a completed join in the information decoder.
            xx,hh,d,c = known_headers(aa[:2,ok],lowb[:,ok],p,r)
            j.eq(xx,x[:,ok])
            j.eq(hh,h[:,ok])
            j.eq(xx^delta[:,ok],old[:,active][:,ok])
            nexta = step(aa[:,ok],bb[:,ok],p)
            j.eq(c,nexta[:2])
            j.eq(d,step(nexta,aa[:,ok],r)[:2])
    assert cases==103078
    return dict(cases=cases,cohorts=[102400,14,664],columns=['active','off','two_regular_rows'],
                by_m=counts,totals=[sum(c[k] for c in counts.values()) for k in range(3)],
                sha256_H_with_bypass=stamp.hexdigest(),disagreements=0)


def reversed_rows(f):
    return j.rows6(dict(level=f[0,0],f=f[::-1]),len(f))


def quotient(y,p,n):
    buf = j.blank(n,y.shape[-1])
    buf[:len(y)] = y[:n]
    return j.ag.solve(buf,p,n)


def block_trial(v,m,end):
    # Validation only, using the reference multiplier tape.  Compare the
    # displacement identity against raw T over several consecutive joins.
    take = v['level']>=end
    w = j.subset(v,take)
    n = len(w['level'])
    if not n:
        return 0,None
    L = 2*(end-m)
    A,B = j.rows6(w,m)
    A2,V = reversed_rows(w['f'][:m])
    j.eq(A,A2)
    F,U = reversed_rows(w['f'][m:end])
    D,_ = j.rows6(w,end)
    j.eq(D,j.prod(A,F)^j.sh(j.prod(B,U),2))
    # G=U/F. Then G/[A(A+z^2 B G)] = U/(A D).
    base = quotient(V,A,2*end)
    j.eq(base[:2*m],w['S'][:2*m])
    T = base[2*m:] ^ quotient(U,j.prod(A,D),L)
    j.eq(T,w['S'][2*m:2*end])
    return n,T


def test_blocks():
    windows = [(7,17),(11,29),(17,29),(29,35)]
    cnt = {f'{a}-{b}':0 for a,b in windows}
    stamp = sha256()
    for _,v in j.batches6():
        for m,end in windows:
            n,t = block_trial(v,m,end)
            cnt[f'{m}-{end}'] += n
            if n:
                stamp.update(j.canonical_bytes(t))
    return dict(regular_by_window=cnt,overlapping=True,sha256_raw_blocks=stamp.hexdigest(),
                disagreements=0)


def test_determinants():
    # Reverse-continuant Hankel normalization on real trajectories.
    # No enumeration of alternative coefficient tuples or synthetic inputs.
    selected = None
    for _,v in j.batches6():
        take = np.flatnonzero(v['level']>=29)
        if len(take)>=64:
            selected = j.subset(v,take[:64])
            break
    assert selected is not None
    checks = 0
    stamp = sha256()
    for m in range(5,30,2):
        A,B = j.rows6(selected,m)
        seq = quotient(B,A,2*m-1)
        k = np.arange(m)
        mat = seq[k[:,None]+k[None,:]].copy()
        delta = np.ones(64,dtype=A.dtype)
        odd,even = delta.copy(),delta.copy()
        d0 = delta.copy()
        for i in range(m):
            h = mat[i,i].copy()
            assert h.all()
            newd = j.mul(d0,selected['f'][m-i-1,0])
            j.eq(j.mul(h,j.mul(d0,newd)),np.ones_like(h))
            d0 = newd
            delta = j.mul(delta,h)
            if i+1<m:
                if (i+1)%2:
                    odd = j.mul(odd,delta)
                else:
                    even = j.mul(even,delta)
                u = mat[i,i+1:]
                mat[i+1:,i+1:] ^= j.mul(u[:,None],j.mul(j.I[h],u[None,:]))
            checks += len(h)
        j.eq(d0,A[0])
        j.eq(j.mul(j.mul(A[0],delta),j.sq(odd)),j.sq(even))
        stamp.update(j.canonical_bytes(delta[None,:]))
    return dict(regular_samples=64,odd_m=[5,29],pivots=checks,normalizations=13*64,
                sha256_final_determinants=stamp.hexdigest(),disagreements=0)


def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',
                           encoding='utf-8')


def main():
    frozen_tab = frozen_bounds()
    print('Frozen',frozen_tab['strongest'],flush=True)
    bounds = interval_bounds()
    print('Bound',bounds['strongest'],bounds['fixed_schedule_extra_history_bits'],flush=True)
    det = test_determinants()
    print('Hankel',det,flush=True)
    hdr = test_headers()
    print('Headers',hdr['totals'],flush=True)
    blocks = test_blocks()
    print('Blocks',blocks,flush=True)
    scope = ('Transport online cu patru coeficienți inițiali gratuiți. Limita cu acces succesiv acordă '
             'toți multiplicatorii blocului. Rezumatul fix permite citirea întregului bloc brut.')
    missing = ['Calculul cu acces liber la ambii numitori și costul regenerării coeficienților.',
               'Circuit reversibil, semne HMR, fază, lățime, preț T, controlul salturilor și integrarea.']
    v = dict(scope=scope,word_headers=hdr,displacements=blocks,normalization=det,finite_field_bound=bounds,frozen_summary=frozen_tab)
    p = dict(build=False,net_saving=None,complete_Q=None,gate_T=None,new_score=None,
             scope='Biții necesari nu sunt porți T. Nu se înlocuiește nicio poziție din registrul existent.',
             missing=missing)
    hand = dict(track='astra_stream',scope=scope,
                verified=dict(header_totals=hdr['totals'],raw_blocks=blocks['regular_by_window'],
                              strongest=bounds['strongest'],two_joins_from_7=bounds['selected'][2],
                              frozen_all_T=frozen_tab['strongest'],frozen_two_joins=frozen_tab['selected'][1],
                              extra_bits_fixed=bounds['fixed_schedule_extra_history_bits']['at_least'],
                              extra_words_fixed=bounds['fixed_schedule_extra_history_words']['at_least']),
                projected=p,missing=missing,build=False,net_saving=None)
    save('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    save('handoff.json',hand)


if __name__=='__main__':
    main()
