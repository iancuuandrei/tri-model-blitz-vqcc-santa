# SPDX-License-Identifier: Apache-2.0
"""A cyclic terminal and two conditional certificates for the public DQI instance."""
from pathlib import Path
import sys
import hashlib
import json
from functools import lru_cache

lab = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(lab/'free_width_arch_09'/'chair'))
import dual35 as j
import numpy as np

N = 4096
P = N                           # the numerator has its own leaf
FULL = 2*N - 1
LOW = (1 << N) - 1
LIMIT = 95000
WIDTH = 889
RATE = 42
GROUPS = (('historical', 14), ('directed', 664), ('weighted', 102400))
HERE = Path(__file__).resolve().parent


def blob(a):
    return np.ascontiguousarray(a, dtype='<u2').tobytes()


def sha(a):
    return hashlib.sha256(blob(a)).hexdigest()


def json_sha(obj):
    s = json.dumps(obj, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(s.encode('ascii')).hexdigest()


@lru_cache(None)
def support(s):
    """Bit i is set for a structurally available z^i, truncated modulo z^4096."""
    if s == 0:
        return 1
    v = s & -s
    a = support(s ^ v)
    bits = 0
    for i in range(35 if v == P else 36):
        delta = i * (1 if v == P else v)
        if delta >= N:
            break
        bits |= a << delta
    return bits & LOW


def cuts(s):
    # The largest leaf is attached to the left child to break swap symmetry.
    sub = s ^ (1 << (s.bit_length()-1))
    while sub:
        yield s ^ sub, sub
        sub = (sub-1) & s


def fee(s):
    return support(s).bit_count() if s.bit_count() > 1 else 0


REV = bytes(int(f'{x:08b}'[::-1],2) for x in range(256))


@lru_cache(None)
def reflected(s):
    return int.from_bytes(support(s).to_bytes(N//8,'little').translate(REV),'big')


def local_rank(a,b):
    # A linear combination of output slices with the *last* slice present
    # contains a nonsingular reversed triangular submatrix on the last pairs.
    z = support(a|b)
    pairs = (support(a) & (reflected(b) >> (N-z.bit_length()))).bit_count()
    assert pairs >= 1
    return z.bit_count()-1+pairs


def pricing():
    """Relaxation. Even unrelated F-only nodes may share a bill by leaf count."""
    roots = sorted((fee(a)+fee(b), a, b) for a,b in cuts(FULL))
    assert len(roots) == N-1
    # Search below this explicit bound. A witness attaining best ensures
    # that the minimum of the relaxation is exact even with cutoff pruning.
    best = 1400
    witness = None
    visits = 0

    def choose(todo, bill, total, tree):
        nonlocal best, witness, visits
        visits += 1
        if not todo:
            assert total < best
            best, witness = total, (tree, bill)
            return
        s, *tail = todo
        for a,b in cuts(s):
            nxt = list(bill)
            due = total
            more = tail.copy()
            # The output dimension was prepaid at the parent. Top it up
            # with the substitution bound as soon as its cut is known.
            if s != FULL:
                h = local_rank(a,b)
                if s & P:
                    due += h-fee(s)
                    nxt[0] += h-fee(s)
                else:
                    k = s.bit_count()
                    due += max(h-nxt[k],0)
                    nxt[k] = max(h,nxt[k])
            if due >= best:
                continue
            for u in (a,b):
                k = u.bit_count()
                if k == 1:
                    continue
                more.append(u)
                if u & P:
                    due += fee(u)
                    nxt[0] += fee(u)
                else:
                    due += max(fee(u)-nxt[k], 0)
                    nxt[k] = max(fee(u), nxt[k])
            if due < best:
                more.sort(key=int.bit_count, reverse=True)
                choose(more, nxt, due, tree+[[s,a,b]])

    choose([FULL], [0]*13, 0, [])
    assert witness and best*2*RATE >= LIMIT
    tree, bill = witness
    assert len(tree) == 12 and sum(bill) == best
    # Independent bottom-up recount of the winning relaxation.
    open_nodes = {FULL}
    charges = [0]*13
    for parent,a,b in tree:
        assert (a | b) == parent and (a & b) == 0
        open_nodes.remove(parent)
        open_nodes.update(u for u in (a,b) if u.bit_count()>1)
        if parent == FULL:
            continue
        i,jx = dense_indices(a),dense_indices(b)
        pair_counts = np.bincount((i[:,None]+jx).ravel(),minlength=N)[:N]
        reachable = np.flatnonzero(pair_counts)
        assert np.array_equal(reachable,dense_indices(parent))
        cost = int(len(reachable)-1+pair_counts[reachable[-1]])
        assert cost == local_rank(a,b)
        if parent & P:
            charges[0] += cost
        else:
            k = parent.bit_count()
            charges[k] = max(charges[k],cost)
    assert not open_nodes and charges == bill
    cheap = [(a ^ P,fee(a),fee(b)) for c,a,b in roots if c*RATE < LIMIT]
    doc = dict(split_count=len(roots), first_cut_min=roots[0][0],
               root_table_sha256=json_sha(roots),
               below_limit_after_root_only_symmetric=[a^P for c,a,b in roots if c*2*RATE < LIMIT],
               relaxation_min_products=best,
               if_two_equal_passes_T=best*2*RATE,
               visits=visits, arity_bills_p_total_then_F=bill,
               witness_parent_children=tree, one_pass_candidates=cheap)
    return doc


def power(x, n):
    y = np.ones_like(x)
    while n:
        if n & 1:
            y = j.mul(y, x)
        x = j.sq(x)
        n >>= 1
    return y


def primitive():
    t = np.arange(1,N,dtype=np.int32)
    ok = np.ones(N-1, bool)
    for r in (3,5,7,13):
        ok &= power(t, (N-1)//r) != 1
    return int(t[ok][0])


def field_tables():
    # Ordinary GF(2^12) arithmetic tables, small enough for batched checks.
    alpha = primitive()
    exp = np.empty(4*N+1, dtype=np.uint16)
    exp.fill(0)
    exp[0] = 1
    for i in range(12):
        h = 1 << i
        exp[h:2*h] = j.mul(exp[:h].astype(np.int32), power(np.int32(alpha),h))
    assert exp[N-1] == 1 and len(np.unique(exp[:N-1])) == N-1
    exp[N-1:2*(N-1)] = exp[:N-1]
    log = np.full(N, 2*N, np.int32)
    log[exp[:N-1]] = np.arange(N-1)
    assert np.array_equal(exp[log], np.arange(N))
    trace = np.zeros(N, np.int32)
    h = np.arange(N, dtype=np.int32)
    for _ in range(12):
        trace ^= h
        h = j.sq(h)
    assert np.array_equal(h, np.arange(N)) and trace.sum()==N//2 and trace.max()==1
    return alpha, log, exp, trace


def masks(exp):
    # l[n]=M[4095-n]. A dense witness for the simultaneous interface,
    # and a second independent, unstructured 4096-word test vector.
    geo = exp[:N].copy()
    spikes = {i: int(exp[191 + 13*k]) for k,i in enumerate(
        (91,233,419,608,777,940,1024,1255,1476,1633,1839,2049,2218,2380,
         2559,2711,2986,3075,3194,3372,3520,3733,3882,4064,4093))}
    for i,v in spikes.items():
        geo[i] ^= v
    raw = hashlib.shake_256(b'VQCC-DQI/max_scalar/arbitrary-4096/v1').digest(2*N)
    dense = np.frombuffer(raw, '<u2') & (N-1)
    assert np.count_nonzero(geo)==N and np.count_nonzero(dense)>4080
    return geo, spikes, dense


def dense_indices(s):
    return np.flatnonzero(np.unpackbits(
        np.frombuffer(support(s).to_bytes(N//8,'little'),np.uint8), bitorder='little'))


def split_coeff(f, p, s, log, exp):
    """Nonzero slots of p F^s or F^s. High dilations first, no interpolation."""
    u = P if s & P else 0
    r = p.copy() if u else np.ones((1, f.shape[1]),np.uint16)
    for i in range(11,-1,-1):
        bit = 1 << i
        if not (s & bit):
            continue
        old = dense_indices(u)
        u |= bit
        new = dense_indices(u)
        pos = np.full(N,-1,np.int32)
        pos[new] = np.arange(len(new))
        val = np.zeros((len(new),f.shape[1]),np.uint16)
        lr = log[r]
        terms = log[power(f.astype(np.int32),bit)]
        for k,w in enumerate(terms):
            delta = bit*k
            if delta >= N:
                break
            count = np.searchsorted(old, N-delta)
            dest = pos[old[:count]+delta]
            assert (dest>=0).all()
            val[dest] ^= exp[lr[:count]+w]
        r = val
    assert u == s
    return r


def project(u, v, coeff, exp, log, spikes):
    """Selected entries of H^t A (swap arguments for H B), no dense matrix."""
    i, jx = dense_indices(u), dense_indices(v)
    # Select at most 88 active projections. The particular subset need only
    # witness a lower bound. Omitted projections can never decrease the rank.
    pos = np.full(N,-1,np.int32)
    pos[i] = np.arange(len(i))
    hits = np.zeros(len(jx),np.int32)
    for k in spikes:
        hits += (jx <= k) & (pos[k-jx] >= 0)
    indices = jx[hits>0]
    if len(indices)>88:
        indices = indices[np.arange(88)*len(indices)//88]
    pref = np.bitwise_xor.accumulate(exp[log[coeff]+log[exp[i,None]]],axis=0)
    words = exp[log[pref[np.searchsorted(i,N-indices)-1]] + log[exp[indices,None]]]
    for k,w in spikes.items():
        src = pos[k-indices]
        use = (indices <= k) & (src >= 0)
        words[use] ^= exp[log[coeff[src[use]]] + log[w]]
    return words, indices


def affine_bits(a,b):
    # Rank of evaluated binary functions including the constant 1.
    # A pivot vector is packed over rows. Stop once the bound is strict.
    piv = {}
    for words in (np.ones((1,a.shape[1]),np.uint16), a, b):
        for word in words:
            for k in range(12):
                z = int.from_bytes(np.packbits((word >> k)&1, bitorder='little').tobytes(),'little')
                while z:
                    p = z.bit_length()
                    if p not in piv:
                        piv[p] = z
                        break
                    z ^= piv[p]
                if len(piv) > WIDTH+1:
                    return len(piv)-1
    return len(piv)-1


def widths(rows, pdata, candidates, exp, log, spikes, mask):
    # Raw degree-35 cases from the weighted cohort, no synthetic states.
    ids = np.flatnonzero(rows[678:,0])[:960]+678
    assert len(ids)==960
    f = rows[ids,:36][:,::-1].T.copy()
    p = pdata[ids][:,::-1].T.copy()
    results = []
    inv = j.I[f[0]]
    for s,ca,cb in candidates:
        u,v = P+s, (N-1)^s
        a,ai = project(u,v,split_coeff(f,p,u,log,exp),exp,log,spikes)
        b,bi = project(v,u,split_coeff(f,p,v,log,exp),exp,log,spikes)
        # Re-evaluate the mask directly on the first few rows.
        for x,y,out,sel in ((u,v,a,ai),(v,u,b,bi)):
            c = split_coeff(f[:,:3],p[:,:3],x,log,exp)
            idx = dense_indices(x)
            for k,t in enumerate(sel):
                ok = idx+t<N
                direct = j.plus1(j.mul(mask[idx[ok]+t,None].astype(np.int32),c[ok].astype(np.int32)),0)
                assert np.array_equal(direct,out[k,:3])
        raw = affine_bits(a,j.mul(b.astype(np.int32),inv))
        paid_on_p = affine_bits(j.mul(a.astype(np.int32),inv),b)
        canonical = affine_bits(j.mul(a.astype(np.int32),power(inv,s+1)),
                                j.mul(b.astype(np.int32),power(inv,v)))
        assert min(raw,paid_on_p,canonical)>WIDTH, (s,raw,paid_on_p,canonical)
        results.append([s,len(ai),len(bi),raw,paid_on_p,canonical,sha(a),sha(b)])
    return dict(rows=len(ids), weighted_local_indices_u32le_sha256=hashlib.sha256((ids-678).astype('<u4').tobytes()).hexdigest(),
                joint_rank_lower_Q=min(min(r[3:6]) for r in results),
                count=len(results), rows_per_split=results)


def evaluate(c,x):
    z = np.zeros(c.shape[1],np.int32)
    for v in c[::-1]:
        z = j.mul(z,x)^v
    return z


def check_inverse(f,p,degree):
    """Test the actual permutation, including on data outside the proper tail."""
    n = len(degree)
    cols = np.arange(n)
    low = (degree<35) & (degree>0)
    full = degree==35
    u = degree[low]
    ii = cols[low]
    r = p.copy().astype(np.int32)
    r[0] = j.mul(r[0],j.I[f[0]])
    r[1:] ^= j.mul(f[1:35],r[0])
    r[0,full] = j.mul(r[0,full],f[35,full])
    r[0,low] ^= j.mul(r[u,ii],j.I[f[u,ii]])
    r = np.roll(r,-1,axis=0)
    result = r.copy()
    # Inverse, with only the shifted word state.
    r = np.roll(r,1,axis=0)
    r[0,low] ^= j.mul(r[u,ii],j.I[f[u,ii]])
    r[0,full] = j.mul(r[0,full],j.I[f[35,full]])
    r[1:] ^= j.mul(f[1:35],r[0])
    r[0] = j.mul(r[0],f[0])
    assert np.array_equal(r,p)
    return result


def direct_split(f,p,idx,stream,geo,dense,totals,trace,log,exp):
    """Compare every column of the linear mask operator on selected rows."""
    f,p = f[:,idx],p[:,idx]
    a = split_coeff(f,p,P+7,log,exp)
    b = split_coeff(f,p,4088,log,exp)
    assert a.shape[0]==280 and b.shape[0]==512
    b = j.mul(b.astype(np.int32),j.I[f[0]])
    y = np.zeros((N,len(idx)),np.uint16)
    for h,v in enumerate(a):
        dst = y[h::8]
        dst ^= j.mul(v.astype(np.int32),b[:len(dst)]).astype(np.uint16)
    assert np.array_equal(y,stream)
    assert np.array_equal(y[0],y[-1])
    for i,mask in enumerate((geo,dense)):
        raw = j.plus1(j.mul(y.astype(np.int32),mask[:,None].astype(np.int32)),0)
        assert np.array_equal(raw,totals[i,idx])
        assert np.array_equal(trace[raw],trace[totals[i,idx]])
    return sha(y.T)


def cycle(batch, pdata, sample, alpha, log, exp, trace, geo, spikes, dense):
    """A CPU batch runs a single full period. F,p are the only input registers.
    K, reference arrays and table lookups belong to the verifier, not the walk.
    The moving index is public and the 6-bit degree is a function of F alone.
    """
    f = batch[:,:36][:,::-1].T.copy()
    p = pdata[:,::-1].T.copy()
    n = len(batch)
    d = 35-np.argmax(f[::-1]!=0,axis=0)
    assert f[0].all() and not np.any(p*(np.arange(35)[:,None]>=d))
    # Verify a forward step plus its inverse on both proper and arbitrary tails.
    expected = check_inverse(f,p,d)
    sample_dirty = p ^ ((np.arange(35,dtype=np.uint16)[:,None]*67+211) & (N-1))
    check_inverse(f,sample_dirty,d)

    # Real wire schedule for one step:
    #   p0 /= F0; tap p0; p[1:35] ^= F[1:35]*p0
    #   if d==35: p0 *= F35
    #   if 0<d<35: p0 ^= p[d]/F[d]
    #   rotate p left
    # The vectorized implementation below fuses the d=35 pivot with the
    # other 34 products. It wraps addresses, never holding past tapped values
    # as a walk input. Auxiliary arrays only combine independent CPU lanes.
    c = np.arange(n)
    head = log[j.I[f[0]]]
    fix = log[np.where((d>0)&(d<35),j.I[f[d,c]],0)]
    pos = (np.arange(35)[:,None]+d)%35
    keep = np.where(d<35,65535,0).astype(np.uint16)
    # Index zero addresses the recycled pivot, not another multiplication.
    offsets = np.concatenate((f[35:],f[1:35]))
    logs = log[np.concatenate((offsets,offsets))]
    # A scratch vector for parallel CPU arithmetic on different lanes.
    work = np.empty(p.shape,np.int32)
    state = p.copy()
    first = np.empty((70,n),np.uint16)
    all_sample = np.empty((N,len(sample)),np.uint16)
    dense_total = np.zeros(n,np.uint16)
    geometric = dense_total.copy()
    extra = dense_total.copy()
    weights = log[dense]
    for k in range(N-1):
        r = k%35
        t = exp[log[state[r]]+head]
        if k<70:
            first[k] = t
        all_sample[k] = t[sample]
        lt = log[t]
        dense_total ^= exp[lt+weights[k]]
        geometric ^= exp[lt+k]
        if k in spikes:
            extra ^= exp[lt+log[spikes[k]]]
        np.add(logs[35-r:70-r],lt,out=work)
        state[r] = t & keep
        state ^= exp[work]
        state[r] ^= exp[log[state[pos[r],c]]+fix]
        if k==0:
            assert np.array_equal(np.roll(state,-1,axis=0),expected)
    assert (N-1)%35==0 and np.array_equal(state,p)
    assert np.array_equal(f,batch[:,:36][:,::-1].T)
    assert not np.any(d ^ (35-np.argmax(f[::-1]!=0,axis=0)))
    # Endpoint 4095 is the first moment once again, including its own mask.
    end = exp[log[state[0]]+head]
    assert np.array_equal(end,first[0])
    all_sample[-1] = end[sample]
    dense_total ^= exp[log[end]+weights[-1]]
    totals = np.stack((geometric^extra^end,dense_total))
    assert geo[-1]==1 and N-1 not in spikes

    # Independent reference, only after restoration. D'*K=P* checks the
    # padded numerator, including degree 0. Evaluation of the full period at
    # alpha is the single weight at its reciprocal (or zero if absent).
    D = f[::-1].astype(np.int32)
    K = batch[:,71:].T.astype(np.int32)
    der = np.zeros((35,n),np.int32)
    der[::2] = D[1::2]
    assert np.array_equal(j.rem(j.prod(der,K),D),p[::-1])
    root = j.I[alpha]
    want = np.where(evaluate(D,root)==0,evaluate(K,root),0)
    assert np.array_equal(geometric,want)
    split_hash = None
    if len(sample):
        split_hash = direct_split(f,p,sample,all_sample,geo,dense,totals,trace,log,exp)
    return first, totals, trace[totals], d, int(np.count_nonzero(want)), split_hash


def cohorts(rows,pdata,alpha,log,exp,trace,geo,spikes,dense):
    prev = json.loads((lab/'free_width_arch_09'/'receipts'/'terminal35.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    out = {}
    base = 0
    for name,count in GROUPS:
        ref = prev['cohorts'][name]
        d = np.argmax(rows[base:base+count,:36]!=0,axis=1)
        degrees, selected = np.unique(35-d, return_index=True)
        if name == 'historical':
            selected = np.arange(count)
        selected = np.sort(selected)
        assert np.array_equal(degrees,np.unique(35-d[selected]))
        hfirst = hashlib.sha256()
        hdata = hashlib.sha256()
        hsum = hashlib.sha256()
        hbits = hashlib.sha256()
        hfull = []
        nonzero = 0
        ones = np.zeros(2,np.int64)
        for start in range(0,count,4096):
            stop = min(start+4096,count)
            sub = slice(base+start,base+stop)
            idx = selected[(selected>=start)&(selected<stop)]-start
            vals, sums, bits, degree, nz, hd = cycle(rows[sub],pdata[sub],idx,
                alpha,log,exp,trace,geo,spikes,dense)
            assert np.array_equal(degree,35-d[start:stop])
            nonzero += nz
            hfirst.update(blob(vals.T))
            hdata.update(blob(np.hstack((rows[sub,:36],pdata[sub]))))
            hsum.update(blob(sums.T))
            hbits.update(np.ascontiguousarray(bits.T,dtype='u1').tobytes())
            ones += bits.sum(axis=1)
            if hd:
                hfull.append(hd)
        assert hfirst.hexdigest()==ref['hashes']['moments']
        # padded_DP in the source contains only paired paths without long jumps.
        if ref['linked']==count:
            assert hdata.hexdigest()==ref['hashes']['padded_DP']
        out[name] = dict(rows=count,degrees=degrees.tolist(),pivot_hits=nonzero,
                         all_DP_sha256=hdata.hexdigest(),first_70_sha256=hfirst.hexdigest(),
                         sums_u16le_sha256=hsum.hexdigest(),phases_u8_sha256=hbits.hexdigest(),
                         negative_phases=ones.tolist(),direct_all_basis_indices=selected.tolist(),
                         direct_all_basis_batches_sha256=hfull,
                         cyclic_restoration_errors=0,local_inverse_errors=0,
                         external_reference_errors=0)
        base += count
        print('VERIFIED',name,count,'closed cycles',ones.tolist(),flush=True)
    assert base==len(rows)==len(pdata)
    return out, prev


def main():
    price = pricing()
    print('VERIFIED tree relaxation', price['relaxation_min_products'],flush=True)
    rows, pdata = j.data()
    assert not rows.flags.writeable and not pdata.flags.writeable
    alpha,log,exp,trace = field_tables()
    geo,spikes,dense = masks(exp)
    docs, source = cohorts(rows,pdata,alpha,log,exp,trace,geo,spikes,dense)
    cuts_doc = widths(rows,pdata,price['one_pass_candidates'],exp,log,spikes,geo)
    print('VERIFIED affine lower bound',cuts_doc['joint_rank_lower_Q'],flush=True)
    verified = dict(
        license='Apache-2.0',
        scope='Fixed public DQI terminal only. Reversible field-word permutation, no gate claim.',
        fixture_sha256=source['fixture_sha256'], P_sha256=source['P_sha256'],
        mask_order='Hashes of M[0..4095] as little-endian uint16. Trace masks in order witness, SHAKE.',
        primitive=alpha, mask_sha256=[sha(x[::-1]) for x in (geo,dense)],
        nonzero_mask_coefficients=[int(np.count_nonzero(x)) for x in (geo,dense)],
        rows=len(rows), full_period_taps=N-1,
        all_basis_direct_rows=sum(len(v['direct_all_basis_indices']) for v in docs.values()),
        cohorts=docs, tree_certificate=price, single_cut_certificate=cuts_doc,
        assumptions=[
            'Raw F coefficients, generic independent inputs at each full coefficient convolution modulo z^4096.',
            'One 42 T field-product tariff, no fused gates between distinct tensors. F-only reuse by arity overcredited.',
            'Two equal passes only for tree cost. No erasure charge in root screen for single-cut result.',
            'Joint affine binary readout of separate linear compressions sufficient for generic H, same mask on all rows.',
        ])
    projection = dict(build=False,net_saving=None,full_Q=None,full_T=None,new_score=None,
        HMR=None,walk_word_data_bits=852,walk_logical_degree_bits=6,
        walk_MA_products_degree35=34*(N-1),
        walk_MA_only_T_at_42=34*(N-1)*RATE,
        missing=['cost of physical controls, scales, any measurement signs and ancillas',
                 'a cheap fused or streamed terminal outside the certified models','global integration'])
    result = dict(VERIFIED=verified,PROJECTED=projection)
    handoff = dict(license='Apache-2.0',owner='max_scalar',build=False,net_saving=None,
        rows=len(rows),all_basis_direct_rows=verified['all_basis_direct_rows'],
        result='cyclic raw numerator walk plus conditional lower bounds',
        conditional_two_pass_T_floor=price['if_two_equal_passes_T'],
        one_pass_candidates=cuts_doc['count'],conditional_single_cut_Q_floor=cuts_doc['joint_rank_lower_Q'],
        gate_count=None,score=None,files=['check.py','REPORT.md','receipt.json'],
        check_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        receipt_contents_sha256=json_sha(result),
        note='No full gate or net gain claim. A streamed mask-dependent factorization may escape both restrictions.')
    for file,obj in (('receipt.json',result),('handoff.json',handoff)):
        (HERE/file).write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
    print('VERIFIED',handoff['receipt_contents_sha256'],flush=True)


if __name__ == '__main__':
    main()
