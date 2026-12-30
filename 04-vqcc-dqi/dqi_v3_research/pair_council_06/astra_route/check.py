# SPDX-License-Identifier: Apache-2.0
r"""Local deterministic test, only via python -I -B ..\guard.py check.py."""
from pathlib import Path
import sys, hashlib, json, time
from itertools import chain
import numpy as np
import psutil
import route, native

here = Path(__file__).resolve().parent
research = here.parents[1]
chair3 = research/'pair_council_03'/'chair'
chair2 = research/'pair_council_02'/'chair'
sys.path.insert(0,str(chair3))
from dual import inputs
from check import exp, vmul

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def file_sha(p):
    return sha(p.read_bytes())

# The following code produces test inputs and expected outputs only.
# No test data, mask arrays, lookup tables, or reference polynomials enter gate generation.
LOG = np.zeros(4096,np.uint16)
LOG[exp[1:]] = np.arange(4095,dtype=np.uint16)
LOG[0] = 8190
POWER = np.zeros(16381,np.uint16)
POWER[:8190] = np.tile(exp[1:],2)

def mul(x,y):
    return POWER[LOG[x]+LOG[y]]

def polynomials(x,g):
    # N/D <- N/D + g/(X+x), with padding (x,g)=(0,0) treated as an X factor.
    size,d = x.shape
    N = np.zeros((d+1,size),np.uint16)
    D = np.zeros_like(N)
    D[0] = 1
    for j in range(d):
        scale = x[:,j]
        term = mul(N[:j+1],scale)^mul(D[:j+1],g[:,j])
        other = mul(D[:j+1],scale)
        N[1:j+2] = N[:j+1]
        D[1:j+2] = D[:j+1]
        N[0] = 0
        D[0] = 0
        N[:j+1] ^= term
        D[:j+1] ^= other
    assert (D[d]==1).all() and not N[d].any()
    return N[:-1].T,D[:-1].T

def raw_data(data):
    x,g = data[:,:35],data[:,35:]
    assert (x[:,1:]>=x[:,:-1]).all() and ((x==0)==(g==0)).all()
    m = np.sum(x<2048,axis=1,dtype=np.int16)
    r = np.empty((len(x),70),np.uint16)
    for k in np.unique(m):
        ix = np.nonzero(m==k)[0]
        u,l = polynomials(x[ix,:k],g[ix,:k])
        v,b = polynomials(x[ix,k:],g[ix,k:])
        if k: assert (l[:,-1]<2048).all()
        if k<35: assert ((b[:,-1]>>11)==((35-k)%2)).all()
        r[ix] = np.concatenate((u,b,l,v),axis=1)
    return r,m

def little(a,n=12):
    return ((a[...,None]>>np.arange(n,dtype=np.uint16))&1).astype(np.uint8)

def raw_bits(r,m,with_n=False):
    a = [little(r).reshape(len(r),840),little(m,6)]
    if with_n: a.append(little(35-m,6))
    return np.concatenate(a,axis=1)

def logical(r,k):
    return r[:,:k],r[:,35:35+k],r[:,35+k:],r[:,k:35]

def packet(r,m):
    """Direct R5 encoder independent of the switch layout, prefix MSB, words LSB."""
    out = np.empty((len(r),851),np.uint8)
    for k in np.unique(m):
        ix = np.nonzero(m==k)[0]
        u,l,v,b = logical(r[ix],k)
        if k and k!=35: h,w = int(k)+3,13
        else: h,w = int(k==0),12
        out[ix,:w] = [(h>>j)&1 for j in reversed(range(w))]
        for a,is_d in ((u,0),(l,1),(v,0),(b,1)):
            if not a.shape[1]: continue
            t = 12*a.shape[1]-is_d
            out[ix,w:w+t] = little(a).reshape(len(ix),-1)[:,:t]
            w += t
        assert w==851
    return out

def division(r,m,a):
    # Independent coefficient-level oracle. Check P=(X+a)Q+v including monic term.
    out = np.empty_like(r)
    for k in np.unique(m):
        ix = np.nonzero(m==k)[0]
        pols = []
        for j,p in enumerate(logical(r[ix],k)):
            d = p.shape[1]
            z = np.zeros((len(ix),d+1),np.uint16)
            z[:,d] = j%2
            for i in reversed(range(d)):
                z[:,i] = p[:,i]^mul(z[:,i+1],a)
            if d:
                # The only scalars are 1 and 2. Use shifts and polynomial reduction here.
                q = z[:,1:]
                prod = q if a==1 else (q<<1)^((q>>11)*np.uint16(0x1053))
                assert np.array_equal(p,z[:,:d]^prod)
            pols.append(z[:,:d])
        u,l,v,b = pols
        out[ix] = np.concatenate((u,b,l,v),axis=1)
    return out

def coeff(r,m,side,t):
    v = np.zeros((len(r),2),np.uint16)
    for k in np.unique(m):
        ix = np.nonzero(m==k)[0]
        a,b = logical(r[ix],k)[2*side:2*side+2]
        if t<a.shape[1]:
            v[ix,0],v[ix,1] = a[:,t],b[:,t]
        elif t==a.shape[1]:
            v[ix,1] = 1
    return little(v).reshape(len(r),24)

def planes(a):
    rows = np.packbits(a,axis=0,bitorder='little').T.copy()
    return [int.from_bytes(x,'little') for x in rows]

def same(w,z,label):
    assert len(w)==876
    for i,(a,b) in enumerate(zip(w,chain(z,[0]*(876-len(z))),strict=True)):
        if a!=b: raise AssertionError((label,'wire',i,'first lane',((a^b)&-(a^b)).bit_length()-1))

def emit():
    pairs = {}
    def add(name,f):
        pairs[name] = [f(back) for back in (False,True)]
    add('degree_only',route.degree_only)
    add('consecutive_mn_to_R5',route.consecutive)
    add('quantum_right',route.quantum_read)
    add('raw_mn_to_R5',route.bridge)
    add('raw_m_to_R5',lambda b:route.bridge(b,False))
    add('raw_X2',route.horner)
    add('raw_X2_and_read_VR',lambda b:route.horner(b,True))
    add('R5_X1',native.divide)
    for name,s,t in [('read_right_0',1,0),('read_left_0',0,0),('read_right_17',1,17),
                     ('read_left_34',0,34)]:
        add(name,lambda b:native.read(s,t,b))
    return pairs

def check_query(pairs,r,m,t,seed):
    # Direct oracle indexing is confined to this independent test. In the
    # actual circuit the sum t+m is computed and uncomputed reversibly.
    j = m+t
    q = np.zeros((len(m),2),np.uint16)
    active = np.nonzero(j<35)[0]
    q[active,0] = r[active,35+j[active]]
    q[active,1] = r[active,j[active]]
    q[j==35,1] = 1
    base = planes(raw_bits(r,m))+planes(little(t,6))
    src = base+planes(seed)
    want = base+planes(seed^little(q).reshape(len(q),24))
    f,b = pairs['quantum_right']
    same(f.run(src,len(m)),want,'quantum right forward')
    same(b.run(want,len(m)),src,'quantum right inverse')

def check_batch(pairs,r,m):
    size = len(r)
    raw = planes(raw_bits(r,m))
    full = raw+planes(little(35-m,6))
    bits = packet(r,m)
    rec = planes(bits)
    def run(name,src,want):
        f,b = pairs[name]
        y = f.run(src,size)
        same(y,want,(name,'forward'))
        # Feed the oracle value independently rather than trusting round-trip identity.
        x = b.run(want,size)
        same(x,src,(name,'inverse'))
    flat = np.empty_like(r)
    for k in np.unique(m):
        ix = np.nonzero(m==k)[0]
        flat[ix] = np.concatenate(logical(r[ix],k),axis=1)
    run('degree_only',full,raw)
    run('consecutive_mn_to_R5',planes(raw_bits(flat,m,True)),rec)
    run('raw_mn_to_R5',full,rec)
    run('raw_m_to_R5',raw,rec)
    q2 = division(r,m,2)
    raw2 = planes(raw_bits(q2,m))
    run('raw_X2',raw,raw2)
    # A nonzero deterministic XOR target exercises coherent use, not just reads to |0>.
    y = (np.arange(size,dtype=np.uint32)*0x92435+0xf712b9)&0xffffff
    dst = little(y,24)
    seed = planes(dst)
    check_query(pairs,r,m,((r[:,2].astype(np.int32)+np.arange(size)*13)%36).astype(np.int16),dst)
    def xor_read(a,s,t): return planes(dst^coeff(a,m,s,t))
    run('raw_X2_and_read_VR',raw+seed,raw2+xor_read(q2,1,0))
    w = pairs['degree_only'][0].run(full,size)
    w = pairs['raw_X2_and_read_VR'][0].run(w,size)
    same(w,raw2+planes(coeff(q2,m,1,0)),'working layout composed read')
    w = pairs['raw_X2_and_read_VR'][1].run(w,size)
    w = pairs['degree_only'][1].run(w,size)
    same(w,full,'working layout recovery')
    q1 = division(r,m,1)
    rec1 = planes(packet(q1,m))
    run('R5_X1',rec,rec1)
    for name,s,t in [('read_right_0',1,0),('read_left_0',0,0),('read_right_17',1,17),
                     ('read_left_34',0,34)]:
        run(name,rec1+seed,rec1+xor_read(q1,s,t))
    # Extra serial test: m,n -> R5 -> divide -> XOR (V(1),R(1)) -> restore the input.
    w = pairs['raw_mn_to_R5'][0].run(full,size)
    w = pairs['R5_X1'][0].run(w,size)
    w = pairs['read_right_0'][0].run(w,size)
    same(w,rec1+planes(coeff(q1,m,1,0)),'composed read')
    for key in ('read_right_0','R5_X1','raw_mn_to_R5'):
        w = pairs[key][1].run(w,size)
    same(w,full,'composed recovery')
    return np.packbits(bits,axis=1,bitorder='little')

def formal_rows():
    # One affine origin and one independent direction per unconstrained payload bit.
    for k in range(36):
        fixed = {}
        if k: fixed[420+12*k-1] = 0
        if k<35: fixed[419] = (35-k)%2
        free = [i for i in range(840) if i not in fixed]
        a = np.zeros((1+len(free),70),np.uint16)
        for i,b in fixed.items(): a[:,i//12] = b<<(i%12)
        for j,i in enumerate(free,1): a[j,i//12] |= 1<<(i%12)
        yield a,np.full(len(a),k,np.int16)

def main():
    start = time.monotonic()
    info = native.truth()
    pairs = emit()
    stats = {k:{name:c.stats() for name,c in zip(['forward','inverse'],v)}
             for k,v in pairs.items()}
    for k,v in stats.items():
        print(k,[(z['T'],z['Q'],z['ops'].get('HMR',0)) for z in v.values()],flush=True)
    for k in ('forward','inverse'):
        assert stats['R5_X1'][k]['T']==857 and stats['R5_X1'][k]['Q']==874
        assert stats['raw_X2'][k]['T']==850 and stats['raw_X2_and_read_VR'][k]['T']==1690
        assert stats['quantum_right'][k]['T']==1404 and stats['quantum_right'][k]['Q']==876
        assert stats['consecutive_mn_to_R5'][k]['T']==860
    data = inputs()
    assert data.shape==(102554,70) and data.dtype==np.uint16
    assert np.array_equal(mul(data[:,:35],data[:,35:]),vmul(data[:,:35],data[:,35:]))
    actual = []
    for group,lo,hi in [('weighted_wk2',0,102400),('shared_directed',102400,102440),
                        ('extra_directed',102440,102554)]:
        digest = hashlib.sha256()
        xhash = hashlib.sha256()
        bins = np.zeros(36,np.int64)
        for j in range(lo,hi,8192):
            r,m = raw_data(data[j:min(j+8192,hi)])
            bins += np.bincount(m,minlength=36)
            digest.update(check_batch(pairs,r,m))
            xhash.update(r)
        actual.append(dict(group=group,count=hi-lo,input_pairs_sha256=sha(data[lo:hi]),
                      m_histogram=bins.tolist(),raw_FG_sha256=xhash.hexdigest(),
                      R5_h1_107bytes_sha256=digest.hexdigest(),errors=0))
        print(group,hi-lo,'ok',round(time.monotonic()-start,2),flush=True)
    synthetic = 0
    gen = formal_rows()
    for j in range(0,36,6):
        group = [next(gen) for _ in range(6)]
        r,m = [np.concatenate(t) for t in zip(*group)]
        check_batch(pairs,r,m)
        synthetic += len(r)
    # Independent exhaustive address grid with nontrivial dirty data and XOR targets.
    m,t = np.indices((36,36),dtype=np.int16).reshape(2,-1)
    rng = np.random.default_rng(600135)
    raw = rng.integers(0,4096,(len(m),70),dtype=np.uint16)
    valid = m<35
    raw[valid,34] = (raw[valid,34]&2047)|(((35-m[valid])%2).astype(np.uint16)<<11)
    use = np.nonzero(m>0)[0]
    raw[use,34+m[use]] &= 2047
    check_query(pairs,raw,m,t,rng.integers(2,size=(len(m),24),dtype=np.uint8))
    assert not stats['quantum_right']['forward']['ops'].get('HMR',0)
    total = len(data)+synthetic
    # Extra composition repeats one forward/inverse pair of the indicated schedules.
    double = ('read_right_0','R5_X1','raw_mn_to_R5')
    direct = ('degree_only','raw_X2_and_read_VR')
    hm = sum(sum(a['ops'].get('HMR',0) for a in v.values())*(1+(k in double+direct)) for k,v in stats.items())
    combined = {di:dict(T=sum(stats[k][di]['T'] for k in double),
                        Q=max(stats[k][di]['Q'] for k in double),
                        HMR=sum(stats[k][di]['ops']['HMR'] for k in double))
                for di in ('forward','inverse')}
    working = {di:dict(T=sum(stats[k][di]['T'] for k in direct),
                        Q=max(stats[k][di]['Q'] for k in direct),
                        HMR=sum(stats[k][di]['ops']['HMR'] for k in direct))
               for di in ('forward','inverse')}
    source = [here/f for f in ('check.py','gates.py','route.py','native.py')]
    source += [here.parent/f for f in ('BRIEF.md','guard.py','limit.py')]
    source += [chair3/'dual.py',chair3/'information.py',chair2/'check.py',chair2/'boolean.py',
               research/'pair_council_05'/'chair'/'tree.cpp']
    proof = dict(scope='Reversible root routing and local coefficient operations on supplied children only.',
                 tests=actual,common_102440_sha256=sha(data[:102440]),synthetic_basis_cases=synthetic,
                 all_cases_per_circuit=total,extra_quantum_address_grid=len(m),gates=stats,canonical_composed_read=combined,
                 working_composed_read=working,header_check=info,checked_HMR_coefficients=hm*total,
                 HMR_sign_failures=0,value_or_ancilla_errors=0,python=sys.version,numpy=np.__version__,
                 input_files_sha256={str(x.relative_to(research)):file_sha(x) for x in source},
                 peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
                 elapsed_s=round(time.monotonic()-start,3))
    receipt = {'VERIFIED':proof,'PROJECTED':dict(split_T=None,all_layers_T=None,
                                             full_T=None,full_Q=None,score=None)}
    (here/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print('ok formal',synthetic,'total',total,'HMR',hm*total,'memory',proof['peak_RSS_bytes'],flush=True)

if __name__=='__main__': main()



