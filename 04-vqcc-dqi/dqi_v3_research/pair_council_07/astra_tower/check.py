# SPDX-License-Identifier: Apache-2.0
"""Run only with the council guard. No gate may see the reference h9 array."""
import hashlib, json
from itertools import combinations
from pathlib import Path
import numpy as np
import psutil
from tower7 import Tower
from bitops import BASIS, C, mul, inv, ETA, OM, T6

HERE=Path(__file__).resolve().parent
R6=HERE.parents[1]/'pair_council_06'
def sha(a):return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def refs():
    info=json.loads((R6/'receipts'/'tower.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    assert info['basis']==list(BASIS) and info['weighted']==102400
    a,b=[np.load(R6/'tmp'/f'tower{k}.npy',allow_pickle=False,mmap_mode='r') for k in (6,9)]
    assert sha(a)==info['sha_h6'] and sha(b)==info['sha_h9']
    assert a.shape==b.shape==(116993,70) and a.dtype==b.dtype==np.uint16
    return a,b

def pack(a):
    assert a.dtype==np.uint16 and a.shape[1]==70 and np.max(a)<=4095
    return [int.from_bytes(np.packbits((v>>j)&1,bitorder='little'),'little')
            for v in a.T for j in range(12)]
def trial(a,b,m,starts=None):
    before=pack(a);after=pack(b);n=len(a)
    out={}
    for rev in (False,True):
        src,want=(after,before) if rev else (before,after)
        c=Tower(src,n)
        if m=='blocks':c.fixed_blocks(rev)
        elif m==23:c.two_or_three(rev)
        else:c.windows(m,rev,starts)
        report=c.stats()
        for i,v in enumerate(want):
            bad=c.v[i]^v
            if bad:
                j=(bad&-bad).bit_length()-1
                raise AssertionError((m,rev,i,j,bad.bit_count(),a[j].tolist(),b[j].tolist()))
        report.update(rows=n,bit_value_errors=0,unrestored_clean_wires=0,checked_output_bits=840*n)
        out['inverse' if rev else 'forward']=report
    return out

def windows(p,m):
    a=p[:,:35]>>6
    edges=a[:,1:]==a[:,:-1]
    eq=np.zeros((len(a),36),bool);eq[:,1:-1]=edges
    mask=(~eq[:,:36-m])&(~eq[:,m:])
    for j in range(1,m):mask&=eq[:,j:j+36-m]
    return mask

def reference_packet(xs,gs,m,proj):
    arr=[0]*70
    # Standalone oracle. Inputs use prefix 1 (all real) or 0 (padding).
    base=64 if gs[0] else 0
    j=1
    w=3 if proj else 6
    def insert(q,v):
        return [mul(y,v)^z for y,z in zip(q+[0],[0]+q)]
    while j<=m:
        k=j-1;u=xs[k]>>w
        D=[1];N=[]
        while k<m and (xs[k]>>w)==u:
            v=xs[k]&((1<<w)-1);g=gs[k]
            N=[y^mul(g,z) for y,z in zip(insert(N,v),D,strict=True)]
            D=insert(D,v)
            k+=1
        for d,t in zip(D[:-1],N,strict=True):
            arr[j]=base+(u<<w)+d;arr[j+35]=t
            j+=1
    # Keep both boundaries. This is a local gate fixture with arbitrary spectators.
    if not base:
        arr[0]=64*63
    arr[m+1]=64*2
    return arr

def exact(m):
    tests=[];targets=[]
    def case(x,g):
        tests.append(reference_packet(x,g,m,False))
        targets.append(reference_packet(x,g,m,True))
    for j,x in enumerate(combinations(range(64),m)):
        if j%3==0:g=[1]*m
        else:g=[1+(j*523+i*737+v)%4095 for i,v in enumerate(x)]
        case(x,g)
    # All support patterns with at least one initial pad.
    for z in range(1,m+1):
        for rest in combinations(range(1,64),m-z):
            case((0,)*z+rest,[0]*z+[1]*(m-z))
    return np.asarray(tests,np.uint16),np.asarray(targets,np.uint16)

def step(a,b,m):
    mask=windows(a,m)
    where=np.zeros((len(a),35),bool)
    for i in range(m):where[:,i:i+36-m]|=mask
    dst=a.copy()
    for col in (0,35):
        np.copyto(dst[:,col:col+35],b[:,col:col+35],where=where)
    return dst,dict(weighted=int(mask[:102400].sum()),directed=int(mask[102400:].sum()))
def combined_oracle(a,b):
    # Compute reference eligibility at the input, without any gate data or H variables.
    pad=np.logical_and.accumulate(a[:,:35]==0,axis=1)
    prefix=(a[:,:35]>>6).astype(np.int16)
    prefix[pad]=-1
    # Ignore all leading pads. No group can cross one of them.
    n=len(a)
    too_long=np.zeros((n,35),bool)
    long=(prefix[:,3:]==prefix[:,:-3])&(prefix[:,3:]>=0)
    for i in range(4):too_long[:,i:i+32]|=long
    dst=b.copy()
    for col in (0,35):
        np.copyto(dst[:,col:col+35],a[:,col:col+35],where=too_long)
    assert np.array_equal(a[:,:35]>>6,b[:,:35]>>6)
    assert np.all(dst[:,:35][pad]==0) and np.all(dst[:,35:][pad]==0)
    return dst,too_long

def assess(a,b,dst,large,limit):
    def cohort(lo,hi):
        full=np.all(dst[lo:hi]==b[lo:hi],axis=1)
        skipped=large[lo:hi]
        assert np.all(full|np.any(skipped,axis=1))
        counts={}
        for m in (2,3):
            include=windows(a[lo:hi],m)
            cuts=b[lo:hi,:35]>>3
            if m==2:
                counts['raw_pairs_same_projection']=int((include&(cuts[:,:-1]==cuts[:,1:])).sum())
                counts['raw_pairs_cancel_upper_N']=int((include&(a[lo:hi,36:]==0)).sum())
            else:
                d=(cuts[:,1:-1]!=cuts[:,2:]).astype(np.int8)
                d+=cuts[:,1:-1]!=cuts[:,:-2]
                counts['raw_triples_children_1_2_3']=[int((include&(d==i)).sum()) for i in range(3)]
        return dict(rows=hi-lo,full_h9_matches=int(full.sum()),
                    guaranteed_by_arity=int((~np.any(skipped,axis=1)).sum()),
                    skipped_slots=int(skipped.sum()),partial_only=int((~full).sum()),**counts)
    partial=np.flatnonzero(np.any(dst!=b,axis=1))
    i=int(partial[0])
    skipped=np.flatnonzero(large[i])
    return dict(weighted=cohort(0,limit),directed=cohort(limit,len(a)),
        first_gap=dict(row=i,indices=skipped.tolist(),h6_D=a[i,skipped].tolist(),
                       h9_D=b[i,skipped].tolist(),h6_N=a[i,skipped+35].tolist(),h9_N=b[i,skipped+35].tolist()))

def reference_leaves(b):
    # Test data only. Reconstruct the independent R6 labels from the checked h9 table.
    # Check the final label digest before using any labels to construct the alternative cut.
    tab=np.array([[mul(x,y) for y in range(4096)] for x in range(8)],np.uint16)
    iv=np.array([inv(v) for v in range(8)],np.uint16)
    out=np.zeros_like(b)
    prefix=b[:,:35]>>3
    out[:,:35]=prefix<<3
    for end in range(35):
        rows=np.flatnonzero(prefix[:,end]!=prefix[:,end+1]) if end<34 else np.arange(len(b))
        base=prefix[rows,end]
        total=b[rows,35+end].copy()
        idx=np.full_like(rows,end)
        den=[]
        num=[]
        for j in range(min(end+1,8)):
            same=(prefix[rows,end-j]==base)
            den.append((b[rows,end-j]&7)*same)
            num.append(b[rows,35+end-j]*same)
        for v in range(7,0,-1):
            value=np.ones(len(rows),np.uint16)
            d=np.zeros_like(value);n=np.zeros_like(value)
            q=1
            for j,(f,t) in enumerate(zip(den,num,strict=True)):
                n^=tab[q,t]
                q=mul(q,int(iv[v]))
                value^=tab[q,f]
                if not (j&1):d^=tab[q,f]
            use=value==0
            assert np.all(d[use]!=0)
            g=tab[iv[d[use]],n[use]]
            assert np.all(g!=0)
            out[rows[use],idx[use]]^=v;out[rows[use],35+idx[use]]=g
            idx[use]-=1
            total[use]^=g
        use=total!=0
        assert np.all(idx[use]>=0) and np.all(out[rows[use],idx[use]]==base[use]<<3)
        out[rows[use],35+idx[use]]=total[use]
    info=json.loads((R6/'receipts'/'roll.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    ref=next(r for r in info['rows'] if r['mode']=='Tower')
    assert sha(out)==ref['sha_leaves'] and sha(b)==ref['sha_frontier']
    return out

def blocks(leaves):
    src=leaves.copy()
    tab=np.array([[mul(x,y) for y in range(64)] for x in range(64)],np.uint16)
    def by(x,g):return tab[x,g&63]^(tab[x,g>>6]<<6)
    same=zero=0
    for i in range(1,35,2):
        hit=(leaves[:,i]>>6)==(leaves[:,i+1]>>6)
        same+=int(hit.sum())
        base=leaves[hit,i]&np.uint16(0xffc0)
        x=leaves[hit,i]^base;y=leaves[hit,i+1]^base
        g=leaves[hit,35+i];h=leaves[hit,36+i]
        zero+=int((x==y).sum())
        src[hit,i]=base^tab[x,y]
        src[hit,i+1]=base^x^y
        src[hit,i+35]=by(x,h)^by(y,g)
        src[hit,i+36]=g^h
    bill=trial(src,leaves,'blocks')
    return dict(sha_in=sha(src),sha_leaves=sha(leaves),equal_prefix_pairs=same,
                repeated_zero_pairs=zero,**bill)

def directed(combined):
    # Build full, honest 35-slot packets for every padding count, including two equally
    # large groups, skipped groups with internal zero coefficients and cancelling amplitudes.
    def encode(xs,gs,h):
        dslots=[];nslots=[]
        stride=1<<(12-h)
        i=0
        while i<35:
            base=xs[i]//stride*stride
            d=[1];n=[]
            while i<35 and xs[i]//stride*stride==base:
                z=xs[i]-base
                n=[mul(z,t)^u^mul(gs[i],v) for t,u,v in zip(n+[0],[0]+n,d,strict=True)]
                d=[mul(z,t)^u for t,u in zip(d+[0],[0]+d,strict=True)]
                i+=1
            dslots.extend(q+base for q in d[:-1]);nslots.extend(n)
        assert len(dslots)==len(nslots)==35
        return dslots+nslots
    rows=[];goal=[]
    def add(real,gs=None):
        k=len(real);assert 0<=k<=35 and sorted(set(real))==real and all(0<x<4096 for x in real)
        if gs is None:gs=[1+(j*191+13*x)%4095 for j,x in enumerate(real)]
        assert len(gs)==k and all(0<g<4096 for g in gs)
        xs=[0]*(35-k)+real;gs=[0]*(35-k)+gs
        rows.append(encode(xs,gs,6));goal.append(encode(xs,gs,9))
    for k in range(36):
        for first in range(min(5,k)+1):
            xs=list(range(1,first+1))+[64*(j+1) for j in range(k-first)]
            add(xs,[1]*k)
    for base in (0,64,4032):
        for triples in ((1,2,3),(1,3,8),(1,8,9),(1,8,16),(2,9,10)):
            xs=[base+x for x in triples]
            add(xs,[1,2,3])
            # For these supports check a basis of differences in every residue.
            add(xs,[3]*3)
            for i in range(3):
                for bit in range(12):
                    gs=[3]*3;gs[i]^=1<<bit
                    add(xs,gs)
    add([1,2,3,64,65,66],[1,2,3]*2)
    add(list(range(8,16))+list(range(16,24)),[1]*16)
    add(list(range(64,99)))
    add(list(range(1,36)))
    x=np.array(rows,np.uint16);y=np.array(goal,np.uint16)
    dst,skip=combined_oracle(x,y)
    assert np.any(skip) and np.any(~np.any(skip,axis=1))
    report=trial(x,dst,23)
    for way in ('forward','inverse'):
        for key in ('Q','T','ledger_sha256','ops','segments'):
            assert report[way][key]==combined[way][key]
    return dict(rows=len(x),skipped_rows=int(np.any(skip,axis=1).sum()),
                same_ledgers_as_R6_cohort=True,sha_h6=sha(x),sha_h9=sha(y),
                sha_partial=sha(dst),partial_errors=0,restoration_errors=0,unpaid_HMR=0)

def main():
    a,b=refs()
    print('Checked reference hashes',flush=True)
    data={'SPDX-License-Identifier':'Apache-2.0','c':C,'sha_h6':sha(a),'sha_h9':sha(b),
          'weighted':102400,'directed':14593,'rows':len(a),'windows':{},'eta':ETA,'omega':OM,
          'rank_GF64':len(T6),'status':'VERIFIED for the specified ports only',
          'source_sha256':{k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in
                           ('bitops.py','cubic.py','tower7.py','check.py')}}
    data['alternate_cut']=blocks(reference_leaves(b))
    print('Alternate cut',*[data['alternate_cut'][w]['T'] for w in ('forward','inverse')],flush=True)
    dst,large=combined_oracle(a,b)
    combined=trial(a,dst,23)
    scope=assess(a,b,dst,large,102400)
    print('Fused',*[combined[w]['T'] for w in ('forward','inverse')],scope,flush=True)
    data['combined']=dict(sha_out=sha(dst),scope=scope,**combined)
    del dst,large
    data['additional']=directed(combined)
    state=a
    for m in (2,3):
        x,y=exact(m)
        patterns=len(x)
        print('exact',m,patterns,flush=True)
        local=trial(x,y,m,[1])
        print('window',*[local[w]['T'] for w in ('forward','inverse')],flush=True)
        del x,y
        dst,groups=step(state,b,m)
        sweep=trial(state,dst,m)
        print('sweep',m,groups,*[sweep[w]['T'] for w in ('forward','inverse')],flush=True)
        data['windows'][str(m)]={'groups':groups,'support_patterns':patterns,'local':local,'sweep':sweep,'sha_out':sha(dst)}
        state=dst
    data['projected_only']={'all_arities_numerator_one_way':595*(2*9+2*6+4*len(T6)+30+12),
                            'all_arities_locator':None,'H':None,
                            'phase_packing_after_alternate':1722+19215}
    data['peak_RSS_bytes']=psutil.Process().memory_info().peak_wset
    (HERE/'receipt.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()

