# SPDX-License-Identifier: Apache-2.0
"""Width and parity certificates on the generated, post-pass KMX."""
from experiment import HERE, SRC, D, QHDL, sha
import sys, json, itertools, random
sys.path[:0]=[str(D),str(QHDL)]
import numpy as np
from build import make, simplify, K
from oracle import config
from ledger import Tagged, expanded
from affine_erase import rewrite
import qhdl_bitsim as B
OUT=D/'output'
N=3133452
def boundaries():
    # Keep the originating stage attached through simplification and affine rewriting.
    tape,data=make(config('root'))
    stages=tape.tags
    undo=tape.rev(tape.ops[:stages[-1][0]])
    fwd=tape.ops[:-len(undo)]
    seg=[(name,fwd[i:j]) for (i,name,_),(j,_,_) in zip(stages,stages[1:]+[(len(fwd),'E',0)])]
    seg.extend([('REV_'+name,tape.rev(slice_)) for name,slice_ in reversed(seg[:-1])])
    tags=['header']*23
    for name,part in seg:tags.extend([name]*expanded(tape,part))
    raw=(OUT/'parent.kmx').read_text().splitlines()
    assert len(raw)==len(tags) and raw==K.kmx_text(tape,list(range(22))).splitlines()
    lines=[Tagged(s,k) for s,k in zip(raw,tags)]
    while True:
        t=simplify(lines)
        if len(t)==len(lines):break
        lines=t
    hits={int(k):v for k,v in json.loads((OUT/'build.json').read_text())['affine_rewrites'].items()}
    assert all(v[0]=='linear' and v[-1].startswith('CCX') for v in hits.values())
    assert rewrite(lines,hits)==(OUT/'invsqrt.kmx').read_text().splitlines()
    offset=-23
    result={}
    for i,line in enumerate(lines):
        if line.stage!='header':result.setdefault(line.stage,offset)
        offset+=len(hits[i][1]) if i in hits else 1
    return result

def low_degree(columns,target,ids,degree):
    # Every sample is a legal x. If interpolation fails, exhibit an odd parity
    # of target values over rows annihilating the constant and all monomials.
    one=(1<<len(ids))-1
    cols=[one]+columns
    if degree>=2: cols.extend(a&b for a,b in itertools.combinations(columns,2))
    basis={}
    for z in cols:
        while z:
            p=z.bit_length()-1
            if p not in basis: basis[p]=z;break
            z^=basis[p]
    z=target
    while z:
        p=z.bit_length()-1
        if p not in basis:break
        z^=basis[p]
    if not z:return None
    d=1<<p
    for k in sorted(basis):
        if (d&basis[k]).bit_count()%2:d|=1<<k
    assert (target&d).bit_count()%2 and all(not (d&w).bit_count()%2 for w in cols)
    return [int(ids[j]) for j in range(len(ids)) if d>>j&1]

def one_and(col,target,n):
    # On a promised subset only, search L + A*B by fixing A then solving for L,B.
    from prefix import solve
    rng=random.Random(582)
    one=(1<<n)-1
    xs=[one]+[z&one for z in col]
    target&=one
    def parity(m):
        z=0
        for i,v in enumerate(xs):
            if m>>i&1:z^=v
        return z
    for trial in range(5000):
        a=rng.getrandbits(len(xs))
        v=parity(a)
        ans=solve(xs+[r&v for r in xs],target)
        if ans is not None:
            b=ans>>len(xs)
            l=ans&((1<<len(xs))-1)
            assert parity(l)^(parity(a)&parity(b))==target
            return dict(l=l,a=a,b=b,tries=trial+1)
    return None

kmx=OUT/'invsqrt.kmx'
assert sha(kmx)=='76d65e7b894340f0ca35505605bf5bde64f026fb2c28bbd8379f2612382d6a1a'
ops,hdr,xq=B.parse_kmx(kmx)
stages=boundaries()
lines=[op.text for op in ops]
idx=lines.index
assert len(hdr)==23
start=idx('SWAP q30 q35')
end=idx('SWAP q35 q26')
assert all(35 not in o.q for o in ops[start+1:end])
assert stages['FOLD_K']==end
assert set(q for op in ops for q in op.q)==set(range(36))
cuts={
 'raw_P9':idx('CCX q33 q4 q30')+1,
 'P9_recode':idx('CX q31 q30')+1,
 'carried':start+1, 'ROOT_in':stages['ROOT'],'CENTRE_in':stages['CENTRE'],
 'DIV1_in':stages['DIV1'],'FOLD_in':end,'quarter':idx('Z_POW q26 0.5'),
 'g_HMR':idx('HMR q29 b174'),'i_HMR':idx('HMR q26 b175'),
 'DIV2_in':stages['DIV2'],'FIVE_in':stages['FIVE'],'RECOVER_in':stages['RECOVER'],
 'BM_in':stages['BM_HEAD'],'END_in':stages['END'],'unscale_in':idx('HMR q20 b551')+1,
 'k9_before_AND':idx('CCX q19 q22 q20'),'k9_return':idx('CCX q19 q22 q20')+1,
 'low_HMR':idx('HMR q22 b172'),'scale_HMR':idx('HMR q19 b173'),
 'REV_RECOVER_in':stages['REV_RECOVER'],'REV_FOLD_in':stages['REV_FOLD_K'],
 'i_Z':idx('Z q32 if b175'),'g_Z':idx('Z q29 if b174'),'scale_Z':idx('Z q29 if b173'),
 'low_Z':idx('Z q22 if b172'),'REV_DIV1_in':stages['REV_DIV1'],'REV_NORM_in':stages['REV_NORM'],
 'p10_restored':idx('CCX q29 q0 q27')+1,'inverse_recode':idx('Z q29 if b0')
}
print(stages,cuts,flush=True)
wanted={
 'raw_P9':(30,'R'),'P9_recode':(30,'J'),'carried':(35,'J'),'ROOT_in':(35,'J'),
 'CENTRE_in':(35,'J'),'DIV1_in':(35,'J'),'FOLD_in':(35,'J'),'quarter':(26,'J'),
 'g_HMR':(29,'G'),'i_HMR':(26,'I'),'k9_return':(20,'J'),
 'low_HMR':(22,'A'),'scale_HMR':(19,'G'),'i_Z':(32,'I'),'g_Z':(29,'G'),
 'scale_Z':(29,'G'),'low_Z':(22,'A'),'p10_restored':(27,'T')
}
observed={name:0 for name in wanted}
locations={}
for k,i in cuts.items():locations.setdefault(i,[]).append(k)
sample=np.unique(np.r_[np.arange(1,2049),np.linspace(2049,N,3072,dtype=np.int64),
   [4**i+j for i in range(1,11) for j in (-1,0,1)]])
def labels(xs):
    k=np.zeros_like(xs);z=xs.copy()
    for _ in range(10):
        w=z<(1<<20);z[w]*=4;k+=w
    k[xs<=3]=8
    return dict(R=xs<=15,J=k==9,G=k>=8,I=k==8,A=(k&1)!=0,T=xs<=3)
def pack(arr): return int.from_bytes(np.packbits(arr,bitorder='little'),'little')
tests={}
def census(i,s):
    for name in locations[i]:
        q=[int.from_bytes(w.tobytes(),'little') for w in s.q]
        # Include every live wire. Disallow the new q35 at the arrival where requested.
        if name in ('ROOT_in','CENTRE_in','DIV1_in','FOLD_in'):q[35]=0
        if name not in ('ROOT_in','CENTRE_in','DIV1_in','FOLD_in','DIV2_in','FIVE_in','RECOVER_in',
                        'BM_in','END_in','unscale_in','k9_before_AND','REV_FOLD_in','REV_NORM_in','inverse_recode'):continue
        row={}
        for key in ('R','J'):
            t=pack(labels(sample)[key])
            info={}
            for degree in (1,2):
                bad=low_degree(q,t,sample,degree)
                if bad is None:break
                info['no_degree_'+str(degree)]=bad
            if name in ('FOLD_in','DIV2_in','FIVE_in','RECOVER_in','BM_in','END_in','unscale_in','REV_FOLD_in'):
                info['one_product_if_x_le_63']=one_and(q,t,63)
            row[key]=info
        tests[name]=row
        print(name,{k:[(a,len(b) if isinstance(b,list) else bool(b)) for a,b in v.items()] for k,v in row.items()},flush=True)
s=B.BitSim(ops,rows=sample,num_qubits=36,x_qubits=xq,outcome='zero')
s.run(snaps=sorted(locations),on_snap=census)
assert s.x_restored() and s.scratch_clean()
del s
for lo in range(1,N+1,262144):
    x=np.arange(lo,min(lo+262144,N+1),dtype=np.int64)
    l=labels(x)
    s=B.BitSim(ops,rows=x,num_qubits=36,x_qubits=xq,outcome='zero')
    def check(i,s):
        q=s.q
        for name in locations[i]:
            if name in wanted:
                wire,key=wanted[name]
                expected=B.pack_bits(l[key])
                assert np.array_equal(q[wire],expected),(name,wire,lo)
                observed[name]+=int(l[key].sum())
            if name in ('ROOT_in','CENTRE_in','DIV1_in','REV_NORM_in'):
                assert np.array_equal(q[29]&(q[22]^q[0]),B.pack_bits(l['R'])),name
            if name in ('ROOT_in','CENTRE_in','DIV1_in','FOLD_in','REV_NORM_in','k9_before_AND'):
                g=19 if name=='k9_before_AND' else 29
                assert np.array_equal(q[g]&q[22],B.pack_bits(l['J'])),name
            if name=='inverse_recode':
                assert np.array_equal(q[29]&q[22],B.pack_bits(l['R']))
    s.run(snaps=sorted(locations),on_snap=check)
    assert s.x_restored() and s.scratch_clean()
    del s
out=dict(kmx_sha256=sha(kmx),indexing='zero-based before operation, header excluded',
         stages=stages,cuts=cuts,physical_wire_and_label=wanted,full_domain_ones=observed,rows=N,
         no_touch_q35_inclusive=[start+1,end-1],sample_size=len(sample),tests=tests,
         certificate='XOR target over listed x is 1. XOR of each wire monomial of degree at most d including constant is 0. Omit q35 only in ROOT_in, CENTRE_in, DIV1_in, FOLD_in. Mask bit zero is 1, then q0..q35. One product on promised subset means L xor A*B.')
(HERE/'cuts.json').write_text(json.dumps(out,indent=2)+'\n')
print(observed)
