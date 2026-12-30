# SPDX-License-Identifier: Apache-2.0
"""Retire both the capture vector and the final reduction.
The two constant terms are never confused, even when F loses degree.
"""
from projection import *
import projection as base

def short(f,g,k,stats=None):
    """Q mod q^k in ordinary X coefficients.
    At row (A,d) track X^(i+1-d) times its coefficient of qG.
    The row with the high coefficient to remove is selected internally.
    """
    i=len(g);n=g.shape[-1]
    if i==0:return blank(2*k,n)
    requested=k
    k=min(k,(i+1)//2)
    deg=i+1
    a=br.timesq(g)[::-1].copy()
    b=blank(i+2,n);b[:-1]=f[::-1]
    u=blank(2*k,n);u[0]=1;v=np.zeros_like(u)
    for _ in range(deg):u=shift(u,k,True)
    da=np.full(n,deg,np.int32);db=da-1
    if stats is not None:
        stats['Euclid_calls']+=n
        stats['degree_reductions']+=n*(2*i)
        stats['retained_pairs']+=n*k
    for _ in range(2*i):
        # A leading zero is removed without using the other row.
        # When a declared degree reaches 0, keep that row in place.
        pick=(da==0)|((db>0)&(a[0]!=0)&((b[0]==0)|(da<db)))
        a,b=change(a,b,pick);da,db=change(da,db,pick);u,v=change(u,v,pick)
        assert np.all((da>0)&((a[0]==0)|((da>=db)&(b[0]!=0))))
        t=mul(a[0],m.inv[b[0]])
        a[:-1]=a[1:]^mul(t,b[1:]);a[-1]=0
        u=shift(u^mul(t,v),k)
        da=da-1
    # Sum of row degrees is now one. One declared constant has been
    # kept throughout. If zero, the other row is an actual nonzero
    # constant of declared degree one. Never eliminate against a unit.
    assert (da+db==1).all()
    pick=da!=0
    a,b=change(a,b,pick);u,v=change(u,v,pick)
    zero=a[0]==0
    assert not (zero&(b[0]!=0)).any()
    value=np.where(zero,b[1],a[0])
    assert value.all()
    if stats is not None:stats['other_row']+=int(zero.sum())
    z=mul(m.inv[value],np.where(zero,shift(v,k),u))
    if k==requested:return z
    out=blank(2*requested,n);out[:2*k]=z
    return out


def independent(q):
    # Synthetic homogeneous pairs. X+c never divides F=(X+c)^s+b.
    # G=(X+c)^(i-1). Check independently by direct polynomial division.
    shifts=(0,13) if q else (0,1,2,13,17,257,1000,4095)
    results=Counter()
    for i in range(1,36):
        n=(i+1)*len(shifts)
        s=np.tile(np.arange(i+1,dtype=np.int32),len(shifts))
        c=np.repeat(np.asarray(shifts,dtype=np.int32),i+1)
        v=blank(i+1,n);v[0]=1
        f=blank(i+1,n);f[0]=1
        for r in range(1,i+1):
            if r==i:g=v[:-1].copy()
            v[1:]=v[:-1]^mul(v[1:],c);v[0]=mul(v[0],c)
            f[:,s==r]^=v[:,s==r]
        f[0,~to_pair(f).any(0)]^=3
        assert to_pair(f).any(0).all()
        w=(i+1)//2
        a=short(f,g,w,results);eq(a,residue(f,g,w))
        assert not (a*(np.arange(len(a))[:,None]>=s[None,:])).any()
        numerator=br.prod(br.timesq(g),a);numerator[0]^=1
        for k,idx in ref.indexed(s):
            work=numerator[:,idx];div=f[:k+1,idx]
            for t in range(len(work)-1,k-1,-1):
                top=mul(work[t],m.inv[div[-1]])
                if t-k>i:assert not top.any()
                work[t-k:t+1]^=mul(top,div)
            assert not work.any()
        for k in sorted({1,w,w+2}):
            reduced=decode(truncate(a,k))
            eq(short(f,g,k),reduced)
        results['distinct_degree_pairs']+=i+1
        results['tests']+=n
    return dict(results)

def main():
    q='--fast' in sys.argv
    ex=independent(q)
    print('VERIFIED direct synthetic division',ex,flush=True)
    refdoc=read(ROOT23/'receipts'/'projection.json')['VERIFIED']
    out={}
    base.residue=short
    for name,src in raw_sources(q):
        if q and name in ('directed','synthetic'):src=src[::5]
        sig={k:hashlib.sha256() for k in ('raw','FG','restored','padding')}
        a=Counter();b=Counter()
        for start in range(0,len(src),4096):
            raw=src[start:start+4096,:70].T.astype(np.int32)
            f,g,used,log=base.forward(raw)
            restored,pad,rlog=base.reverse(f,g)
            eq(raw,restored);eq(pad,35-used)
            a.update(log);b.update(rlog)
            for k,v in zip(sig,(raw,np.vstack((f,g)),restored,pad[None,:])):
                sig[k].update(m.j.canonical_bytes(v))
        marks={k:v.hexdigest() for k,v in sig.items()}
        other=refdoc['cohorts'][name]
        if not q:
            assert marks==other['hashes']
            for side,current in [('forward',a),('backward',b)]:
                prev=other[side]
                assert current['degree_reductions']==prev['degree_reductions']-prev['Euclid_calls']
                assert current['retained_pairs']<=prev['retained_pairs']
                for key in prev:
                    if key not in ('degree_reductions','retained_pairs'):assert current[key]==prev[key]
        out[name]=dict(rows=len(src),forward=dict(a),backward=dict(b),hashes=marks,failed=0)
        print('VERIFIED',name,len(src),dict(a),flush=True)
    if q:return
    assert sum(x['rows'] for x in out.values())==103732
    finish23('short',dict(cohorts=out,rows=103732,word_boundary_F=71,word_boundary_bits=852,
             synthetic=ex,scope='Two rescaled short residues, no extra saved remainder or external control. Word tests only.'),
             ['gate construction, coherent branching, phase and extra workspace','cost of all companion and readout operations','qualification'])
if __name__=='__main__':main()
