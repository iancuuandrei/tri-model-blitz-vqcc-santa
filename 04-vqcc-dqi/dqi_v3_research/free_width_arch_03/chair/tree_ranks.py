# SPDX-License-Identifier: Apache-2.0
"""A universal rank witness over possible ancestor tail layouts. A fixed
affine readout of all named words within a node is the only restriction."""
from common import *
from gauge_tree import ag,pair,optimum
def normal_path(src):
    # Filter by the actual transition rules, with no supplied degree oracle.
    s=src[99000:102400].T.astype(np.int32)
    N=s.shape[1];z=blank(71,N);sel=np.zeros(N,bool)
    for ids,n,d,p1,q,e in packets(s):
        if len(q)==18:z[:,ids]=ag.encode(d,q,e);sel[ids]=True
    idx=np.flatnonzero(sel);z=z[:,idx]
    hist={18:z}
    for l in range(18,35):
        d,q,e=ag.decode(z,l)
        live=e[0]!=0
        idx=idx[live]
        for j in hist:hist[j]=hist[j][:,live]
        z=ag.encode(*ag.forward(d[:,live],q[:,live],e[:,live],1))
        hist[l+1]=z
    n=min(len(idx),2500)
    assert n>=2300
    return (idx[:n]+99000).astype('<u4'),{k:v[:,:n].astype('<u2') for k,v in hist.items()}
def linear_forms(x):
    y=x^x[:,:1]
    bits=(y[:,None,:]>>np.arange(12,dtype=np.uint16)[None,:,None])&1
    packed=np.packbits(bits.reshape(-1,x.shape[1]),axis=1,bitorder='little')
    return [int.from_bytes(v.tobytes(),'little') for v in packed]
def append(basis,X):
    for v in linear_forms(X):
        while v:
            i=v.bit_length()
            if i not in basis:basis[i]=v;break
            v^=basis[i]
def witness(hist):
    result=[];first_fail=None
    for k in range(19,35):
        core=hist[k][:2*k+1]
        base={};append(base,core)
        ref=len(base)
        assert ref==(2*k+1-int(k==19))*12,(k,ref)
        for i in range(18,k):
            # Each physical suffix pair at its absolute index >=k belongs to
            # one of these full states at a level at most i. Include ALL variants.
            append(base,hist[i][2*k+1:])
            h=hist[i][2*i+1:2*k+1]
            trial=base.copy();append(trial,h)
            expected=ref+(i-17)*24*(35-k)+24*(k-i)
            loss=expected-len(trial)
            if loss and first_fail is None:first_fail=(i,k,loss)
            # Even without full rank, passing to any subset loses at most
            # the number of linear dependencies in the larger matrix.
            r=ref+24*(35-k)+24*(k-i)-loss
            result.append(dict(i=i,k=k,t=k-i,union_rank=len(trial),union_expected=expected,
                loss=loss,any_route_at_least=r))
    return result,first_fail
def bounded(rows,q):
    ranks={(a['i'],a['k']):a['any_route_at_least'] for a in rows}
    opt={(i,i+1):(0,1,None) for i in range(18,35)}
    for t in range(2,18):
        for i in range(18,36-t):
            b=i+t
            terms=[]
            for k in range(i+1,b):
                if ranks[i,k]>q:continue
                l=opt.get((i,k));r=opt.get((k,b))
                if l is None or r is None:continue
                terms.append((l[0]+r[0]+pair(i,k,b),l[1]*r[1],k))
            if terms:
                val,_,k=min(terms)
                opt[i,b]=(val,sum(c for _,c,_ in terms),k)
    out=opt.get((18,35))
    if not out:return None
    tariff,count,_=out
    T=2*(28725+42*tariff)
    return dict(Q=q,allowed_trees=count,tail_each=tariff,T=T,whole_B=whole3(T,q),margin_300=budget3(q)-T)
def main():
    src=source()
    idx,hist=normal_path(src)
    rows,bad=witness(hist)
    print('VERIFIED ancestor incidence',len(idx),'first dependency',bad,'max',max(z['union_expected'] for z in rows),
            'min for t>=2',min(z['any_route_at_least'] for z in rows if z['t']>=2),flush=True)
    family=[bounded(rows,q) for q in range(889,1151)]
    family=[i for i in family if i is not None]
    best=min(family,key=lambda z:z['whole_B'])
    p=bounded(rows,889)
    print('PROJECTED',p,best,'dependencies',[(r['i'],r['k'],r['loss']) for r in rows if r['loss']][:10],flush=True)
    assert len(rows)==136
    done3('tree_ranks',dict(source_hash=sha(src),active=len(idx),idx_hash=sha(idx),row_hashes={str(k):sha(x) for k,x in hist.items()},
        first_dependency=bad,rows=rows,max_union_expected=max(r['union_expected'] for r in rows),
        scope='All normal 18..35. Simultaneous fixed affine access to the scaled output pair, the intact suffix, and the consumed input residual in the same cut. Arbitrary nonlinear or sequential reads are not bounded.'),
        dict(price_rule='Only enforce the access witness, grant all other controls, hidden state, arithmetic realization and DQ to DN for free.',
        at_889=p,best=best,grid=[d for d in family if d['Q']==889 or d['Q']%12==0 or d['Q']==1150],
        net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
