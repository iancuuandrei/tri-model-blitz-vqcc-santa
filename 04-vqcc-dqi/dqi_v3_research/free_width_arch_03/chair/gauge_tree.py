# SPDX-License-Identifier: Apache-2.0
"""A complete word-level recursive application of reciprocal-scale rows.
At an internal split only the rightmost untouched tail is modified.
The correction is a function of the LEFT OUTPUT ALONE, including gaps."""
from common import *
from astra_gauge import check as ag
from functools import cache
def pair(i,k,b):
    n=2*(b-k)
    numerator=n+min(k,2*(b-i)-1)
    denominator=tri(n,i) if i==18 else n+min(i,n-1)
    return numerator+denominator
@cache
def optimum(i,b,penalty=0):
    if b==i+1:return (0,1,1,None)
    total=0;ways=0;val=math.inf;pick=None
    for k in range(i+1,b):
        x,l,a,_=optimum(i,k,penalty)
        y,r,c,_=optimum(k,b,penalty)
        w=x+y+pair(i,k,b)+penalty*(k-i)
        total+=a*c
        if w<val:val=w;ways=0;pick=k
        if w==val:ways+=l*r
    return val,ways,total,pick
def schedule(i=18,b=35,fee=0):
    _,_,_,k=optimum(i,b,fee)
    if k is None:return []
    return schedule(i,k,fee)+[dict(i=i,k=k,b=b,consumed=2*(k-i),residual=2*(b-k),
            tariff=pair(i,k,b))]+schedule(k,b,fee)
def projections():
    legacy=ag.best('joined')
    assert legacy['min_products_each']==403
    rows=rec3('pivot_scale')['PROJECTED']['rows_and_edges_T_each']
    assert rows==28725
    original=read(HERE3/'astra_gauge'/'receipt.json')['PROJECTED']['each_T']['gauge_rows_and_edges']
    raw,n,c,_=optimum(18,35)
    assert c==35357670 and raw==257
    terms=schedule();assert sum(a['tariff'] for a in terms)==raw
    def score_for(price):
        return dict(T=price,B=whole3(price),margin_290=budget3(889,290)-price,margin_300=budget3()-price)
    sens=[]
    for f in range(10):
        total,how,_,_=optimum(18,35,f)
        edge=schedule(fee=f)
        sens.append(dict(fee_per_recovered_step=f,accepted=total,number_of_steps=sum(a['k']-a['i'] for a in edge),
            price=score_for(2*(rows+42*total)),minimizers=how))
    return dict(binary_trees=c,minimizers=n,schedule=terms,tail_products_each=raw,
            pivots_and_rows_each_T=rows,preceding_partition_products_each=403,
            new_pivot=score_for(2*(rows+42*raw)),old_pivot=score_for(2*(original+42*raw)),sensitivity=sens)
def peel(a,b,e,lo):
    # Input is the output of the left subtree, ending at an arbitrary
    # last normal degree. Recover the old rows and left prefix locally.
    depth=len(b)
    todo=[(np.arange(e.shape[1]),a,b,e)]
    while todo:
        ix,d,q,h=todo.pop()
        if len(q)<=lo:
            yield ix,d,q,h
        else:
            for j,sub in groups(first(q)):
                assert j<len(q)
                todo.append((ix[sub],*ag.backward(d[:,sub],q[:,sub],h[:,sub],j+1)))
def transfer(z,lev,lo,k,b,back,stats=None):
    n=2*(b-k)
    for m,sel in groups(lev):
        if m<=lo:continue
        ix=np.arange(len(lev))[sel]
        A,B,V=ag.decode(z[:2*k+1,sel],m)
        for sub,D,Q,H in peel(A,B,V,lo):
            J=ix[sub];i=len(Q);T=z[2*k+1:2*b+1,J]
            # H has length 2(k-i); the possibly nonempty V has length 2(k-m).
            # Subtract both boundary terms. Only a fixed n-word slot changes.
            assert len(H)==2*(k-i) and len(V)==2*(k-m) and m>i
            a=A[:,sub]
            wrap=cut(prod(a,H)[len(H):],n)
            if len(V):wrap^=cut(prod(D,V[:,sub])[len(V):],n)
            p,r=(D,a) if back else (a,D)
            z[2*k+1:2*b+1,J]=ag.solve(prod(p,T)[:n]^wrap,r,n)
            if stats is not None:
                stats['block_actions']+=len(J)
                stats['nonempty_subtail']+=len(J) if len(V) else 0
                stats['old_degree_below_threshold']+=len(J) if i<lo else 0
                stats['nonzero_boundary']+=pop(wrap.any(axis=0))
                stats['peel_orders']+=(m-i)*len(J)
def leaf(z,lev,b,back,stats):
    if back:
        ids=np.flatnonzero(lev==b)
        if not len(ids):return
        a,q,e=ag.decode(z[:2*b+1,ids],b)
        assert not len(e)
        for s,sel in groups(first(q)):
            assert s<b
            ix=ids[sel]
            z[:2*b+1,ix]=ag.encode(*ag.backward(a[:,sel],q[:,sel],e[:,sel],s+1))
            lev[ix]=b-s-1
    else:
        for i,sel in groups(lev.copy()):
            ix=np.arange(len(lev))[sel]
            d,q,e=ag.decode(z[:2*b+1,ix],i)
            h=b-i;assert h>=1
            # This degree is the next one exactly when the preceding h-1
            # residuals vanish and the next coefficient does not.
            sub=np.flatnonzero(first(e[:h])==h-1)
            if not len(sub):continue
            u,v,t=ag.forward(d[:,sub],q[:,sub],e[:,sub],h)
            assert not len(t)
            z[:2*b+1,ix[sub]]=ag.encode(u,v,t);lev[ix[sub]]=b
            stats['jump_'+str(h)]+=len(sub)
def visit(z,lev,i,b,back,stats):
    if i+1==b:return leaf(z,lev,b,back,stats)
    k=optimum(i,b)[-1]
    if back:visit(z,lev,k,b,True,stats)
    else:visit(z,lev,i,k,False,stats)
    transfer(z,lev,i,k,b,back,None if back else stats)
    if back:visit(z,lev,i,k,True,stats)
    else:visit(z,lev,k,b,False,stats)
def run(src):
    hist=collections.Counter()
    hs=Hs('frame_sha','final_DQ_sha','retained_scale','gauge_normal')
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for idx,N,D,P,Q,E in packets(s):
            w[:,idx]=ag.encode(D,Q,E);lev[idx]=len(Q)
        before=w.copy();old=lev.copy()
        visit(w,lev,18,35,False,hist)
        final=ag.unscale(w)
        degree_out=degree_code(final[1:]);eq(degree_out,lev)
        w=ag.unscale(final,True)
        visit(w,degree_out,18,35,True,hist)
        eq(degree_out,old);eq(w,before)
        for h,x in zip(hs.values(),(w[1:],final[1:],final[:1],final)):
            h.update(canonical_bytes(x))
        if not pos:print('VERIFIED tree',len(src),dict(hist),flush=True)
    return dict(rows=len(src),stats=dict(hist),**hexes(hs),forward_errors=0,reverse_errors=0)
def main():
    src=source()
    proof=projections()
    print('PROJECTED recursive',proof['new_pivot'],proof['old_pivot'],proof['minimizers'],flush=True)
    groupset={'directed':extras(),'historical':src[102400:],'weighted':small(src[:102400])}
    out={};ref=read(HERE3/'astra_gauge'/'receipt.json')['VERIFIED']['cohorts']
    for name,x in groupset.items():
        out[name]=run(x)
        if '--fast' in sys.argv and name=='weighted':continue
        a=out[name];q=ref[name]
        for k,r in [('retained_scale','gauge_sha'),('frame_sha','frame_sha'),('final_DQ_sha','final_DQ_sha'),('gauge_normal','normal_with_scale_sha')]:
            assert a[k]==q[r],(name,k,r)
    if '--fast' in sys.argv:return
    assert out['weighted']['stats']['jump_1']==1335199 and out['weighted']['stats']['jump_2']==302
    done3('gauge_tree',dict(scope='Reversible recursive arithmetic on 71-word boundary with a retained scale and classical degree control. The inverse starts at the output and reconstructs every left prefix.',
        source_hash=sha(src),weighted=102400,historical=14,cohorts=out,
        binary_trees=proof['binary_trees'],minimizers=proof['minimizers']),
        dict(**proof,scope='Assumes old boundary operands free, and a bilinear rank tariff for two maps. No charge for left peeling, flow control, normal-to-native export or the survival of the scale through S3.',
            complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
