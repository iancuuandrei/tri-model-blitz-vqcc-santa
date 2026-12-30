# SPDX-License-Identifier: Apache-2.0
"""A raw-suffix chart. On ordinary active steps only two coefficients
of the modular offset are used. The reference offset constructor computes
a full modular reciprocal; that cost cannot be ignored in a proposal."""
from common import *
from gauge_tree import ag
from pivot_scale import expected
def offset(d,q,n):
    # In X=1/z, D is monic, Q is normalized, z is used for all packets.
    # Return reverse_{m-1}(t * X^(2m) * Q^-1 mod D), truncated to n.
    m=len(q)
    if not m:return blank(n,d.shape[1])
    t=d[0];D=mul(d,I[t]);Q=mul(q,t)
    N=front.flip(D[::-1],Q[::-1])
    # Multiply by X modulo the monic D exactly 2m times. Even D(0)=0
    # in the reversed coordinates requires no special case.
    p=N.copy()
    for _ in range(2*m):
        top=p[-1].copy()
        p[1:]=p[:-1]
        p[0]=0
        p^=mul(D[:0:-1],top)
    return mul(cut(p[::-1],n),t)
def predict(d,q,raw,n):
    out=prod(d,raw[:n])[:n]^offset(d,q,n)
    return out
def invert(d,q,e):
    return ag.solve(e^offset(d,q,len(e)),d,len(e))
def run(src):
    h=Hs('frame_sha','final_DQ_sha','retained_scale','gauge_normal')
    stats=collections.Counter();signals=collections.Counter()
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        z=blank(70,s.shape[1]);live=np.ones(s.shape[1],bool)
        for ids,_,d,_,q,e in packets(s):
            m=len(q);raw=s[2*m:,ids]
            w[:,ids]=ag.encode(d,q,raw);lev[ids]=m
            z[:,ids]=join(d,q,e)
            eq(predict(d,q,raw,len(raw)),e)
        before=w.copy();initial=lev.copy()
        for m in range(35):
            ix=np.flatnonzero(live&(lev==m))
            if not len(ix):continue
            d,q,raw=ag.decode(w[:,ix],m)
            # Reference implementation computes the whole short tail in order
            # to check termination. The mathematical pivot only reads the
            # first 2h words, and a terminal branch must clear all live words.
            e=predict(d,q,raw,len(raw));rem=35-m
            for j,sel in groups(first(e[:rem])):
                ids=ix[sel];D=d[:,sel];Q=q[:,sel]
                if j==rem:
                    assert not e[:,sel].any()
                    w[1+2*m:,ids]=e[:,sel]
                    live[ids]=False
                    stats['terminal_cleanups']+=len(ids)
                    stats['nonzero_raw_terminal']+=pop(raw[:,sel].any(axis=0))
                    continue
                t=j+1
                A,B,T=ag.forward(D,Q,e[:2*t,sel],t)
                assert not len(T)
                w[:1+2*(m+t),ids]=ag.encode(A,B,T);lev[ids]+=t
                stats['jump_'+str(t)]+=len(ids)
                if t==1:
                    stats['linear_offset_pairs']+=len(ids)
                    stats['nonzero_offsets']+=pop((e[:2,sel]^prod(D,raw[:2,sel])[:2]).any(axis=0))
                    signals['m'+str(m)]+=len(ids)
        final=ag.unscale(w)
        degree_out=degree_code(final[1:]);eq(degree_out,lev)
        w=ag.unscale(final,True)
        # Reconstitute the true raw high tail of each terminal rational series.
        for m,sel in groups(degree_out):
            if m==35:continue
            d,q,e=ag.decode(w[:,sel],m)
            assert not e.any()
            w[1+2*m:,sel]=invert(d,q,e)
        # A reverse step restores only the raw slots consumed in that step,
        # without reading the restored higher raw slots.
        for m in range(35,18,-1):
            ids=np.flatnonzero(degree_out==m)
            if not len(ids):continue
            a,b,zero=ag.decode(w[:1+2*m,ids],m)
            for s0,sel in groups(first(b)):
                t=s0+1;assert t<=m
                J=ids[sel]
                d,q,e=ag.backward(a[:,sel],b[:,sel],zero[:,sel],t)
                raw=invert(d,q,e)
                w[:1+2*m,J]=ag.encode(d,q,raw)
                degree_out[J]-=t
        eq(w,before);eq(degree_out,initial)
        for digest,x in zip(h.values(),(z,final[1:],final[:1],final)):
            digest.update(canonical_bytes(x))
        if not pos:print('VERIFIED raw',len(src),dict(stats),flush=True)
    return dict(rows=len(src),stats=dict(stats),by_degree=dict(signals),**hexes(h),value_errors=0,reverse_errors=0)
def price():
    # m=18: d0=1 hence only d1*x. All later ordinary pivots have
    # two scaled diagonal products and one off-diagonal product.
    ordinary=1+3*16
    row_T=rec3('pivot_scale')['PROJECTED']['rows_and_edges_T_each']
    prefix=2*(row_T+ordinary*42)
    # The raw S tail comes directly from the left cut. Do NOT charge 4284 for E.
    def threshold(goal):
        deficit=budget3(889,goal)+4284-prefix
        return dict(goal=goal,room_T=deficit,per_direction_products_strict=math.ceil(deficit/84)-1,mean_per_step=deficit/(84*17))
    schoolbook=sum(2*m*m for m in range(18,35))
    return dict(ordinary_pivot_products_each=ordinary,rows_and_local_T_both=prefix,
        conditional_without_offsets_B=whole3(prefix-4284),thresholds=[threshold(b) for b in (300,290)],
        literal_Horner_only_products_each=schoolbook,explicit_reference_feasible=False,
        excludes='No modular offsets included in the projection. No terminal prediction, alignment, alternate paths, classical scale transport through S3, or Q to N. Horner alone disqualifies this implementation.',
        complete_Q=None,new_score=None,net_saving=None,build=False)
def main():
    src=source()
    table={};ref=read(HERE3/'astra_gauge'/'receipt.json')['VERIFIED']['cohorts']
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        y=run(x);table[name]=y
        if '--fast' in sys.argv and name=='weighted':continue
        for p,q in (('frame_sha','frame_sha'),('final_DQ_sha','final_DQ_sha'),('retained_scale','gauge_sha'),('gauge_normal','normal_with_scale_sha')):
            assert y[p]==ref[name][q],(name,p,q)
    z=price();print('PROJECTED raw',z)
    if '--fast' in sys.argv:return
    done3('raw',dict(scope='Word-only alternative with original high moments as live inputs. Unlike a conversion of the E chart, this needs no E at the left exit.',weighted=102400,historical=14,source_hash=sha(src),cohorts=table),
        z)
if __name__=='__main__':main()
