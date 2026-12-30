# SPDX-License-Identifier: Apache-2.0
"""Unit windows with absorbing zeros. Run python -I -B ..\guard.py check.py.
All gates are local. Controls at window entry and inter-window transfers are external.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import five as j
import hashlib, json
from chart import pack, equal, axpy, hold, powrow, vdm
from pivot import g, add, xorprod, payprod, zero, inv_into
from pivot_scale import norm_on, norm_off, conjugate
import mask3
import nine
pa, ag, np = nine.pa, j.ag, j.np
C, N = 852, 103078
WORDS, WIRE = nine.wire_layout()
STOPS = (18,) + j.CUTS + (35,)
HERE = Path(__file__).resolve().parent
assert STOPS == nine.stops

def counts(bits):
    return {k:int(np.count_nonzero(bits[s])) for k,s in j.COHORTS.items()}

def bit(v):
    return int.from_bytes(np.packbits(v,bitorder="little").tobytes(),"little")

def loc(m,end):
    d,q,e = WIRE[m]
    return [r[0]//12 for r in [d[0]] + [x for t in zip(d[1:],q) for x in t] + e[:2*(end-m)]]

def describe():
    # Independent reference, from the entire residual. A zero first word
    # alone is never taken as evidence that the full residual is zero.
    lev = np.zeros(N,np.int32)
    gap = np.zeros(N,np.int32)
    stopped = np.zeros(N,bool)
    stat = {k:np.zeros((4,N),bool) for k in j.CUTS}
    hs = hashlib.sha256()
    for pos,v in j.batches5():
        l = v["level"]
        lev[pos:pos+len(l)] = l
        ix = np.flatnonzero(l>0)
        d,q,e = (v[a][:,ix] for a in ("d","q","e"))
        for m in range(18,36):
            if not len(ix):break
            assert np.all(l[ix]>=m)
            if m in j.CUTS:
                h,n = 2*(m-18),j.WIDTH[m]
                j.eq(e[:n],v["Y"][h-8:h-8+n,ix])
            if m==35:break
            done = e[0]==0
            j.eq(done,l[ix]==m)
            if done.any():
                ids = ix[done]
                z = e[:,done]
                h0 = j.first(z)
                passed = h0==len(z)
                gap[pos+ids[~passed]]=h0[~passed]+1
                ids=ids[passed]
                stopped[pos+ids]=True
                if len(ids):
                    # At a genuine stop, every remaining high coefficient
                    # of the ACTUAL denominator times the original E is zero.
                    a = d[:,done][:,passed]
                    high = j.prod(a,v["e"][:,ids])[2*(m-18):34]
                    assert not high.any()
                    hs.update(j.canonical_bytes(high))
                    for k in j.CUTS:
                        if k<=m:continue
                        h,n=2*(k-18),j.WIDTH[k]
                        T=v["e"][h:h+n,ids]
                        stat[k][0,pos+ids]=True
                        stat[k][1,pos+ids]=T.any(axis=0)
                        stat[k][2,pos+ids]=T[0]!=0
                        stat[k][3,pos+ids]=(T[0]==0)&(T[1]!=0)
            ix = ix[~done]
            if not len(ix):break
            od,oq,oe = (a[:,~done] for a in (d,q,e))
            d,q,e = ag.forward(od,oq,oe,1)
            j.eq(d,j.prod(v["f"][m-18][:,ix],od)^j.sh(oq,2))
            j.eq(q,od)
    assert ((lev==0).astype(int)+(lev==35)+stopped+(gap>0)==1).all()
    ref=j.rec5("route")["VERIFIED"]
    assert j.sha(j.bank())==ref["hash"]
    for k in range(21,36):
        for tag,num in counts(lev>=k).items():assert num==ref["counts"][tag][str(k)]
    ans=dict(samples=counts(lev>=0),outside=counts(lev==0),complete=counts(lev==35),
             zero_suffix=counts(stopped),first_nonunit=counts(gap>0),
             skip_length={str(h):counts(gap==h) for h in np.unique(gap) if h},
             degree={str(m):dict(zero=counts((lev==m)&stopped),skip=counts((lev==m)&(gap>0)))
                     for m in range(21,35)},high_zero_sha=hs.hexdigest(),by_cut={})
    for k,flags in stat.items():
        ans["by_cut"][str(k)]={name:counts(val) for name,val in zip(
            ("stopped_before","raw_T_occupied","first_word_nonzero","zero_then_nonzero"),flags)}
    print("SPLIT",ans["zero_suffix"],ans["first_nonunit"],ans["complete"],flush=True)
    return lev,gap,ans

def reference(first,end,admit,lev):
    # For first=25,end=26 test the leading edge, leaving both other
    # join output words parked. All disabled joins retain their occupied T.
    x = j.live(18).copy()
    y = x.copy()
    packets = {m:np.zeros(N,np.uint16) for m in range(first,end+1)}
    for pos,v in j.batches5():
        l=v["level"]
        ix=np.flatnonzero(admit[pos:pos+len(l)])
        if not len(ix):continue
        u=j.subset(v,ix)
        if first==18:
            d,q,e=u["d"],u["q"],u["e"][:2*(end-18)]
        else:
            assert (u["level"]>=first).all()
            d,q,T,Y=j.site(u,first)
            j.eq(T,x[np.ix_(pos+ix,loc(first,35)[2*first+1:2*first+1+len(T)])].T)
            e=Y[:2*(end-first)]
            if 2*(end-first)<len(Y):
                more=loc(first,35)[2*end+1:2*first+1+len(Y)]
                x[np.ix_(pos+ix,more)]=Y[len(e):].T
                y[np.ix_(pos+ix,more)]=Y[len(e):].T
        ix=pos+ix
        at=loc(first,end)
        x[np.ix_(ix,at)]=ag.encode(d,q,e).T
        y[np.ix_(ix,at)]=ag.encode(d,q,e).T
        packets[first][ix]=j.I[d[0]]
        for m in range(first,end):
            active=e[0]!=0
            j.eq(active,lev[ix]>m)
            ix=ix[active]
            if not len(ix):break
            d,q,e=ag.forward(d[:,active],q[:,active],e[:,active],1)
            packets[m+1][ix]=j.I[d[0]]
            y[np.ix_(ix,loc(m+1,end))]=ag.encode(d,q,e).T
    j.eq(x[~admit],y[~admit])
    for m in packets:
        j.eq(packets[m]!=0,admit & (lev>=m))
    return x,y,packets

# One bit of x*u is the entire Boolean c when u=c/x and x!=0 if c=1.
# Use that quadratic form to pay the sign of a temporarily measured control.
basis=1<<np.arange(12,dtype=np.int32)
COEFF=[(int(i),int(k)) for i,k in zip(*np.nonzero(j.mul(basis[:,None],basis[None,:])&1))]
def forget_control(s,x,u):
    mid=s.hmr(C,release=False)
    for i,k in COEFF:s.pay_cz(mid[0],x[i],u[k])
    s.settle(mid)

def make_and_select(s,a):
    # Same 69-T tower as mask3. Test the already masked GF(8) word.
    n=norm_on(s,a,12)
    b=norm_on(s,n,6)
    r,drop=inv_into(s,b)
    h=s.alloc(3)
    for src,dst in zip(r,h):s.ccx(C,src,dst)
    valid=s.alloc()
    zero(s,h,valid);s.x(valid)
    w=conjugate(s,n,h)
    ms=s.hmr(h)
    for src,k in zip(r,ms):s.pay_cz(k,C,src)
    s.settle(ms)
    drop();norm_off(s,n,b);norm_off(s,a,n)
    t=conjugate(s,a,w);norm_off(s,t,w)
    return t,valid

def guarded_high(s,d,q,a,b,u,t):
    # Adapted from the Apache-2.0 astra_pivot high interpolation.
    # L is zero even when u is live and a=0. Park an arbitrary b on
    # that subspace for the duration of M, including the M sign.
    L=s.alloc(12)
    xorprod(s,u,a,L)
    add(s,a,t)
    ms=s.hmr(a,release=False)
    payprod(s,d[0],L,ms)
    s.x(C)
    for bit,sign in zip(t,ms):s.pay_cz(sign,C,bit)
    s.x(C);s.settle(ms)
    xorprod(s,L,d[1],b)
    pa.on_bypass(s,b,t)
    M=a
    xorprod(s,u,b,M)
    count=len(q);mat=vdm(count+1)
    for point in range(1,count+1):
        assert mat[point][0]==0
        axpy(s,M,L,point)
        y,close=hold(s,d[1:],powrow(point,count))
        ag.spread(s,L,y,q,mat[point][1:])
        close()
        axpy(s,M,L,point)
    ms=s.hmr(M,release=False);payprod(s,u,b,ms);s.settle(ms)
    pa.on_bypass(s,b,t)
    ag.spread(s,L,d[1],[b]+q,mat[0])
    xorprod(s,d[0],L,a)
    ag.erase_product(s,u,a,L)
    add(s,a,t)
    pa.on_bypass(s,a,t)

def guarded_edge(s,d,q,e,held,back):
    # Input p,x,u=p/x,a,b. Output p,x,new_a,new_b,t=r/new_a;
    # p is left in the interface, even when r=0. Handle arbitrary b.
    a,b=e
    if back:
        t=held
        u=mask3.make(s,d[0])
        forget_control(s,d[0],u)
        zero(s,t,C);s.x(C)
    else:
        u=held
        t,valid=make_and_select(s,a)
        forget_control(s,d[0],u)
        s.swap([C],[valid]);s.release(valid)
    def exchange():
        v=s.alloc(12)
        ag.times_square(s,t,b,v)
        pa.pair_move(s,t,a,b,v)
        pa.erase_y(s,t,b,v)
    if not back:exchange()
    guarded_high(s,d,q,a,b,u,t)
    if back:exchange()
    forget_control(s,a,t)
    zero(s,u,C);s.x(C)
    if back:
        mask3.clear(s,a,t)
        return u
    mask3.clear(s,d[0],u)
    return t

def test(first,end,lev,gap,guarded=False):
    enter=lev>=(21 if first==18 else first)
    skip=enter & (lev<end) & (gap>0)
    admit=enter if guarded else (enter & ~skip)
    x,y,packets=reference(first,end,admit,lev)
    F=bit(admit)
    s=g.ExactGateSim(pack(x.T)+[F],N,36,853);before=s.v.copy()
    def check(m,h):
        if m in (18,35):assert h is None
        else:
            assert len(h)==12
            equal(s,[h],packets[m][None,:])
        assert s.v[C]==F and not s.hmr_targets
        assert s.live==853+(12 if h is not None else 0)
    def run(h,back):
        result={}
        for m in (range(end-1,first-1,-1) if back else range(first,end)):
            d,q,e=WIRE[m]
            e=e[:2*(end-m)]
            st=s.t_count()
            if guarded:
                assert end==first+1
                h=guarded_edge(s,d,q,e,h,back)
            elif m+1==end:
                h=nine.edge(s,d,q,e,h,m==34,back)
            else:
                h,_=pa.step(s,d,q,e,h,m==18,False,back)
            check(m if back else m+1,h)
            result[str(m)]=s.t_count()-st
        return h,result
    h=None if first==18 else mask3.make(s,WIRE[first][0][0])
    check(first,h);setup=s.t_count()
    h,fw=run(h,False)
    equal(s,WORDS,y.T)
    ops,mid,ft=s.ops.copy(),s.next_mid,s.t_count()
    ph=ag.phase_probe(s,853)
    if h is not None:
        for i in h[::3]:
            s.z_ext(i,s.one);ph^=s.v[i]
    after=s.ops.copy()
    h,bw=run(h,True)
    check(first,h);equal(s,WORDS,x.T)
    start=s.t_count()
    if h is not None:mask3.clear(s,WIRE[first][0][0],h)
    release=s.t_count()-start
    assert (setup,release)==((0,0) if first==18 else (69,39))
    r=ag.measurement(s,before,ph,ops,mid,N,ft,s.t_count()-ft,after)
    assert r["peak_Q"]==889
    if guarded:
        ref=42*(first+1)+354
        assert (sum(fw.values())-ref,sum(bw.values())-ref)==(37,46),(ref,fw,bw)
    else:
        ref=j.rec4("compact")["VERIFIED"]["segments"][str(first)]
        assert fw==ref["leaf_forward"] and bw==ref["leaf_return"]
    r.update(first=first,end=end,row_forward=fw,row_return=bw,
             setup_T=setup,release_T=release,admitted=counts(admit),bypassed=counts(~admit),
             first_gap=counts(skip),excluded_gap=counts(enter & ~admit),
             zero_continuation=counts(admit & (lev<end) & (gap==0)),
             completed=counts(lev>=end),input_sha=j.sha(x),output_sha=j.sha(y),
             initial_packet_sha=j.sha(packets[first]) if first!=18 else None,
             final_packet_sha=j.sha(packets[end]) if end!=35 else None)
    if guarded:r.update(ordinary_reference_each_T=ref,extra_forward_T=37,extra_return_T=46)
    print("GATES",first,end,guarded,sum(fw.values()),sum(bw.values()),r["sign_lane_pairs"],
          int(admit.sum()),int(skip.sum()),flush=True)
    return r

def write(file,data):
    (HERE/file).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")

def main():
    lev,gap,scope=describe()
    prev=pa.rcpt,pa.unrcpt
    try:
        pa.rcpt,pa.unrcpt=mask3.make,mask3.clear
        robust=test(25,26,lev,gap,True)
        rows={str(a):test(a,b,lev,gap) for a,b in zip(STOPS,STOPS[1:])}
    finally:
        pa.rcpt,pa.unrcpt=prev
    ff,rr=(sum(sum(x[k].values()) for x in rows.values()) for k in ("row_forward","row_return"))
    assert (ff,rr)==(30672,30756)
    all_signs=sum(x["sign_lane_pairs"] for x in rows.values())
    assert all_signs==565279752
    guards=sum(x["excluded_gap"]["all"] for x in rows.values())
    assert guards==int((gap>0).sum())
    local=dict(rows_forward_T=ff,rows_return_T=rr,separate_setup_release_T=8*108,
               signs_all_windows=all_signs,signs_guarded_edge=robust["sign_lane_pairs"],
               max_local_Q=max(x["peak_Q"] for x in [*rows.values(),robust]),
               errors=0,excluded_gap_events=guards,guarded_edge_delta_T=[37,46],
               guarded_edge_location=[25,26],zero_suffix=scope["zero_suffix"],
               first_nonunit=scope["first_nonunit"],complete=scope["complete"],outside=scope["outside"])
    v=dict(scope="Nine separate local windows and a separate 25 to 26 edge. All 71 words checked. No measured bridge or selector source.",
           summary=local,classification=scope,windows=rows,guarded_edge=robust,
           control_phase_bilinear_terms=len(COEFF),route_sha=j.sha(j.bank()),
           source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    missing=["Preparation and reversible replacement of window admission bits",
             "Actual left-degree and skip paths, including a nonzero residual after a zero pivot",
             "Eight in-place joins and preservation of the live reciprocal in them",
             "Guarded edge does not transport the two remaining words at width four",
             "Global phases, scale, export, terminal and total charged cost"]
    proj=dict(build=False,net_saving=None,new_score=None,charged_T=None,complete_Q=None,
              ordinary_row_remask_T=0,
              scope="No separate packet flip on genuine zero extensions given the old admission bit until the reverse row. This is not a free replacement of that bit.",
              separate_flip_reference_T=2*69,guarded_local_overhead_T=37+46,
              missing=missing)
    write("receipt.json",dict(VERIFIED=v,PROJECTED=proj))
    write("handoff.json",dict(track="astra_cuts",scope=v["scope"],verified=local,
          projected=proj,missing=missing,build=False,net_saving=None))
    print("VERIFIED",local,flush=True)

if __name__=="__main__":main()

