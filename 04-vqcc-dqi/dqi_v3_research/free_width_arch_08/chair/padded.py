# SPDX-License-Identifier: Apache-2.0
"""One physical projection for every attained degree, even across a jump.
Word components adapted from free_width_arch_06/chair/path35.py.
Physical gates from the local Apache-2.0 studies 01 to 07.
"""
from local8 import *
from path35 import advance,mirror
from involution import emit,recover,end
from hybrid import tri,couple
from rows35 import wire_layout,make,clear,pa,pack,equal
from pivot import bitpack,g
from combined import Combined
from recent import mixed,last
sys.path.insert(0,str(OLD7/'chair'))
from chain import choose,from_exit
CUTS8=tuple(range(9,35,2))
def ranges(x,size=4096):
    for pos,u in pieces(x,size):yield slice(pos,pos+u.shape[1]),u
def into(a,b,e,k):
    # e has length 2h, h=k-m. Its guaranteed leading zeros supply h
    # zero coefficients of the padded A. The other h words must survive.
    m=len(b);n=2*k;h=k-m;N=a.shape[1]
    assert 0<=m<=k and a[0].all() and len(e)==2*h and not e[:h].any()
    if m:
        v=mirror(a,b)
        s=ag.solve(np.vstack((v,blank(m,N),e)),a,n)
        p=m-np.argmax(a[::-1]!=0,axis=0)
        r=np.where(np.arange(m)[:,None]<m-p,s[:m],s[n-m:])
    else:
        r=e[:0];p=np.zeros(N,np.int32)
    return np.vstack((a,e[:h])),np.vstack((e[h:],r)),p
def outof(d,w,m):
    k=len(w);n=2*k;h=k-m
    assert not d[m+1:].any()
    a=d[:m+1];e=np.vstack((d[m+1:],w[:h]));r=w[h:]
    if not m:return a,r,e
    deg=m-np.argmax(a[::-1]!=0,axis=0)
    v=blank(m,a.shape[1])
    for p,ix in groups(deg):
        x=a[:p+1,ix];y=r[:,ix];l=m-p
        assert x[p].all()
        s=blank(n,y.shape[1]);s[:l]=y[:l]
        s[n-p:]=y[l:]
        c=e[:,ix]
        for j in range(n-1,m-1,-1):
            t=c[j-2*m] if j>=2*m else 0
            if p:t=t^np.bitwise_xor.reduce(mul(x[:p],s[j+1-p:j+1][::-1]),axis=0)
            s[j-p]=mul(I[x[p]],t)
        v[:,ix]=prod(x,s[:m])[:m]
    return a,mirror(a,v),e
def join(z,lev,k,back):
    # Logical, not priced. The first 2k+1 words are all that the chart reads.
    counts=collections.Counter();n=2*k+1
    for sl,u in ranges(z[:,:n]):
        for m,ix in groups(lev[sl]):
            a,b,e=ag.decode(u[:,ix],k if back else m)
            if back:
                d,r,x=outof(a,b,m)
                u[:,ix]=ag.encode(d,r,x)
            else:
                d,r,p=into(a,b,e,k)
                counts['rows']+=len(p)
                counts['partial']+=(k>m)*len(p)
                counts['defective']+=pop(p<m)
                counts['zero_degree']+=(m==0)*len(p)
                counts['pending_nonzero']+=pop(e.any(axis=0))
                u[:,ix]=ag.encode(d,r,e[:0])
        z[sl,:n]=u.T
    return dict(counts)
def unpack(s,words,n):
    x=np.zeros((n,len(words)),np.uint16)
    for i,w in enumerate(words):
        for j,b in enumerate(w):
            bits=np.frombuffer(s.v[b].to_bytes((n+7)//8,'little'),np.uint8)
            x[:,i]|=np.unpackbits(bits,bitorder='little',count=n).astype(np.uint16)<<j
    return x
def finish(s,n,live):
    s.check_clean()
    assert s.live==live and not s.hmr_paid and not s.hmr_targets and s.phase==0
    assert s.hmr_checked_lanes==s.next_mid*n
    return dict(rows=n,T=s.t_count(),peak_Q=s.peak,ops=dict(s.ops),HMR=s.next_mid,
                sign_lane_pairs=s.hmr_checked_lanes,failed_values=0,failed_phases=0,unclean_scratch=0)
def projection(z,lev,k,back):
    # Exactly 71 words plus 6 unchanged label bits, no c or supplied packet.
    words,_=wire_layout();a=words[:1]+words[1:2*k+1:2];r=words[2:2*k+1:2]
    v=words[2*k+1:2*k+5]
    n=len(z);tag=bitpack(lev)[:6]
    assert np.all((0<=lev)&(lev<=k))
    s=g.ExactGateSim(pack(z.T)+tag,n,24,858)
    start=sha(z)
    p=make(s,a[0],False)
    equal(s,[p],I[z[:,0]][None,:])
    assert s.t_count()==66 and s.live==870
    def band():tri(s,a[1:],None,a[0],p,v,not back)
    if not back:band()
    couple(s,a[1:],None,r,v)
    if back:band()
    internal=s.t_count()-66
    assert internal==42*(k+12)
    clear(s,a[0],p,False)
    out=unpack(s,v,n)
    for sl,u in ranges(z):
        d,w,h=ag.decode(u,k)
        src,dest=(out[sl].T,h[:4]) if back else (h[:4],out[sl].T)
        # Direct coefficient check with no Vandermonde basis.
        cat=np.vstack((w,src))
        eq(dest,np.stack([np.bitwise_xor.reduce(mul(d,cat[i:i+k+1][::-1]),axis=0) for i in range(4)]))
    z[:,2*k+1:2*k+5]=out
    equal(s,words,z.T);assert s.v[852:858]==tag
    rec=finish(s,n,858)
    assert rec['T']==internal+102 and rec['peak_Q']==882
    return dict(**rec,input_sha=start,output_sha=sha(z),degree_sha=sha(lev.astype(np.uint8)),inside_T=internal)
def process(z,lev,lo,hi,back,stats,mask=None):
    for sl,u in ranges(z):
        ix=slice(None) if mask is None else mask[sl]
        if mask is not None and not ix.any():continue
        w=u[:,ix];y=lev[sl][ix]
        advance(w,y,lo,hi,back,stats)
        u[:,ix]=w;lev[sl][ix]=y;z[sl]=u.T
def prefix(z,lev,back,stats):
    selected=np.zeros(len(z),bool)
    words,steps=wire_layout()
    ids=[r[0]//12 for r in sum(steps[9][:2],[])]
    for sl,u in ranges(z):
        if back:
            sel=from_exit(u,lev[sl])
            a,b,_=ag.decode(u[:,sel],9)
            u[np.ix_(ids,np.flatnonzero(sel))]=np.vstack((a,b))
            z[sl]=u.T
        else:sel=choose(u[1:],9)
        selected[sl]=sel
    if back:process(z,lev,0,9,True,stats,~selected)
    ctrl=bitpack(selected.astype(np.uint16))[0]
    s=g.ExactGateSim(pack(z.T)+[ctrl],len(z),36,853)
    start=sha(z)
    prep=Combined(False)
    t=make(s,steps[9][0][0]) if back else None
    for m in (range(8,-1,-1) if back else range(9)):t=prep.advance(s,steps,m,t,back,9)
    if not back:clear(s,steps[9][0][0],t)
    z[:]=unpack(s,words,len(z));assert ctrl==s.v[852]
    rec=finish(s,len(z),853)
    rec.update(input_sha=start,output_sha=sha(z),control_sha=sha(selected.astype(np.uint16)),active=pop(selected))
    if back:
        lev[selected]=0
        assert not lev.any()
    else:
        for sl,u in ranges(z):
            on=selected[sl]
            u[:,on]=ag.encode(u[ids[:10]][:,on],u[ids[10:]][:,on],u[19:,on])
            z[sl]=u.T
        lev[selected]=9
        stats['jump_1']+=9*pop(selected)
        process(z,lev,0,9,False,stats,~selected)
    return rec
def terminal(z,fast):
    # Exit is logical. Only (D,K) and no input degrees are passed to recover.
    out={}
    for name in (['fast'] if fast else ['weighted','directed','historical']):
        sl=slice(None) if fast else COHORTS[name]
        h=Hs('D_K','pk')
        block=z[sl]
        for sub,u in ranges(block):
            dk=emit(u)
            y=recover(dk);eq(y,u);block[sub]=y.T
            D=mul(dk[:36],I[dk[35]])
            pk=stress.divide(prod(end.P2,dk[36:]),D)[1]
            for f,x in zip(h.values(),(dk,pk)):f.update(canonical_bytes(x))
        out[name]=hexes(h)
        if not fast:
            old=rec7('chain')['VERIFIED']['cohorts'][name]['hashes']
            for key,val in out[name].items():assert val==old[key]
    return out,degree_code(z[:,1:].T)
def select(z,lev,k,back):
    # Reconstruct the ordinary two-step predicate only from the current side.
    flag=np.zeros(len(z),bool)
    for sl,u in ranges(z):
        target=k+2 if back else k
        ix=np.flatnonzero(lev[sl]==target)
        if not len(ix):continue
        d,q,e=ag.decode(u[:2*k+5,ix],target)
        ok=(q if back else e)[0]!=0
        if not ok.any():continue
        _,b,h=(ag.backward if back else ag.forward)(d[:,ok],q[:,ok],e[:,ok],1)
        flag[sl][ix[ok]]=(b if back else h)[0]!=0
    return flag
def pivots(z,lev,k,back,stats):
    # The label and dispatch are word-level at this seam. Exercise both arms
    # of the two-row circuit on genuinely occupied states, including bypass.
    words,steps=wire_layout();a,b,e=steps[k];d,q,h=steps[k+1]
    sel=select(z,lev,k,back)
    if back:process(z,lev,k,k+2,True,stats,~sel)
    def order(i):
        d0,q0,w=steps[i]
        ww=[d0[0]]+[item for x,y in zip(d0[1:],q0) for item in (x,y)]+w
        assert len(ww)==71
        return [r[0]//12 for r in ww]
    initial,final=order(k),order(k+2)
    src,dst=(final,initial) if back else (initial,final)
    u=np.empty_like(z)
    u[:,initial]=z
    ix=np.flatnonzero(sel)
    if back:u[np.ix_(ix,src)]=z[ix]
    ctrl=bitpack(sel.astype(np.uint16))[0]
    s=g.ExactGateSim(pack(u.T)+[ctrl],len(z),36,853)
    start=sha(u)
    t=make(s,steps[k+2 if back else k][0][0])
    if back:
        t=last(s,d,q,h[:2],t,True)
        t=mixed(s,a,b,e[:4],[],t,True)
    else:
        t=mixed(s,a,b,e[:4],[],t,False)
        t=last(s,d,q,h[:2],t,False)
    clear(s,steps[k if back else k+2][0][0],t)
    y=unpack(s,words,len(z));assert ctrl==s.v[852]
    eq(u[~sel],y[~sel])
    rec=finish(s,len(z),853)
    assert rec['T']==108+84*k+(1326 if back else 1302)
    rec.update(input_sha=start,output_sha=sha(y),control_sha=sha(sel.astype(np.uint16)),
               active=pop(sel),weighted_active=pop(sel[:102400]),inside_T=rec['T']-108)
    for sl,x in ranges(z):
        ok=sel[sl]
        if not ok.any():continue
        a0,b0,e0=ag.decode(x[:2*k+5,ok],k+2 if back else k)
        step=ag.backward if back else ag.forward
        expected=ag.encode(*step(*step(a0,b0,e0,1),1))
        actual=y[sl][ok][:,dst].T
        eq(actual[:2*k+5],expected)
        eq(actual[2*k+5:],x[2*k+5:,ok])
        z[sl][ok]=actual.T
    lev[sel]=k if back else k+2
    if not back:
        stats['jump_1']+=2*pop(sel)
        process(z,lev,k,k+2,False,stats,~sel)
    return rec
def pairtest(f,b):
    assert f['input_sha']==b['output_sha'] and f['output_sha']==b['input_sha']
    for key in ('control_sha','degree_sha','active','peak_Q'):
        if key in f:assert f[key]==b[key],(key,f[key],b[key])
def main(bridge=pivots,key='padded'):
    check7()
    fast='--fast' in sys.argv
    src=data6()
    if fast:src=src[-1090:]
    z=np.ones((len(src),71),np.uint16);z[:,1:]=src[:,:70]
    lev=np.zeros(len(z),np.int32)
    stats=collections.Counter()
    front=prefix(z,lev,False,stats)
    if not fast:
        old=rec7('combined')['VERIFIED']['prefix']
        for field in ('input_sha','output_sha','control_sha','active'):assert front[field]==old[field]
    tabs={k:{} for k in CUTS8}
    def passage(k,back):
        tab=tabs[k]
        if back:
            tab['piv_b']=bridge(z,lev,k,True,stats)
            pairtest(tab['piv_f'],tab['piv_b'])
        old=sha(z[:,:2*k+1]);v=join(z,lev,k,False)
        r=projection(z,lev,k,back)
        join(z,lev,k,True)
        assert old==sha(z[:,:2*k+1])
        if back:
            tab['proj_b']=r
            pairtest(tab['proj_f'],r)
            assert tab['ports']==v
        else:
            tab['ports']=v
            tab['proj_f']=r
            tab['piv_f']=bridge(z,lev,k,False,stats)
        print('VERIFIED',k,'back' if back else 'forward',v,tab['piv_f']['active'],r['T'],flush=True)
    for k in CUTS8:passage(k,False)
    hashes,deg=terminal(z,fast)
    eq(deg,lev)
    lev=deg.astype(np.int32)
    for k in CUTS8[::-1]:passage(k,True)
    back=prefix(z,lev,True,stats)
    pairtest(front,back)
    assert (z[:,0]==1).all()
    eq(z[:,1:],src[:,:70])
    if fast:return
    stats_ref=collections.Counter()
    for c in rec7('chain')['VERIFIED']['cohorts'].values():
        stats_ref.update({k:v for k,v in c['statistics'].items() if k.startswith('jump_')})
    assert stats==stats_ref
    oldsites=rec6('recent')['VERIFIED']['sites']
    projections=[r['proj_'+b] for r in tabs.values() for b in ('f','b')]
    rows=[r['piv_'+b] for r in tabs.values() for b in ('f','b')]
    gates=projections+rows+[front,back]
    pe=sum(r['inside_T'] for r in projections)
    pr=sum(r['inside_T'] for r in rows)
    partial=sum(r['ports']['partial'] for r in tabs.values())
    prev=sum(oldsites[str(k)]['active'] for k in CUTS8)
    new=sum(r['piv_f']['active'] for r in tabs.values())
    if key in ('units','remask'):
        for k,r in tabs.items():
            for i in (k,k+1):
                f,b=r['piv_f']['steps'][i],r['piv_b']['steps'][i]
                if key=='units':pairtest(f,b)
                else:assert f['control_sha']==b['control_sha']
                assert f['before_core']==b['after_core'] and b['before_core']==f['after_core']
        assert pe==36036 and pr==76856+13*12 and front['T']+back['T']==23434
        assert sum(r['T'] for r in gates)==pe+pr+23434+26*102+(52*(104+68) if key=='units' else 26*273)
    else:
        assert pe==36036 and pr==80028 and front['T']+back['T']==23434
        assert sum(r['T'] for r in gates)==pe+pr+23434+26*(102+108)
    summary=dict(rows=len(src),projection_internal_T=pe,pivot_internal_T=pr,
        projection_with_reciprocals_T=pe+26*102,pivot_with_reciprocals_T=pr+26*108,
        prefix_closed_T=23434,all_local_closed_T=sum(r['T'] for r in gates),
        signs=sum(r['sign_lane_pairs'] for r in gates),
        local_peak_Q=max(r['peak_Q'] for r in gates),projection_peak_Q=max(r['peak_Q'] for r in projections),
        ordinary_before=prev,ordinary_now=new,partial=partial,
        projected_cases=len(src)*13,pending_nonzero=sum(r['ports']['pending_nonzero'] for r in tabs.values()),
        failed_values=0,failed_phases=0,unclean_scratch=0)
    if key in ('units','remask'):
        if key=='remask':summary.update(handoff_T=26*123)
        blocks=52 if key=='units' else 26
        summary.update(selector_T=blocks*(68 if key=='units' else 46),packet_T=blocks*104,pivot_with_reciprocals_T=pr+blocks*104,
                       degree_bits_during_pivot=0,degree_bits_during_projection=6,
                       ordinary_now=sum(p['active'] for r in tabs.values() for p in r['piv_f']['steps'].values()),
                       ordinary_before=None,scope_ordinary='Count steps individually, inclusive of restarts')
    if key=='routed':
        extra=[r[pos] for r in rows for pos in ('open','close')]
        for v in tabs.values():
            assert v['piv_f']['open']==v['piv_b']['close']
            assert v['piv_b']['open']==v['piv_f']['close']
        assert summary==rec8('padded')['VERIFIED']['summary']
        total=sum(v['T'] for v in extra)
        summary.update(selector_T=total,gate_T_with_selectors=summary['all_local_closed_T']+total,
                       selector_Q=max(v['peak_Q'] for v in extra),
                       signs_with_selectors=summary['signs']+sum(v['sign_lane_pairs'] for v in extra),
                       degree_bits_during_pivot=0,degree_bits_during_projection=6)
    print('VERIFIED',summary,flush=True)
    done8(key,dict(summary=summary,sites=tabs,prefix=[front,back],terminal=hashes,jumps=dict(stats),
       scope=('Mixed run. Single steps with live selectors at both ends, aligned degree and exceptional steps in words. No supplied indicator for the 26 ordinary steps.' if key in ('units','remask') else 'Mixed run. Two local predicates computed and erased on gates. Prefix selection, alignment, charts, nonregular updates and terminal are word-level. No general degree label at the two pivot gates.' if key=='routed' else 'Mixed run. Gate outputs reused as inputs. Word-level reversible charts, prefix and pivot predicate generation, degree levels and routing, fallback updates, terminal. Phase checks local to simulated gates.')),
       dict(net_saving=None,new_score=None,build=False,full_T=None,full_Q=None,
        missing=['cost of reversible charts and selection','nonunit advances and stopping','global qubit/packet schedule','terminal and Chien gates','global HMR and phase']))
if __name__=='__main__':main()
