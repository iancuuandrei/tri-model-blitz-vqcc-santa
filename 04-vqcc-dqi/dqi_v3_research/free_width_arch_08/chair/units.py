# SPDX-License-Identifier: Apache-2.0
"""Ordinary one-step selectors on the two physical sides, folded E arithmetic.
Imports the Apache-2.0 gates from max_hmr/check.py. The aligned representation
and all non-unit updates remain reference maps on words. No supplied c.
"""
from local8 import *
from padded import wire_layout,finish,unpack,ranges,g,bitpack,pack,process
from routed import both,order
from align import store_row,read_row
from max_hmr import check as core
from unit import mask
import padded
C=852
def row(s,d,q,e,p,back,with_tail):
    a,b=e[:2]
    if back:
        t=p
        u=core.reciprocal(s,d[0])
        if with_tail:
            w,z=e[2:]
            core.denominator(s,d,u,w,z,True)
            core.carry(s,b,q,t,w,z,True)
            core.diagonal(s,a,t,w,z,True)
        # The second row has no diagonal swap to park the inactive word.
        core.high(s,d,q,a,b,u,t,not with_tail)
        core.pay(s,core.masked_move(s,b,t,True),a,b,True)
        s.swap(a,t)
        core.reciprocal(s,a,t)
        return u
    u=p
    t=core.reciprocal(s,a)
    debt=core.masked_move(s,b,t,True)
    s.swap(a,t)
    core.high(s,d,q,a,b,u,t,False)
    if with_tail:
        w,z=e[2:]
        core.diagonal(s,a,t,w,z,False)
        core.carry(s,b,q,t,w,z,False)
        dz=core.denominator(s,d,u,w,z,False)
        # Second step can be inactive even if the first was active.
        # Repay using a fresh masked Z before the control can change.
        cz,done=mask(s,C,z)
        core.pay(s,dz,d[0],cz)
        done()
    else:core.pa.on_bypass(s,a,t)
    core.pay(s,debt,t,b,True)
    core.reciprocal(s,d[0],u)
    return t
def select_gate(s,steps,i,at_output):
    d,b,e=steps[i+int(at_output)]
    both(s,d[0],b[0] if at_output else e[0],C)
def window(z,lev,i,right_end,back,stats):
    n=len(z);words,steps=wire_layout()
    left,right=order(i),order(i+1)
    local=right if back else left
    k=i+int(back);goal=i+int(not back)
    # First nonzero among the first k+1 A positions gives k−m.
    u=store_row(z,lev,np.zeros(n,bool),k,local,local)
    start=sha(u)
    s=g.ExactGateSim(pack(u.T)+[0],n,36,853)
    select_gate(s,steps,i,back)
    assert s.t_count()==34
    sel=unpack(s,[[C]],n)[:,0].astype(bool)
    # The independent word predicate is solely a check.
    idx=2 if back else 2*i+1
    eq(sel,(lev==k)&(z[:,idx]!=0))
    if back:
        fallback(z,lev,i,right_end,True,stats,~sel)
        u=store_row(z,lev,sel,i,left,right)
        s.v[:852]=pack(u.T)
    begin=sha(u)
    a,b,e=steps[i]
    p=core.reciprocal(s,steps[k][0][0])
    t=row(s,a,b,e[:2*(right_end-i)],p,back,right_end-i==2)
    core.reciprocal(s,steps[goal][0][0],t)
    y=unpack(s,words,n)
    flag=unpack(s,[[C]],n)[:,0].astype(bool)
    eq(flag,sel)
    assert s.phase==0 and not s.hmr_targets and s.live==853
    after,dg=read_row(y,flag,i,left,left if back else right,goal)
    eq(y[~sel],u[~sel]);eq(after[~sel],z[~sel]);eq(dg[~sel],lev[~sel])
    assert np.all(dg[sel]==goal)
    for sl,x in ranges(z):
        ok=sel[sl]
        if not ok.any():continue
        d0,q0,e0=ag.decode(x[:2*right_end+1,ok],k)
        step=ag.backward if back else ag.forward
        expected=ag.encode(*step(d0,q0,e0,1))
        actual=after[sl][ok].T
        eq(actual[:2*right_end+1],expected)
        eq(actual[2*right_end+1:],x[2*right_end+1:,ok])
    z[:]=after;lev[:]=dg
    if not back:
        stats['jump_1']+=pop(flag)
        # For a degree gap at the inner boundary, two additional residual
        # words must participate in the jump. Preserve that trailing pair.
        fallback(z,lev,i,right_end,False,stats,~flag)
        physical=store_row(z,lev,np.zeros(n,bool),i+1,right,right)
        s.v[:852]=pack(physical.T)
    result=sha(unpack(s,words,n))
    select_gate(s,steps,i,not back)
    assert s.v[C]==0
    assert sha(unpack(s,words,n))==result
    rec=finish(s,n,853)
    rec.update(input_sha=start,output_sha=result,control_sha=sha(flag.astype(np.uint16)),
               before_core=begin,after_core=sha(y),active=pop(sel),weighted_active=pop(sel[:102400]),
               inside_T=rec['T']-68-104,selector_T=68,packet_T=104)
    return rec
def fallback(z,lev,i,right_end,back,stats,mask):
    if i+1==right_end:
        process(z,lev,i,i+1,back,stats,mask)
        return
    # i→i+1 inside a two-step residual block: use all four trailing E slots.
    for sl,u in ranges(z):
        ix=np.flatnonzero(mask[sl])
        if not len(ix):continue
        curr=lev[sl]
        for m in range(i+2):
            pick=ix[curr[ix]==m]
            if not len(pick):continue
            if back and m!=i+1:continue
            a,b,e=ag.decode(u[:2*right_end+1,pick],m)
            if back:
                h0=first(b)+1
                assert (h0>1).all()
                for h,ok in groups(h0):
                    ids=pick[ok]
                    out=ag.backward(a[:,ok],b[:,ok],e[:,ok],h)
                    u[:2*right_end+1,ids]=ag.encode(*out)
                    curr[ids]=m-h
            elif m<i:
                h=i+1-m
                assert not e[:h-1].any()
                ok=e[h-1]!=0
                if ok.any():
                    ids=pick[ok]
                    out=ag.forward(a[:,ok],b[:,ok],e[:,ok],h)
                    u[:2*right_end+1,ids]=ag.encode(*out)
                    curr[ids]=i+1
                    stats['jump_'+str(h)]+=len(ids)
        z[sl]=u.T
def bridge(z,lev,k,back,stats):
    rows={}
    for i in ((k+1,k) if back else (k,k+1)):
        rows[i]=window(z,lev,i,k+2,back,stats)
    out={}
    for key in ('T','inside_T','selector_T','packet_T','HMR','sign_lane_pairs'):
        out[key]=sum(x[key] for x in rows.values())
    first,last=(k+1,k) if back else (k,k+1)
    out.update(input_sha=rows[first]['input_sha'],output_sha=rows[last]['output_sha'],
        peak_Q=max(x['peak_Q'] for x in rows.values()),rows=len(z),steps=rows,active=rows[k]['active'])
    print('VERIFIED units',k,back,out['T'],out['inside_T'],flush=True)
    return out
if __name__=='__main__':padded.main(bridge,'units')
