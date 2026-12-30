# SPDX-License-Identifier: Apache-2.0
"""Keep only measurement indices between visits to the same quadratic pivot.
Never retain a quantum value, a sampled sign or a data-derived gate choice.
Tower and the immediate version are from R11/max_pair24, Apache-2.0.
"""
from small_core import *

def invert(s,c,items,prior,last):
    n=pt.norm(s,c)
    pt.tower(s,n)
    t=pt.subnorm(s,n)
    pt.tower(s,t)
    if prior:
        dn,dt,dp=prior
        pt.replay_cut(s,n,dn)
        pt.replay_cut(s,t,dt)
    q=pt.subnorm(s,t)
    g.emit_inv3_inplace(s,q)
    u,dt=pt.cut(s,t,q)
    pt.subnorm(s,u,s.hmr(q))
    pt.tower(s,u,True)
    p,dn=pt.cut(s,n,u)
    pt.subnorm(s,p,s.hmr(u))
    if prior:pt.pay(s,dp,p)
    pt.tower(s,p,True)
    scales=pt.act(s,c,items,p)
    pt.tower(s,p)
    if not last:
        return (dn,dt,s.hmr(p)),[m for m,x in scales]
    assert not scales
    # Last visit closes its own debts as well as the earlier ones.
    u=pt.subnorm(s,p);dp=s.hmr(p)
    n=pt.norm(s,c);pt.tower(s,n)
    pt.replay_cut(s,n,dn)
    pt.inverse_sign(s,n,u,dp)
    pt.tower(s,u);du=s.hmr(u)
    t=pt.subnorm(s,n);pt.tower(s,t)
    pt.replay_cut(s,t,dt)
    e=pt.subnorm(s,t);q=s.alloc(3)
    add(s,e,q);g.emit_inv3_inplace(s,q)
    pt.inverse_sign(s,t,q,du)
    pt.pay_inv3(s,e,s.hmr(q))
    pt.subnorm(s,t,s.hmr(e))
    pt.tower(s,t,True);pt.subnorm(s,n,s.hmr(t))
    pt.tower(s,n,True);pt.norm(s,c,n)
    return None,[]

def retired(s,c,x,r):
    # Before a scale by 1/N the two measured words equal bar(C)*input.
    # This original input is available again in the inverse call.
    add(s,c[1],c[0])
    h=r[0]+r[1]
    s.pay_bipartite_hmr(both(c),both(x),h,tensor());s.settle(h)
    add(s,c[1],c[0])

def cross(s,c,den,payload,up,rev,m,book):
    t=s.t_count()
    ordinal=2*int(rev)+int(up)
    assert ordinal==book.get('next',0)
    if up!=rev:enter_chart(s,payload,False)
    items=[]
    for x,div in [(den,not up),(payload,not rev)]:
        debt=mul_digit(s,c,x,div)
        if ordinal==1 and x is den:book['alpha']=debt
        else:items.append((x,(debt[:12],debt[12:]),not div,div))
    tower,scales=invert(s,c,items,book.pop('tower',None),ordinal==3)
    if ordinal!=3:
        book['tower']=tower
        book['next']=ordinal+1
    else:del book['next']
    if ordinal==0:
        book['down_b']=scales[:2]
        book['down_f']=scales[2:]
    if ordinal==1:
        retired(s,c,den,book.pop('down_b'))
        book['up_f']=scales
    if ordinal==2:
        pt.pay(s,book.pop('alpha'),both(den))
        retired(s,c,payload,book.pop('up_f'))
        book['back_b']=scales
    if ordinal==3:
        retired(s,c,den,book.pop('back_b'))
        retired(s,c,payload,book.pop('down_f'))
        assert not book
    if up!=rev:enter_chart(s,payload,True)
    assert s.t_count()-t==(474,390,474,471)[ordinal],(m,ordinal,s.t_count()-t)

def late(s,w,reverse,*,edge=top):
    if not reverse:
        s.by_place={m:{} for m in range(2,18)}
        s.initial_signs=frozenset(s.hmr_targets)
    route=iter([*range(17,1,-1),*range(2,18)])
    def service(s,c,den,f,up,rev):
        m=next(route)
        return cross(s,c,den,f,up,rev,m,s.by_place[m])
    def boundary(s,old,rev):
        assert next(route,None) is None
        if not rev:
            assert len(s.hmr_targets)==len(old[0])+16*(30+24+24+24)
            assert all(all(dst[k]==v for k,v in src.items()) for src,dst in zip(old,(s.hmr_targets,s.hmr_paid)))
        else:
            assert not any(s.by_place.values())
            assert set(s.hmr_targets)==set(s.hmr_paid)==s.initial_signs
            del s.by_place,s.initial_signs
    return quad.solve_gates(s,w,reverse,digit_service=service,defer=boundary,edge=edge)

def deferred_test(src,tgt,solver,cap):
    n=len(src);w=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(src.T),n,cap-852,852)
    before=s.v.copy()
    f=solver(s,w,False)
    assert s.live==852 and not any(s.v[i] for i in s.spare)
    equal(s,order(w),tgt.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=solver(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(forward_ledger=f,return_ledger=b,input_sha=sha(src),output_sha=sha(tgt),pending_at_phase=pending)
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],pending,f,b,flush=True)
    return rec

def assess_late(tag,solver,quick,target,limit):
    check7()
    x,y,v=fixture(quick)
    ans=deferred_test(x,y,solver,limit)
    assert ans['peak_Q']<=limit
    t=ans['forward_T']+ans['return_T']
    assert t==target,(t,target)
    if quick:return
    q=read(ROOT12/'receipts'/'quadratic.json')['VERIFIED']
    assert json.loads(json.dumps(v))==q['cohorts']
    for k in ('input_sha','output_sha'):assert ans[k]==q['physical'][k]
    diff=t-q['physical']['forward_T']-q['physical']['return_T']
    finish12(tag,dict(cohorts=v,physical=ans,extra_T_vs_quadratic=diff,
       scope='Same actual 71 words as quadratic. Deferred signs across four visits to the same pivot. All 103078 reference inputs.'),
       dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
              missing=['nonzero multiples of Q','physical raw input and global integration']))
if __name__=='__main__':assess_late('deferred',late,'--fast' in sys.argv,104476,877)
