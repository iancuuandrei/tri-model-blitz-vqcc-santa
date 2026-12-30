"""Cross-test the linear, 3-unit numerator with the 22-bit centered head.
The PWL coefficients come from architecture/rethink_width. Charge the
actual linear-interface costs separately, not the reference correction.
"""
from kernel import *
import core
from folded import correction
from idle import adjusted
import oracle,router
S=np.array([15,11,10,8,6,6,4,4],np.int64)
A0=np.array([2052,1814,1644,1488,1362,1262,1168,1088],np.int64)
v=np.arange(128,dtype=np.int64)
Q0=np.minimum(127,(A0[v>>4]-S[v>>4]*(v&15))>>4)
def body(cap,keep=False):
    c=Tape(cap)
    c.reclaim(range(22,32))
    if keep:c.reclaim([32])
    r=list(range(22));d=[ONE]+list(range(22,29))+[ONE]
    c.tag('BODY')
    for t in range(11,-1,-1):core.row(c,r[t+10],d,r[t:t+10])
    c.tag('TAIL')
    for j in range(1,8):
        s=r[10-j]
        if j==2:ref=s
        low=int(j==7);win=r[low:10-j];src=d[j+low:]
        for f in win:c.xor(f,ONE,s)
        if j==3:
            a,b=d[j-2],d[j-1]
            c.xor(s,a,ref);plus(c,[a]+src,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        else:
            if j==2:c.x(s)
            plus(c,src,win,s if j<=2 else d[j+low-1])
            if j==2:c.x(s)
        for f in win:c.xor(f,ONE,s)
    return c,c.rev(c.ops)

def test(last=N):
    c,rv=body(35)
    early,p=vt.build(35);early.variant='root'
    old=w.classes
    w.classes=classes
    try:w.saturate(early,p)
    finally:w.classes=old
    maxr=0.;peak=0;bad=0;f36=0;fail=0;conf={}
    f=correction();db=cache()
    oldcfg=oracle.config('root')
    delta=np.array(oldcfg['delta'],np.int64)
    bias=int(oldcfg['bias'])%(1<<64)
    table=(((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
    old_errors=0
    reach=set()
    minU=np.full(128,2**30,np.int64);maxU=-minU
    for x in batches(last):
        a=db[x[0]-1:x[-1]]
        k=a['k'].astype(np.int64);q=a['q'].astype(np.int64)
        p=a['p'].astype(np.int64)^np.maximum(0,k-7)
        d=2*q+1;u=corr(p);y,r=main(q,u)
        q0=Q0[q-128]
        R=u+((32768-q0*d)<<12)
        np.minimum.at(minU,q-128,u);np.maximum.at(maxU,q-128,u)
        maxr=max(maxr,float(np.max(abs(R)/(d<<12))))
        peak=max(peak,int(np.max(abs(R))))
        bad+=int(np.sum((R<-(d<<12))|(R>=(d<<12))|(R!=wrap(R,22))))
        sim=K.Sim(len(x),35,seed=int(x[0])+213)
        sim.set_word(range(22),R);sim.set_word(range(22,29),q-128)
        sim.set_word(range(29,32),np.minimum(k,7))
        start=sim.q.copy()
        sim.run(c.ops)
        y20=sim.get_word(range(2,22))^((1<<20)-1)
        high=q0-1+(y20>>19)
        out=(high<<19)|(y20&524287)
        err=(out!=y)|(sim.get_word([0,1])!=(r&3))
        fail+=int(err.sum())
        assert not sim.q[32:].any()
        sim.run(rv)
        assert np.array_equal(start,sim.q) and not sim.sign.any() and not sim.ang.any()
        vals=(((y>>18)&127)<<2)|((q-128)&3)
        dest=((q-128)>>2)*2+(y20>>19)
        reach.update(np.unique((vals<<7)|dest).tolist())
        # What if we merely replace the two dividers and keep the old numerator?
        uold=2*p+f[(p>>7)+2048]
        yold,_=adjusted(q,uold,k)
        w0=pairroute.observable(yold,k)
        e=((w0.astype(np.uint64)<<28)-a['target']).view(np.int64)
        f36+=int(np.sum(np.abs(e)>a['tol']))
        obs=router.observable(yold,k)
        err=((obs.astype(np.uint64)<<28)+np.uint64(bias)-a['target']).view(np.int64)
        for i in range(5):err+=table[i,(obs>>(8*i))&255]
        old_errors+=int(np.sum(abs(err)>a['tol']))
    for code in reach:
        key=code>>7
        conf.setdefault(key,set()).add(code&127)
    stats=dict(checked=last,center_errors=bad,output_mismatches=fail,restore_errors=0,
      max_R_ratio=maxr,max_R_abs=peak,endpoint_states=len(conf),ambiguous=sum(len(b)>1 for b in conf.values()),
      plain_phase_errors_if_old_curve_is_reused=f36,control_angles_old_curve_errors=old_errors,head_Q0=Q0.tolist(),
      stages=c.summary(),front_35=early.summary(),body_cost=c.toffolis_exp()+c.toffolis_exp(rv),
      front_cost_without_norm=early.toffolis_exp()+early.toffolis_exp(early.rev(early.ops)))
    if last==N:
        np.savez(HERE/'envelope.npz',vmin=minU,vmax=maxU)
        save('center.json',stats)
    print({k:v for k,v in stats.items() if not isinstance(v,list)},flush=True)
if __name__=='__main__':test(8192 if '--quick' in sys.argv else N)
