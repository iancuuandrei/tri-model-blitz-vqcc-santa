# SPDX-License-Identifier: Apache-2.0
"""Joint refinement on the two cold bases at a fixed 183 CCX ceiling."""
from lab import *
import cp_solver as sol
import v8_cp_plugin as omega
import gzip
def refinement(c,n,budget,original=False):
    key=f'{c}_{n}_{budget}'+('_T' if original else '')
    out=Path('joint')/key
    if out.with_suffix('.json').exists():return
    start=time.time()
    src=BASE[c] if not original else D85/f'tables/order_{c}_1_6_905_3.npz'
    q,e,w,o=inputs(src)
    H=sol.stiffness(q,e,w,o,dm,np.load('h0.npy'))
    if not original:
        z,t,v,b,h,a=sol.prepare_layout(q,e,w,o,H,n,32,dm)
    else:
        z=sol.replant(q,e,sol.gauge(len(q),32));t=e;v=w;b=o;h=H
        assert sha(src)==read(D85/f'receipts/{src.stem}.json')['sha256']
    proposal=omega.fit_suffix(z,h,locks=n,ccx=budget,passes=1 if n==1 else 2)
    d=proposal['delta'];plans=proposal['plans']
    print('initial',key,proposal['initial_proxy'],proposal['proxy'],rss(),flush=True)
    opt=omega.rematch(z,t,v,h,d)
    order=opt['order']
    assert abs(opt['before']-proposal['proxy'])<1e-8
    q1,w1,h1=opt['source'],opt['W'],opt['H']
    head=5*(14-n)
    y1=opt['words'];better=opt['after'];trace=[]
    # Re-open individual transitions using exact conditional costs on both sides.
    theta=sol.signed(q1[:,head:]).reshape(len(q),n+1,5)
    ht=h1[:,head:].reshape(len(q),n+1,5)
    for k in range(n):
        p=omega._conditional(theta,ht,d,k,64)
        trial,plan=sol.fit_cp(p,budget,31,gates=plans[k]['gates'],rounds=3)
        new=d.copy();new[:,k]=trial
        _,val=omega.nearest_numpy(theta,ht,new)
        trace.append(dict(k=k,trial=val,before=better))
        if val<better:
            better=val;plans[k]=plan;d=new
    if better<opt['after']:
        again=omega.rematch(q1,t,w1,h1,d)
        order=order[again['order']]
        y1=again['words'];w1=again['W'];better=again['after'];q1=again['source']
    proofs=omega.compile_suffix(y1,plans)
    np.savez(out.with_suffix('.npz'),q=y1,e=t,w=w1,o=b,pre=q1,delta=d)
    out.with_suffix('.json.gz').write_bytes(gzip.compress(json.dumps(plans,default=lambda v:v.tolist()).encode(),mtime=0))
    result=dict(key=key,c=c,n=n,ccx=budget,input=str(src),source_hash=sha(src),order=order.tolist(),initial=proposal['initial_proxy'],
                joint=proposal['proxy'],conditional_moves=proposal['trace'],assignment=opt['after'],post_reopen=trace,final=better,
                proof=proofs,word_sha256=digest(y1),peak_bytes=rss(),pid=os.getpid(),seconds=time.time()-start)
    save(out.with_suffix('.json'),result)
    print('final',key,better,result['seconds'],rss(),flush=True)
if __name__=='__main__':
    Path('joint').mkdir(exist_ok=True)
    for n in (1,2,4):
        for c in (42,37):
            refinement(c,n,183)
            if n==1:refinement(c,n,183,True)
            if n==1:refinement(c,n,149)

