# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Local recovery with one-body curvature in each two-body edit. Score only the exact physical readback."""
from surface96 import *
from fixed96 import continuation
from joint_core96 import accept
from physics import chart_gradient,proj,pack
def step_joint(raw,q,w,o,spec,alpha,j):
    u,y,res,g,h=derivatives(raw,q[76:],w,raw.e)
    rows=decode(q[:76],raw.e);H=raw.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(H,rows)
    adj=np.empty_like(ev);adj[perm]=proj(rows)@pack(e)
    z=(w@o[:,:,None]).reshape(-1)
    extra=alpha*z[:,None]*(u@(e-(U*adj)@U.T))
    add,amp=chart_gradient(q[76:],raw.e,extra)
    g+=add/STEP;h+=.5*alpha*(amp*z[:,None])**2
    trial,gain,groups=proposal(q[76:],g,h,spec,76,1.003,j%4==3)
    idx,alt=bestblock(q[76:],trial,gain,groups,190)
    new,n,d=accept(q[76:],idx,alt,u,w,raw.e,y,raw.target,rows,e,U,perm,z,alpha)
    q[76:]=new
    verify_partition(q,spec)
    info('step',j,n,d*1e6,np.linalg.norm(e)*1000,np.linalg.norm(res)*1000)
    return n
def joint_run(p,target):
    checkenv()
    p=Path(p).resolve()
    assert p.is_relative_to(HERE)
    cfg=json.loads((p.parent/'config.json').read_text())
    folder=HERE/'extensions'/target;folder.mkdir(parents=True)
    raw=Raw();raw.dual()
    inp=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg['joint_origin']=str(p.relative_to(HERE))
    savejson(folder/'config.json',cfg)
    records={}
    for i,alpha in enumerate([.17,.085,.23,.055]):
        for j in range(6):
            if step_joint(raw,q,w,o,spec,alpha,j)==0:break
            if j%3==2:q,err=sweep(raw,spec,q,w,o,i)
        q,err=sweep(raw,spec,q,w,o,i)
        w,o,st=continuation(raw,q,w,o,14.,8e-7,.01971,n=250)
        q,err=sweep(raw,spec,q,w,o,i)
        r=save_result(raw,folder,'joint'+str(i),q,w,o,records,inp)
        if r['passes']:break
        w,o,st=continuation(raw,q,w,o,22.,4.e-7,.01979,n=230)
        q,err=sweep(raw,spec,q,w,o,i)
        r=save_result(raw,folder,'tight'+str(i),q,w,o,records,inp)
        if r['passes']:break
        if select_key(min(records.values(),key=select_key))[1]>2.5:break
        q,w,o=loadq(HERE/min(records.values(),key=select_key)['path'])
    best=min(records.values(),key=select_key)
    savejson(folder/'best.json',best)
    print('resolved',target,best['passes'],best['official'],flush=True)
    if best['passes']:
        from scale96 import promote
        promote(HERE/best['path'],HERE/'arms'/target)
if __name__=='__main__':joint_run(*sys.argv[1:])

