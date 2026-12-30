# SPDX-License-Identifier: Apache-2.0
"""A longer disjoint-grid recovery. Alternate a low angular penalty with a one-body cleanup."""
from joint96 import *
from scale96 import promote
def run(folder,tag):
    checkenv()
    p=HERE/'arms'/folder/'coupled0.npz'
    cfg=json.loads((p.parent/'config.json').read_text())
    d=HERE/'extensions'/tag
    d.mkdir(parents=True)
    raw=Raw();raw.dual()
    inp=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg.update(joint_origin=str(p.relative_to(HERE)),parent_candidate=digest(p))
    savejson(d/'config.json',cfg)
    rs={}
    def write(label):
        return save_result(raw,d,label,q,w,o,rs,inp)
    for it,count in enumerate([20,13,16,12]):
        if it:
            q,w,o=loadq(HERE/min(rs.values(),key=lambda z:z['official']['error_2']+.065*max(z['official']['error_1']-.020,0))['path'])
        q=two(raw,q,w,spec,count)
        yy=y_of(decode(q[76:],raw.e),w)
        start=1000*np.linalg.norm(yy.T@yy-raw.M)
        info('relaxed',it,start)
        for j in range(12):
            H=raw.base-unpack(o.ravel()@y_of(decode(q[76:],raw.e),w))
            e0=np.linalg.norm(matched(H,decode(q[:76],raw.e))[0])*1000
            alpha=.23 if e0>26 else (.11 if e0>21 else (.047 if e0>18 else .016))
            n=step_joint(raw,q,w,o,spec,alpha,j)
            if j%3==2:
                q,err=sweep(raw,spec,q,w,o,it)
                if err<.018:break
        q,err=sweep(raw,spec,q,w,o,it)
        y=y_of(decode(q[76:],raw.e),w)
        w,o=gap_retract(raw,y,w,o)
        if write('grid'+str(it))['passes']:break
        w,o,st=continuation(raw,q,w,o,12.,[1.1e-6,5e-7,1.8e-7,5e-8][it],.01963,n=295)
        q,err=sweep(raw,spec,q,w,o,it)
        if write('fix'+str(it))['passes']:break
        info('refit',st)
        best=min(rs.values(),key=select_key)
        if (it==0 and start>23) or (it>=1 and best['official']['error_2']>.0218):break
    best=min(rs.values(),key=select_key)
    savejson(d/'best.json',best)
    print(tag,best['passes'],best['official'],flush=True)
    if best['passes']:promote(HERE/best['path'],HERE/'arms'/tag)
if __name__=='__main__':run(*sys.argv[1:])

