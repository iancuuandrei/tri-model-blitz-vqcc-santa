# SPDX-License-Identifier: Apache-2.0
"""Find the first fixed-H step below the normalization ceiling."""
from coupled import *
from scipy.optimize import brentq
def trim(eng,state,tag,cap=46.93497):
    q=state['angle_words'];w=state['W'].copy();o=state['H2_I']-w.sum(1)
    y=y_of(decode(q[76:],eng.edges),w)
    a,H=summary(eng.raw,y,w,o)
    g=a['E_gap']
    lim=.5*(cap**2/g+g)-np.abs(np.linalg.eigvalsh(H)).sum()
    def f(t):return dm.lambda_h2(t,o)-lim
    if f(w)<=0:return eng.checks.trial(eng,tag,q[76:],w,q[:76],o)
    e=o/np.linalg.norm(o,axis=1,keepdims=True)
    for it in range(24):
        b=w.sum(1)+o
        m=abs(w).sum(1)+abs(b)
        eps=max(2.e-8,1.e-5*(.7**it))
        d=.5*m[:,None,:]*(w/np.hypot(w,eps)+(b/np.hypot(b,eps))[:,None,:])
        d-=(d@e[:,:,None])*e[:,None,:]
        step=f(w)/np.vdot(d,d)
        v=w-step*d
        for j in range(24):
            if f(v)<f(w):break
            step*=.5;v=w-step*d
        if f(v)<=0:
            s=brentq(lambda u:f(w-u*step*d),0.,1.,xtol=1.e-10)
            w-=s*step*d
            break
        w=v
        if f(w)<1.e-10:break
    assert np.max(abs((w-state['W'])@o[:,:,None]))<1.e-9
    return eng.checks.trial(eng,tag,q[76:],w,q[:76],o)

def run(raw,name,source,candidate,init,label):
    root=HERE/'runs'/name
    path=root/source/'candidates'/candidate/'candidate.npz'
    assert digest(path)==json.loads((path.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=rederive(path,json.loads((root/init/'plans.json').read_text()))
    state=dict(np.load(path,allow_pickle=False))
    tie=layout(*state['W'].shape[:2])
    log=LogCPU(root/label)
    log('start',source=source,candidate=candidate,input_hash=digest(path))
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=state['tree_edges'],log=log,checks=reader,keep_words=True)
        best=trim(eng,state,'trim')
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=init,archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    run(raw,*sys.argv[1:])
