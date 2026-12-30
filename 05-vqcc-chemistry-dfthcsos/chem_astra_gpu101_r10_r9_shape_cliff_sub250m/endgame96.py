# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Fresh one-body grid and joint constrained refit on the best unconstrained two-body grid."""
from receipt92 import *
from physics import one_grid,polish_one,absorb_one,active_offsets,summary,soften,gap_retract,rotate,matched,words
from orientation import frame,planted_shift,pure
from fit96 import fit,store
import shutil
def endpoint(x,q,w,o,folder,name,raw,record):
    pure(q)
    path=folder/(name+'.npz')
    store(x,q,w,o,path)
    rec=table(path,raw)
    savejson(path.with_suffix('.cpu.json'),rec)
    v=rec['official']
    score=(not rec['passes'],max(0.,v['lambda_eff']-46.945) if folder.name=='baseline_control' else 0.,v['error_2'],v['lambda_eff'])
    record.append(dict(name=name,metric=score,sha256=rec['sha256'],passes=rec['passes'],official=v))
    print(name,rec['passes'],v,cpu_info()['peak_host_bytes'],flush=True)
    return rec
def finish(source,tag):
    checkenv()
    folder=HERE/'runs'/tag
    folder.mkdir()
    folder0=HERE/'runs'/source
    meta=json.loads((folder0/'cpu.json').read_text())
    assert digest(folder0/'grid.npz')==meta['rows'][-1]['grid_sha256']
    z=dict(np.load(folder0/'grid.npz'))
    q,w,e=(z[k] for k in ('q','w','e'))
    x=Raw();x.dual();x.e=e;refdata=load()
    tie=np.arange(len(q)).reshape(*w.shape[:2])
    u=decode(q,e)
    y=tensor(u,w,tie)
    before=1000*np.linalg.norm(y.T@y-x.M)
    assert abs(before-meta['rows'][-1]['e2_mHa'])<1e-7
    off=planted_shift(76+len(q))
    o0,_=x.offsets(y,w,steps=4000)
    recs=[]
    for j,kappa in enumerate((.10,.145,.055,.185,.025,.225)):
        o=soften(x,y,o0,kappa)
        wh,oh=gap_retract(x,y,w,o)
        yh=tensor(u,wh,tie)
        H=x.base-unpack(oh.ravel()@yh)
        qa=one_grid(H,e,share=.057 if j==0 else .068,inner=56)
        qa,rows,err=polish_one(H,qa,e,rounds=15)
        if err>.01925:oh=absorb_one(x,yh,wh,oh,rows,cut=.01925)
        o1=active_offsets(x,yh,wh,oh,rows,cut=.01935)
        wf,of=gap_retract(x,yh,wh,o1)
        wf,of=rotate(wf,of,iters=180)
        yf=tensor(u,wf,tie)
        H=x.base-unpack(of.ravel()@yf)
        qa,rows,err=polish_one(H,qa,e,rounds=6)
        qa=frame(qa,e,off[:76])[0]
        allq=np.vstack([qa,q])
        name='initial'+str(j)
        rr=endpoint(x,allq,wf,of,folder,name,refdata,recs)
        if rr['passes'] and rr['official']['lambda_eff']<46.942 and err<.0198:break
        if err<.025 and j>=2:break
    for i,r in enumerate(sorted(recs,key=lambda r:r['metric'])[:2]):
        z=dict(np.load(folder/(r['name']+'.npz')))
        Q,wf=z['angle_words'],z['W']; of=z['H2_I']-wf.sum(1)
        for t,(n,alpha,eta,cut) in enumerate([(320,4.,1.4e-6,.01948),(345,10.,4e-7,.01968),(370,16.,1.5e-7,.01986)]):
            wf,of,stats=fit(x,Q,wf,of,n,alpha,eta,cut)
            rr=endpoint(x,Q,wf,of,folder,f'joint{i}_{t}',refdata,recs)
            if rr['passes'] and rr['official']['lambda_eff']>46.95:break
        if any(a['passes'] and a['official']['lambda_eff']<=46.945 for a in recs):break
    best=min(recs,key=lambda r:r['metric'])
    if not best['passes']:
        savejson(folder/'report.json',dict(status='CHEMISTRY_MISS',source=source,source_grid=meta['rows'][-1]['grid_sha256'],before=before,winner=best['name'],trials=recs,process=cpu_info()))
        print('No passing table',best,flush=True)
        return
    dest=folder/'base.npz'
    shutil.copyfile(folder/(best['name']+'.npz'),dest)
    actual=table(dest,refdata)
    assert actual['passes'] and actual['sha256']==best['sha256'] and np.array_equal(np.load(dest)['angle_words'][76:],q)
    savejson(folder/'base.cpu.json',actual)
    savejson(folder/'report.json',dict(status='VERIFIED',source=source,source_grid=meta['rows'][-1]['grid_sha256'],before=before,
        winner=best['name'],base=actual['sha256'],trials=recs,process=cpu_info()))
    print('base',actual['official'],flush=True)
if __name__=='__main__':finish(*sys.argv[1:])

