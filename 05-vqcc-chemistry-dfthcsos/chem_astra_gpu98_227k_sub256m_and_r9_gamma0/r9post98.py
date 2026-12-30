# SPDX-License-Identifier: Apache-2.0
"""Astra 98. Optional one-body readback when the R9 probe is near feasibility."""
from receipt92 import *
from physics import one_grid,polish_one,absorb_one,active_offsets,summary,soften,gap_retract,rotate,matched,words
from orientation import frame,planted_shift,pure
from fit96 import fit,store
from endgame96 import endpoint
def main():
    checkenv()
    p=HERE/'runs/R9SHL320'
    state=json.loads((p/'cpu.json').read_text())
    assert state['rows'][-1]['grid_sha256']==digest(p/'grid.npz')
    folder=HERE/'runs/R9post';folder.mkdir()
    z=dict(np.load(p/'grid.npz'))
    q,w,e=(z[k] for k in ('q','w','e'))
    assert w.shape==(9,127,48) and q.shape==(1143,75)
    x=Raw();x.dual();x.e=e;refdata=load()
    tie=np.arange(1143).reshape(9,127)
    u=decode(q,e)
    y=tensor(u,w,tie)
    before=1000*np.linalg.norm(y.T@y-x.M)
    assert abs(before-state['rows'][-1]['e2_mHa'])<1e-7
    off=planted_shift(1219)
    o0,_=x.offsets(y,w,steps=4000)
    recs=[]
    for j,kappa in enumerate((.10,.145)):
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
        rr=endpoint(x,allq,wf,of,folder,'initial'+str(j),refdata,recs)
        if err<.0198:break
    v=min(recs,key=lambda r:max(r['official']['error_1'],r['official']['error_2']))
    z=dict(np.load(folder/(v['name']+'.npz')))
    Q,wf=z['angle_words'],z['W'];of=z['H2_I']-wf.sum(1)
    for t,(n,alpha,eta,cut) in enumerate([(320,4.,1.4e-6,.01948),(345,10.,4e-7,.01968)]):
        wf,of,stats=fit(x,Q,wf,of,n,alpha,eta,cut)
        rr=endpoint(x,Q,wf,of,folder,f'joint{t}',refdata,recs)
        if rr['passes']:break
    best=min(recs,key=lambda r:r['metric'])
    savejson(folder/'report.json',dict(before=before,source=state['rows'][-1]['grid_sha256'],trials=recs,best=best,process=cpu_info()))
if __name__=='__main__':main()
