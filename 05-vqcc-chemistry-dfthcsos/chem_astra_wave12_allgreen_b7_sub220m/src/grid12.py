# SPDX-License-Identifier: Apache-2.0
"""Measured grids of the short-listed cold starts. CPU one-body sweeps use one BLAS thread."""
from screen12 import *
from weights import cuts,refit
from water import full as constrained
def grid(src,out,counts=(),nsteps=96,inner=209,price=4.2e-7,top='hub'):
    init()
    if not Path(out+'int.npz').exists():
        optimize(src,out+'int',top,nsteps,inner,8,price)
        clear()
    if not Path(out+'beam.history.json').exists():
        improve(out+'int',out+'beam',8,min(price,3.8e-7),5)
        clear()
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    target=M+.00205*np.outer(D,D)
    q,W,E=load_grid(out+'beam')
    for c in counts or [W.shape[-1]]:
        assert c<=W.shape[-1]
        tag=out+'c'+str(c)
        if Path(tag+'joint.json').exists():continue
        wc=cuts(q,W,E,c) if c<W.shape[-1] else W
        wc=refit(q,wc,E,target,2400,min(price*2,7.e-7))
        grid_save(tag,q,wc,E,M)
        clear()
        evaluate(tag,tag+'joint',prices=(.08,.21,.03,.16,.32),rounds=42)
def run(arg):
    if arg=='gate':
        recs=[json.loads(Path(f's{r}_{b}_{c}.screen.json').read_text()) for r,b,c in shapes]
        for rec in sorted(recs,key=lambda x:x['continuous_mHa']):
            if rec['pass_gate']:
                grid(rec['tag']+'d1','g'+rec['tag'][1:])
    elif arg=='baseline':
        cold(13,127,33)
        grid('s13_127_33d1','d13',[32,33,31])
    elif arg=='long12':
        grid('s12_127_36d1','t12',(),154,266,1.3e-7)
    elif arg=='long11':
        grid('s11_127_37d1','t11',(),168,283,1.1e-7)
    elif arg=='wf15':
        cold(15,127,28)
        constrained('s15_127_28d1:w15:6:75:39:6:86:175')
    elif arg=='wf13':
        constrained('s13_127_33d1:w13:5:75:35:0:86:175')
    elif arg=='wf13light':
        constrained('s13_127_33d1:light13:5:15:0:0:109:217')
    elif arg=='wf12':
        constrained('s12_127_36d1:w12:5:75:35:0:86:175')
    elif arg=='c12':grid('s12_127_36d1','g12_127_36')
    else: raise ValueError(arg)
if __name__=='__main__':
    for job in sys.argv[1:]:
        print('START',job,time.ctime(),flush=True)
        run(job)
        print('END',job,time.ctime(),flush=True)
