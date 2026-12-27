# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained submission NPZ from generated integer angles and factors."""
from onebody import *
from rank import canonical,project,ranks
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def resources(shape,b):
    R,B,C=shape
    cost=SpinFreeData_V1(R,B,C,n,10,b)
    outer,inner=cost.outer_state_prep_qubit_cost(),cost.inner_state_prep_qubit_cost()
    Q=outer['persistent']+inner['persistent']+5*b+max(outer['temporary'],inner['temporary'],128-11-5*b)
    T=cost.outer_state_prep()+cost.inner_state_prep()+cost.givens_rotations()
    return int(Q),int(T)
def build(ev,name,outdir=None):
    f=np.load(name+'.npz')
    b=int(f['bits'])
    assert float(f['progress'])==1.
    z=f['angle_words'].astype(np.int64)
    u=from_words(z,b)
    met,w,off,h,ow=ev.eval(u,f['w'],b,target=3.9151)
    first,checks=(int(f['start']),int(f['checks'])) if 'checks' in f else (15,0)
    ow,err=polish(h,ow,b)
    if checks:
        option=project(ow,b,first,checks)
        ealt=assignment(h,from_words(option,b))
        if ealt<.01995:ow=option
        else:
            for k in range(first+1,15):
                option=project(ow,b,k,checks)
                if assignment(h,from_words(option,b))<.01995:
                    ow=option;break
    zall=np.concatenate([ow,z.reshape(-1,n-1)])
    gauged=canonical(zall,b)
    rows=from_words(gauged,b)
    original=from_words(zall,b)
    signs=np.sign((rows*original).sum(1))
    deviation=float(np.max(abs(rows-signs[:,None]*original)))
    assert deviation<2.e-13
    true,w,off,h,_=ev.eval(rows[n:].reshape(u.shape),w,b,ow=gauged[:n],off=off)
    rank=ranks(gauged,b)
    Q,T=resources(w.shape,b)
    K=(len(gauged)+63)//64
    ccx=sum(57+K-6+((K-1)*r+1)//2 for r in rank)
    result=dict(name=name,shape=list(w.shape),brot=b,J=5,pre_onebody=met['error_1'],polished=err,
            gauge_max=deviation,ranks=rank,rank_sum=sum(rank),Q=Q,T=T,ccx_projection=ccx,
            projected_score=(T+2*ccx)*Q*true['lambda_eff'],**true)
    print(name,'e1/e2 mHa',round(true['error_1']*1000,5),round(true['error_2']*1000,5),'eff',true['lambda_eff'],'rank',sum(rank),'Q/T',Q,T,'projected',round(result['projected_score']),flush=True)
    Path('final-'+name+'.json').write_text(json.dumps(result,indent=2)+'\n')
    if outdir is not None:
        assert true['pass_metrics'] and max(true['error_1'],true['error_2'])<=.01995
        p=Path(outdir)
        p.mkdir(exist_ok=True)
        np.savez(p/'submission.npz',U=rows[n:].reshape(u.shape),W=w,H2_I=off+w.sum(1),
               **ref.load_fixed_shifts(),tree_edges=edges,angle_words=gauged,brot=b)
    return result
if __name__=='__main__':
    evaluator=Evaluator()
    for arg in sys.argv[1:]:
        build(evaluator,*arg.split('='))
