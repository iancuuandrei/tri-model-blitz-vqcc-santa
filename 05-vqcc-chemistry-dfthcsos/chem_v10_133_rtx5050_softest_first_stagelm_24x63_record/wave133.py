# SPDX-License-Identifier: Apache-2.0
"""FeMoCo #133. Rephased reverse pairs adapted from #132 pair132.chain."""
from branch132 import *
def snapshot(tag,state,rec):
    x,e,w,o,L,spec=state
    np.savez(ROOT/'runs'/f'{tag}_unbalanced.npz',x=x,edges=e,W=w,H2_I=o,locked=L,spec=json.dumps(spec),record=json.dumps(rec))

def next_pair(p,state,k,r):
    tag='T24_k'+str(k)
    j=16-2*k
    start=clock()
    old,e,w,o,L,spec=state
    x,gauge=rephase(old,e,5*(j+1))
    guard(t)
    job=init(p,x,e,w,L)
    plan=choose(job,x,e,w,o,j,r,12,130000)
    extension=L+[j-1,j]
    recipe=dict(spec); recipe[j]=(r,12)
    job.x=job.join(gpu(x[N:]*STEP),gpu(w))
    job.active[:,gpu(locked(extension),t.bool)]=False
    y,w,o,row=relax(p,job,32,128)
    x[N:]=y
    x[:,locked(extension)]=integer(x[:,locked(extension)])
    H=hamiltonian(p,decode(y,e).reshape(*w.shape[:2],N),w,o)
    del job
    flush()
    x[:N],row['e1_partial'],phases=optimize1(H,x[:N],e,j)
    x,endcheck=rephase(x,e,5*(j-1))
    raw=(x,e,w,o,extension,recipe)
    row.update(name=tag,one_body_polish=phases,post_gauge=endcheck,**gauge,**plan)
    snapshot(tag,raw,row)
    unbalanced=[row['e1_partial'],row['e_c']]
    log('unbalanced',key=tag,errors=unbalanced,**stats())
    if k>=2 and row['e1_partial']>9.:
        guard(t)
        alt,res=balance(p,raw,row,limit={2:15.8,3:17.5}.get(k,18.2))
        def merit(m):
            a=m['e1_partial'];b=m['e_c']
            return max(a/{2:15.,3:17.}.get(k,18.),b/{2:15.8,3:17.5}.get(k,18.2))+.003*a+.003*b
        if merit(res)<merit(row):
            raw,row=alt,res
            row['balanced']=True
        else:
            row.update(joint_trials=res['joint_trials'],balanced=False)
    assert np.array_equal(raw[0][:,locked(L)],old[:,locked(L)])
    row.update(seconds=clock()-start,unbalanced=unbalanced)
    return persist(tag,raw,row),row

def wave():
    p=Problem()
    chain(p,'T24',24,[])
    state,info=load('T24_k0')
    assert abs(info['e_c']-13.2852)<.0001
    for k in range(1,7):
        rank=12 if k<=3 or (k==4 and info['e_c']<16.9) else (16 if k==4 else 20)
        tag=f'T24_k{k}'
        if (ROOT/'waves'/f'{tag}.npz').exists():state,info=load(tag)
        else:state,info=next_pair(p,state,k,rank)
        if k==4 and info['e_c']>17.5:
            log('stop_after_k4',e1=info['e1_partial'],e2=info['e_c'])
            break
if __name__=='__main__':
    try:wave()
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'wave133')
    if failed:raise SystemExit(1)
