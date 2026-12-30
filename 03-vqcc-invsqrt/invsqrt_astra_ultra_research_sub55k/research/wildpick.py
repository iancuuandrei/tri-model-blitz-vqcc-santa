# SPDX-License-Identifier: Apache-2.0
"""Change the data encoding of the leading inverse slice and simultaneously
resynthesize the idle-word features and all 33 angular weights."""
from mux4lp import *
from soft65 import slacks
from time_span import Lin,pack
def truncate(tape):
    keys=[tuple(k)for k in read("bus_start")["columns"]]
    return [k for k in keys if k[1]!=23 or k[0]=='post14']
def solve(name='window0',seed=991):
    tt=table();info=read('key9_basis')['model'];d=info['fit']['mods']
    a,b=domains(tt,tt,d);old=info['fit']['min_margin']
    keys=truncate(tt)
    ids=np.unique(np.r_[np.arange(255),np.flatnonzero(np.minimum(a,b)<135000000)])
    mat=boolmat(tt,ids+1,keys)
    A,B,E,F,T=coords2(tt,ids)
    va=int(old);lo=a[ids];hi=b[ids]
    order=np.flatnonzero(A!=B)
    prior=express(tt[ids],info['taps']).astype(np.uint8)
    assert np.min(np.where(prior,hi,lo))==va
    ranked=np.argsort(np.minimum(lo[order],hi[order]))
    print('admitted',len(ids),'choices',len(order),'forced',int(np.sum(np.minimum(lo,hi)<va)),flush=True)
    rnd=np.random.default_rng(seed)
    top=-1.e28;win=None;seen=set()
    for trial in range(600):
        if trial==0:q=order[ranked]
        else:
            jitter=[2.e5,1.3e6,3e6,5e6][trial%4]
            q=order[np.argsort(np.minimum(lo,hi)[order]+rnd.normal(0,jitter,len(order)))]
        sel,R=choices(mat,q)
        z=linear(R,prior[sel])
        if z in seen:continue
        seen.add(z)
        choice=mat@mvector(z,len(keys))&1
        L=np.where(choice,hi,lo)
        low=int(L.min());miss=int(np.sum(L<va))
        if low<top-12.e6:continue
        k=worst_rows(L,128)
        est=solve_lp(np.where(choice[k],B[k],A[k]),np.where(choice[k],F[k],E[k]),T[k],33)['upper']
        if est<=top:continue
        lab=solve_lp(np.where(choice,B,A),np.where(choice,F,E),T,33)
        if lab['upper']>top:
            top=lab['upper'];s=[k for j,k in enumerate(keys)if z>>j&1]
            win=dict(mask=hex(z),taps=s,indices=(ids[lab['active']]+1).tolist(),mods=lab['mods'].tolist())
            print(trial,round(top),low,miss,len(s),flush=True)
            if low>=va:break
    assert win
    select=allmask(tt,win['taps'])
    fit=full_response(tt,tt,select,np.unique(np.r_[np.arange(255),np.array(win['indices'])-1]))
    win.update(fit=fit)
    print('terminal',len(seen),fit['min_margin'],fit['failures'],fit['min_x'],flush=True)
    write(name,dict(winner=win,columns=keys,trials=len(seen)))
if __name__=='__main__':solve(*sys.argv[1:])
