# SPDX-License-Identifier: Apache-2.0
"""Stochastic descent on the actual integer grid with the full residual."""
import numpy as np
from pathlib import Path
import json
from time import monotonic
from scipy.linalg.blas import dsyrk
from tenfit import original
from normalize import gauge,decode
from compact import unit,proj,blocks
from refit import minimize_blocks
from bounds import CACHE,D,unpack

def pullback(v,g,z,e):
    step=np.pi/512
    g=g.copy()
    v=v.copy()
    ss,cc=np.sin(z*step),np.cos(z*step)
    grad=np.empty(z.shape)
    norm=np.empty(z.shape)
    for k in reversed(range(75)):
        i,j=e[k]
        grad[:,k]=step*(v[:,i]*g[:,j]-v[:,j]*g[:,i])
        norm[:,k]=step**2*(v[:,i]**2+v[:,j]**2)
        v[:,i]=cc[:,k]*v[:,i]+ss[:,k]*v[:,j]
        g[:,i]=cc[:,k]*g[:,i]+ss[:,k]*g[:,j]
    return grad,norm

def gradgrid(res,x,w,u,z,e):
    w32=w.astype('f')
    x32=x.astype('f')
    v=u.reshape(-1,76)
    # Mixed precision only in the proposal direction. Acceptance uses doubles.
    gx=(x32@res.astype('f')).reshape(len(w),w.shape[2],D)
    gp=(w32@gx).reshape(-1,D)
    b2=np.sum((w32@x32.reshape(len(w),w.shape[2],D))**2,axis=2).reshape(-1,1)
    g=np.empty_like(v)
    for k in range(0,len(v),192):
        st=slice(k,k+192)
        g[st]=(unpack(gp[st])@v[st,:,None])[:,:,0]
    grad,diag=pullback(v,g,z,e)
    return grad,diag*b2
def optimize(z,e,w,h,steps,seed=711,chance=.07):
    rng=np.random.default_rng(seed)
    old=np.inf
    history=[]
    best=z
    start=monotonic()
    for it in range(steps+1):
        u=unit(decode(z,e,10)[0]).reshape(65,60,76)
        x=blocks(proj(u),w)
        gram=dsyrk(1.,x.T,lower=1)
        res=gram+np.tril(gram,-1).T-h
        val=float(np.linalg.norm(res))
        accept=val<old
        if accept:
            old=val
            best=z
        else:chance*=.44
        print('angular',it,val,accept,chance,monotonic()-start,flush=True)
        history.append(dict(step=it,error_2=val,accepted=accept))
        if it>=steps or chance<.001:break
        if accept:
            grad,curv=gradgrid(res,x,w,u,z,e)
            moves=np.rint(np.clip(-grad/(curv+1.e-16),-3.,3.)).astype(np.int32)
            moves[curv<1.e-16]=0
        mask=rng.random(z.shape)<chance
        # Moving past the half-turn boundary flips a subtree. Exclude such
        # proposals since the tangent formula assumes continuity of the lift.
        z=np.clip(best+moves*mask,0,511)
    return best,history
def run(c,steps,rounds,continuation=0):
    z,e,u,w0,o0=original()
    z=gauge(u,e,10)
    path=f'grid{c}'
    with np.load(CACHE/'femoco_ref_cache.npz') as data:h=data['H2_mat']
    w=np.load(f'fits/ten{c}.npz')['W']
    history=[]
    if continuation:
        z=np.load('fits/'+path+'_angles.npz')['z']
        w=np.load('fits/'+path+'.npz')['W']
        path+='p'
    for j in range(rounds):
        z,stats=optimize(z,e,w,h,steps,411+j+(101 if continuation else 0),.026 if continuation else .07)
        history.append(stats)
        np.savez('fits/'+path+'_angles.npz',z=z)
        Path('fits/'+path+'_angles.json').write_text(json.dumps(history,indent=2))
        u=unit(decode(z,e,10)[0]).reshape(65,60,76)
        w=minimize_blocks(u,w,np.zeros((65,c)),h,c,13,path)
if __name__=='__main__':
    import sys
    run(*map(int,sys.argv[1:]))
