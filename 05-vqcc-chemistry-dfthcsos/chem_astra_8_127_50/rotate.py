# SPDX-License-Identifier: Apache-2.0
"""Jacobi copy rotations at all l1 sign-change angles, retaining the best exact pair step."""
import numpy as np
from pathlib import Path
import json
from chem import problem,decode,step,pack,N,factors
from finish import metrics

def energy(a):
    return .25*np.sum(abs(a).sum(1)**2)
def align(x,source):
    r,b,c=x.shape
    # Match the sparse reference columns. A right orthogonal transformation
    # acts on both w and W. It leaves the Gram tensor, h1 and gap invariant.
    ref=np.load('public.npz')
    t=np.concatenate((ref['W'],ref['H2_I'][:,None,:]),axis=1)
    if r==8:
        ref_x=factors(ref['U'],ref['W']).reshape(9,45,-1)
        t=t[np.argsort(np.linalg.norm(ref_x,axis=(1,2)))[::-1][:r]]
    if b!=t.shape[1]:
        t=np.concatenate((t[:,:-1],np.zeros((r,b-t.shape[1],t.shape[2])),t[:,-1:]),axis=1)
    if c<t.shape[2]:
        keep=np.argsort(np.sum(abs(t),axis=1),axis=1)[:,-c:]
        t=np.take_along_axis(t,keep[:,None,:],axis=2)
    if c>t.shape[2]:t=np.pad(t,((0,0),(0,0),(0,c-t.shape[2])))
    l,_,rt=np.linalg.svd(x.transpose(0,2,1)@t)
    y=x@(l@rt)
    return y if energy(y)<energy(x) else x

def jacobi(x,nround=6):
    x=x.copy()
    r,b,c=x.shape
    rng=np.random.default_rng(1168)
    for k in range(nround):
        perm=rng.permutation(c)
        if c%2:perm=np.r_[perm,c]
        before=energy(x)
        for _ in range(len(perm)-1):
            ii,jj=perm[:len(perm)//2],perm[len(perm)//2:][::-1]
            ok=(ii<c)&(jj<c);ii,jj=ii[ok],jj[ok]
            l=x[:,:,ii].transpose(0,2,1);m=x[:,:,jj].transpose(0,2,1)
            # At theta=0+ use the right-hand sign of zero entries.
            sl=np.where(l!=0,np.sign(l),np.sign(m))
            sm=np.where(m!=0,np.sign(m),-np.sign(l))
            first=(l*m<0)
            angles=np.arctan2(np.where(first,abs(l),abs(m)),np.where(first,abs(m),abs(l)))
            # l or m equal to zero gives the initial endpoint, no interior switch.
            angles[(l*m)==0]=np.pi/2
            idx=np.argsort(angles,axis=-1)
            angles=np.take_along_axis(angles,idx,axis=-1)
            def change(initial,jump):
                delta=np.take_along_axis(jump,idx,axis=-1)
                return initial.sum(-1,keepdims=True)-2*(delta.cumsum(-1)-delta)
            A=change(sl*l,np.where(first,sl*l,0))
            B=change(sl*m,np.where(first,sl*m,0))
            C=change(sm*m,np.where(first,0,sm*m))
            E=change(sm*l,np.where(first,0,sm*l))
            cs,sn=np.cos(angles),np.sin(angles)
            values=(A*cs+B*sn)**2+(C*cs-E*sn)**2
            pos=values.argmin(-1)[...,None]
            phi=np.take_along_axis(angles,pos,axis=-1)
            newl=l*np.cos(phi)+m*np.sin(phi)
            newm=m*np.cos(phi)-l*np.sin(phi)
            better=(abs(newl).sum(-1)**2+abs(newm).sum(-1)**2)<(abs(l).sum(-1)**2+abs(m).sum(-1)**2)-1.e-14
            x[:,:,ii]=np.where(better[...,None],newl,l).transpose(0,2,1)
            x[:,:,jj]=np.where(better[...,None],newm,m).transpose(0,2,1)
            perm=np.r_[perm[0],perm[-1],perm[1:-1]]
        if before-energy(x)<1.e-8:break
    return x

def run(name):
    z=dict(np.load(name+'.npz'))
    v=decode(z['angle_words']*step,z['tree_edges'])
    w=z['W'];o=z['H2_I']-w.sum(1)
    x=np.concatenate((w,z['H2_I'][:,None,:]),axis=1)
    h=problem()
    a=metrics(v,w,o,**h)
    y=jacobi(align(x,name))
    new=y[:,:-1]
    result=metrics(v,new,y[:,-1]-new.sum(1),**h)
    print(name,a['Lambda'],result,flush=True)
    for key in ('error_1','error_2','E_gap'):assert abs(result[key]-a[key])<1.e-9
    assert result['Lambda']<=a['Lambda']+1e-10
    z.update(W=new,H2_I=y[:,-1])
    if name!='guarded':np.savez(name.replace('_polish','_rotate')+'.npz',**z)
    return dict(name=name,initial_lambda=a['Lambda'],**result)

if __name__=='__main__':
    import sys
    results=[run(n) for n in sys.argv[1:]]
    Path('rotations_'+sys.argv[1]+'.json').write_text(json.dumps(results,indent=2)+'\n')
