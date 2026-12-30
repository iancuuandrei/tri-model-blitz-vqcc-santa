# SPDX-License-Identifier: Apache-2.0
"""Finite-difference and congruence checks with synthetic row perturbations."""
from common import *
import grids
from orientation import frame
from shared_residue import chart
def objective(th,ed,w,refmat):
    u=dm.reconstruct_u_vectors(th/np.pi,ed)
    y=w.T@pack(u[:,:,None]*u[:,None,:])
    return np.linalg.norm(y.T@y-refmat)**2
records=[]
for tag in grids.arms:
    name,s,mid=grids.spec(tag)
    e=np.load('inputs/tree_stiffpack.npy')
    z=np.load('inputs/CPU15.npz' if name.startswith('15') else 'inputs/continuous/'+name+'.npz')
    u=z['U'].reshape(-1,76)
    x,amp,cc=chart(u,e,mid[76:,:5]//64)
    assert np.array_equal(cc,mid[76:])
    rec=dm.reconstruct_u_vectors((x+cc)/64,e)
    err=np.max(abs(abs(np.sum(u*rec,1))-1))
    rng=np.random.default_rng(755)
    c=np.arange(len(mid))//16
    h=rng.integers(16,size=(c[-1]+1,75))[c] % s
    if tag.startswith('shared'):h[:,35:]=np.tile(h[:,35:40],(1,8))
    q=mid+h+np.clip(np.rint((rng.normal(size=mid.shape)*17-h)/s),-32/s,32/s-1)*s
    q[:,s==1]+=rng.integers(0,128,size=q[:,s==1].shape)
    qg=frame((q%128).astype('u1'),e,mid)[0]
    assert np.array_equal(grids.endpoint(q[76:]*grids.STEP,e,tag),qg[76:])
    n=grids.check(qg,tag)
    v=dm.reconstruct_u_vectors(q/64,e);v2=dm.reconstruct_u_vectors(qg/64,e)
    loss=np.max(abs(1.-abs((v*v2).sum(1))))
    assert max(loss,err)<1e-12
    records.append(dict(tag=tag,chart=err,orientation=loss,constrained=n))
v=rng.normal(size=60);a=rng.normal(size=60);s=rng.choice([1,4,8,16],size=60)
h=rng.integers(0,16,size=60)%s
def penalty(z):return np.sum((s*np.sin((64*z-np.pi*h)/s))**2)/4096
approx=(penalty(v+a*1e-7)-penalty(v-a*1e-7))/2e-7
exact=(s*np.sin(2*(64*v-np.pi*h)/s)/64)@a
assert abs(approx-exact)<1e-8
save('checks/grid_tests.json',dict(records=records,guide_finite_difference=approx,guide_exact=exact,rss_peak=peak()))
print(records,peak())
