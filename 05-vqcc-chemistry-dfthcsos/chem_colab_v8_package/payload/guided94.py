# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted from #83 quantize.py and relock.py. Chart only.
from apex import Engine,np,t,gpu,N,dm
class Guided(Engine):
    """Weak periodic guidance just ahead of the hard locks.

    At each wave freeze the sensitivity estimate h = ||a||^2 * amp^2.
    Near a word the local quadratic loss is h * delta_theta^2. A small
    fraction of that curvature favors the next attainable grid without
    changing the copy regularizer. The final all-weight solve has no guide.
    """
    def __init__(self,*args):
        super().__init__(*args)
        self.guide=t.zeros((self.n,N-1),device="cuda",dtype=t.float64)

    def set_guide(self,h,mask,threshold):
        rate=np.clip(.0035*(mask.mean()/.02)**.72,.0004,.055)
        ratio=h/(h+max(1.e-20,threshold))
        self.guide.copy_(gpu(rate*h*(ratio**3)*(~mask)))

    def full(self,x):
        f,e=super().full(x)
        if self.mode:
            a,_=self.split(x)
            f+=float((self.guide*(64*a).sin().square()).sum())/4096.
        return f,e

    def fg(self):
        info,g,d=super().fg()
        if self.mode:
            a,_=self.split(self.trial)
            ga,_=self.split(g)
            info[0].add_((self.guide*(64*a).sin().square()).sum()/4096.)
            ga.add_(self.guide*(128*a).sin()*self.free/64.)
        return info,g,d



def angular_costs(th,w,edges,sub):
    # ||a_i||^2 = (W_i @ Y) @ (W_i @ Y).T,
    # Y Y.T = W.T @ ((U @ U.T)**2) @ W for each private group.
    u=dm.reconstruct_u_vectors(th/np.pi,edges)
    v=u.reshape(*w.shape[:2],N)
    k=(v@v.transpose(0,2,1))**2
    gram=w.transpose(0,2,1)@k@w
    mass=np.einsum("ijk,ijk->ij",w@gram,w).reshape(-1,1)
    return np.maximum(mass,0)*(u*u@sub.T)

def batches(size,turn):
    if turn==1:
        fractions=np.r_[np.geomspace(.001,.12,246),np.geomspace(.12,1.,75)[1:]]
    elif turn==2:
        fractions=np.r_[np.geomspace(.001,.012,70),np.geomspace(.012,.14,176)[1:],
                        np.geomspace(.14,1.,76)[1:]]
    else:
        fractions=np.r_[np.geomspace(.0008,.008,65),np.geomspace(.008,.15,181)[1:],
                        np.geomspace(.15,1.,76)[1:]]
    counts=np.rint(fractions*size).astype(int)
    assert len(set(counts))==len(counts)==320 and counts[-1]==size and np.all(np.diff(counts)>0)
    return counts


