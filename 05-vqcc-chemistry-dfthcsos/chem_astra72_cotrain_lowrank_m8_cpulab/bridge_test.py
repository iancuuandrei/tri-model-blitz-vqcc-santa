# SPDX-License-Identifier: Apache-2.0
"""NumPy contract test of V5 bridge. No torch import, CUDA execution or training claim."""
from lab import *
from v5_guided import FixedBook, guided_class, STEP, _sig, relock
from cpu60 import splitmass
class Array(np.ndarray):
    def clone(self):return self.copy()
    def zero_(self):self.fill(0);return self
    def copy_(self,x):self[:]=x;return self
    def square(self):return self*self
    def add_(self,x):self[...]+=x;return self
def arr(x):return np.asarray(x).view(Array)
class TestHost:
    def __init__(self,book):
        self.tie=np.arange(1764).reshape(28,63);self.edges=book.tree
        self.guide=arr(np.zeros((1764,75)));self.mode=True;self.rng=np.random.default_rng(942)
        self.free=np.ones((1764,75),bool)
    def split(self,x):return x,None
    def full(self,x):return 0.,0.
    def fg(self):
        class Values:
            def __init__(self):self.v=arr(np.zeros(1))
            def __getitem__(self,i):return self.v[i:i+1]
        return Values(),self.guide.clone().zero_(),None
    def solve(self,th,w,steps,tag,locked,check=False):
        self.free=~locked
        # Perturb only the unlocked chart for a feasibility stress test.
        return th+STEP*self.rng.normal(size=th.shape)*.45*self.free,w,0
def costs(th,w,edges,sub):
    u=dm.reconstruct_u_vectors(th/np.pi,edges)
    v=u.reshape(28,63,76);G=(v@v.transpose(0,2,1))**2
    m=(w@(w.transpose(0,2,1)@G@w)*w).sum(2).reshape(-1,1)
    return np.maximum(m,0.)*(u*u@sub.T)
def test(path):
    book=FixedBook(path);rng=np.random.default_rng(893)
    cls=guided_class(TestHost,arr);engine=cls(book)
    theta=_sig(book.q[76:])*STEP
    h=costs(theta,book.w,book.tree,splitmass(book.tree))
    assert np.array_equal(book.project(theta,h+1e-18,np.zeros_like(theta,bool)),book.q[76:])
    fixed=rng.random(theta.shape)<.73
    trial=arr(theta+rng.normal(size=theta.shape)*.04*~fixed)
    v=book.project(trial,h+1e-18,fixed)
    assert np.array_equal(v[fixed],book.q[76:][fixed])
    engine.bind(_sig(v)*STEP,.72*h)
    engine.trial=trial;engine.free=~fixed
    info,g,_=engine.fg()
    vv=arr(rng.normal(size=theta.shape)*engine.free)
    f=lambda t:engine.full(t)[0]
    assert abs(float(info[0][0])-f(trial))<1e-15
    a=float(np.vdot(g,vv));n=(f(trial+1e-6*vv)-f(trial-1e-6*vv))/2.e-6
    assert abs(a-n)<1e-9 and not g[fixed].any()
    probes=[]
    def probe(it,q,w):book.check(q);probes.append(it)
    out,_=relock(engine,book,costs,splitmass,probe=probe)
    assert len(probes)==6;book.check(out)
    return dict(archive=path,sha256=sha(path),numeric=n,analytic=a,probes=probes,locked=int(fixed.sum()),zero_fixed_gradient=True,system=stats())
if __name__=="__main__":
    data=[test(x) for x in sys.argv[1:]]
    print(encode(data));dump('bridge_test.json',data)