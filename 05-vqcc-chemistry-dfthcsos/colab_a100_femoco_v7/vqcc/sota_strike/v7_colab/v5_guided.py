# SPDX-License-Identifier: Apache-2.0
# Modified in V5-APEX for private charts of arbitrary allowed shape.
"""V5-APEX adapter. No device discovery or imports of local lab bootstrap.
Supply Guided and gpu from the host, plus a verified pair or bank release.
All tensors used during graph capture have stable storage.
"""
import ctypes as ct
import hashlib,json,os
from pathlib import Path
import numpy as np
STEP=np.pi/64
def _sig(x):return ((np.asarray(x).astype('i8')+64)%128-64)
def _parity(n,offset,ms):
    m=np.asarray(ms,'u2')
    v=np.bitwise_count(m&np.arange(offset,offset+n,dtype='u2')[:,None])&1
    return (v@(1<<np.arange(len(m)))).astype('u2')
class FixedBook:
    def __init__(self,archive,dll=None):
        archive=Path(archive)
        info=json.loads(archive.with_suffix('.constraints.json').read_text())
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=info['sha256']:raise ValueError("archive checksum")
        if "global_H" in info:raise ValueError("use a local transition codebook, not global parity projection")
        with np.load(archive,allow_pickle=False) as z:
            self.tree=z['tree_edges'];self.w=z['W'];self.q=z['angle_words']
        self.size=76+self.w.shape[0]*self.w.shape[1]
        if self.size>1473 or self.q.shape!=(self.size,75):raise ValueError("invalid private chart")
        self.lib=ct.CDLL(str(Path(dll or Path(__file__).with_name('trellis.dll' if os.name=='nt' else 'libtrellis.so')).resolve()))
        self.lib.project.argtypes=[ct.c_int]*3+[ct.c_void_p]*7+[ct.c_int,ct.c_double]
        self.lib.project.restype=ct.c_int
        self.plans=[];used=set()
        for p in info['plans']:
            a=p['idx'];k=p['k']
            if used.intersection(a) or not (1<=k<=10 and len(a)<=32):raise ValueError("overlapping or unsupported checks")
            if len(a)!=10 or a!=list(range(a[0],a[0]+10)) or a[0]%5 or a[-1]>=75:
                raise ValueError("must pair two consecutive batches")
            if not np.array_equal(p['P'][:5],p['P'][5:]):raise ValueError("asymmetric transition masks")
            used.update(a)
            lut=np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*np.asarray(p['P'])[:,None,:]).astype('u2'),axis=2)
            tag=np.array(p['labels'],'u2') if 'labels' in p else _parity(self.size,0,p['masks'])
            if tag.shape!=(self.size,) or lut.shape!=(len(a),64) or max(int(lut.max()),int(tag.max()))>=1<<k:raise ValueError("tag or lut")
            pos=np.arange(len(tag))
            if np.any(tag^tag[pos//16*16]^tag[pos%16]^tag[0]): raise ValueError("not M16 separable")
            self.plans.append((a,k,np.ascontiguousarray(lut),tag))
        self.check(self.q,0)
    def check(self,q,start=76):
        if not np.all((q>>6)==((q>>5)&1)):raise ValueError("canonical word required")
        for a,k,lut,tag in self.plans:
            codes=np.bitwise_xor.reduce(lut[np.arange(len(a)),q[:,a]&63],axis=1)
            if not np.array_equal(codes,tag[start:start+len(q)]):raise ValueError("hard code mismatch")
    def project(self,theta,h,locked,start=76):
        # The zero-cost original labels remain feasible after any subset is committed from a feasible word set.
        t=np.asarray(theta,dtype=np.float64)/STEP;h=np.asarray(h,dtype=np.float64)
        if t.ndim!=2 or t.shape[1]!=75 or t.shape!=h.shape or t.shape!=locked.shape or locked.dtype!=np.bool_ or start<0 or start+len(t)>self.size:raise ValueError("projection shape")
        if not (np.isfinite(t).all() and np.isfinite(h).all() and h.min()>=0 and h.max()<1e10 and np.max(np.abs(t))<1e6):raise ValueError("invalid input")
        r=np.rint(t).clip(-32,31)
        if np.max(abs(t[locked]-r[locked]),initial=0)>1e-8:raise ValueError("locked word off-grid or outside canonical chart")
        q=(r.astype(int)%128).astype('u1');z=q.copy()
        for a,k,L,tag in self.plans:
            goals=np.ascontiguousarray(tag[start:start+len(t)])
            hh=np.ascontiguousarray(np.where(locked[:,a],1.e50,h[:,a]))
            g=np.ascontiguousarray(np.where(locked[:,a],0.,2*hh*(r[:,a]-t[:,a])))
            ref=np.ascontiguousarray(q[:,a]);out=np.empty_like(ref)
            price=np.empty((len(t),1<<k))
            status=self.lib.project(len(t),len(a),k,ref.ctypes.data,g.ctypes.data,hh.ctypes.data,L.ctypes.data,
                       price.ctypes.data,goals.ctypes.data,out.ctypes.data,63,-1.)
            if status:raise ValueError(("no permitted codeword",status))
            z[:,a]=out
        if not np.array_equal(q[locked],z[locked]):raise ValueError("infeasible partial lock")
        self.check(z,start)
        return z
def guided_class(Guided,gpu):
    class V5Guided(Guided):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.prox_weight=self.guide.clone().zero_()
            self.prox_target=self.guide.clone().zero_()
        def bind(self,target,weight):
            # Call outside the solve graph, once per wave. Leave the existing V4 beta and metric intact.
            self.guide.zero_()
            self.prox_target.copy_(gpu(target))
            self.prox_weight.copy_(gpu(weight))
        def full(self,x):
            f,e=super().full(x)
            if self.mode:
                a,_=self.split(x)
                f+=float((self.prox_weight*(a-self.prox_target).square()).sum())
            return f,e
        def fg(self):
            info,g,d=super().fg()
            if self.mode:
                a,_=self.split(self.trial);grad,_=self.split(g)
                err=a-self.prox_target
                info[0].add_((self.prox_weight*err.square()).sum())
                grad.add_(2*self.prox_weight*err*self.free)
            return info,g,d
    return V5Guided
def relock(engine,book,angular_costs,splitmass,steps=80,probe=None):
    """Warm start the 76-orbital private chart. Yield feasible hard two-body proposals to the caller.
    Use the original release as the incumbent. A caller must still recover and gate both sectors.
    """
    if not np.array_equal(engine.edges,book.tree) or not np.array_equal(engine.tie.ravel(),np.arange(book.size-76)):
        raise ValueError("the book uses the release's physical row order and tree")
    th=_sig(book.q[76:])*STEP;w=book.w.copy()
    sub=splitmass(book.tree);locked=np.zeros_like(th,bool)
    h=angular_costs(th,w,book.tree,sub)
    stiff=h>np.quantile(h,.72)
    for it,rho in enumerate((.18,.32,.6,1.05,1.8,3.2)):
        h=angular_costs(th,w,book.tree,sub)
        z=book.project(th,h,locked)
        target=_sig(z)*STEP
        engine.bind(target,rho*h*np.where(stiff,6.,1.)*(~locked))
        th,w,_=engine.solve(th,w,steps,"v5_prox",locked=locked,check=it==0)
        cand=book.project(th,angular_costs(th,w,book.tree,sub),locked)
        if probe is not None:probe(it,cand.copy(),w.copy())
        # Lock only a subset of a jointly feasible projection.
        if it>=2:
            remaining=int((~locked).sum())
            n=remaining if it==5 else int(.32*remaining)
            ids=np.argsort(np.where(locked,-1.,h).ravel(),kind='stable')[::-1][:n]
            locked.ravel()[ids]=True
            th[locked]=(_sig(cand)*STEP)[locked]
    assert locked.all()
    engine.bind(th,np.zeros_like(th))
    th,w,_=engine.solve(th,w,max(steps,350),"v5_weights",locked=locked)
    q=(np.rint(th/STEP).astype(int)%128).astype('u1')
    book.check(q)
    if not np.array_equal(q,cand):raise ValueError("weights-only solve changed a hard lock")
    return q,w