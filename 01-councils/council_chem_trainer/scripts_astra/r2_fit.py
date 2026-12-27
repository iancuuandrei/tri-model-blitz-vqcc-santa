"""Audit the S2 checkpoint and isolate the H0 choice on a shared FP64 Riemannian solver.
Run with -B and existing peer source directories. Only r2_* files in scripts_astra are written."""
from engine import *
import types, importlib
FABLE=HERE.parent/'scripts_fable'
NEON=HERE.parent/'scripts_neon'
assert (FABLE/'cache').is_dir() and (FABLE/'results').is_dir()
sys.path[:0]=[str(FABLE),str(NEON)]
import tlab as T
T.time=types.SimpleNamespace(time=time.process_time)
def checkpoint(suffix='0.01'):
    path=FABLE/'cache'/f'basin_S2_k{suffix}.npz'
    z=np.load(path,allow_pickle=False)
    assert np.array_equal(ids,z['tie']) and np.array_equal(ids,T.subset2(6,40))
    u=z['U'].copy();w=z['W'].copy()
    assert abs(err(u,w)-float(z['e_mHa']))<1e-8
    return u,w,sha(path)
def stats(u,w):
    y=model(u,w)[1];a=add(w@y)
    return dict(e=err(u,w),l1=np.abs(w).sum(),risk=dot(a,a))
class Metric(T.ProbU):
    def __init__(self,md,style):super().__init__(md);self.style=style
    def metric(self,x,cache,kron=True):
        if self.style=='kron':return super().metric(x,cache,True)
        if self.style=='diag':return super().metric(x,cache,False)
        u,w=self.split(x);Z,P0,Y,e=cache
        state=(u,P0,Y.reshape(R,C,P),add(w@Y.reshape(R,C,P)),None,e)
        sol=metric(state,w,self.style,None,None,.0001)
        return None,lambda v:.25*sol(v)
def run(style,init,seconds):
    md=T.Model(M,ids,C);p=Metric(md,style)
    u,w=start(42) if init=='polar' else md.random_init(17)
    x=p.join(u,w)
    hist=[];t0=time.perf_counter();cpu=time.process_time()
    seen={}
    class Trace:
        def append(self,row):
            i,tm,l=row
            for key,flag in [('t8',tm>=8),('t24',tm>=24),('t30',tm>=30),('t60',tm>=60),
                             ('i1000',i==1000),('i2500',i==2500),('i5000',i==5000)]:
                if flag and key not in seen:seen[key]=dict(it=i,cpu=tm,e=np.sqrt(l)*1000)
            hist.append(row)
    x,_=T.plbfgs(p,x,10**6,mem=15,update=50,tmax=seconds,hist=Trace())
    row=dict(init=init,style=style,requested=seconds,cpu=time.process_time()-cpu,wall=time.perf_counter()-t0,
             evals=md.evals,it=len(hist),initial=err(u,w),observation=seen,**stats(*p.split(x)))
    return row
if __name__=='__main__':
    m=T.load_m(24)
    assert np.max(abs(m-M))<1.e-12
    refs={}
    for s in ['0','0.003','0.01','0.03','0.1']:
        u,w,d=checkpoint(s);refs[s]=dict(**stats(u,w),sha=d)
    out=dict(reference=refs,tensor_max_error=np.max(abs(m-M)),incidence_identical=True,
             common_seed=17,baselines=[])
    print(out,flush=True)
    for k,i,sec in [('kron','random',90),('row','random',30),('kron','polar',30),
                    ('row','polar',30),('schur','polar',30)]:
        row=run(k,i,sec);print(row,flush=True)
        out['baselines'].append(row);out['peak']=peak();save('r2_fit.json',out)
