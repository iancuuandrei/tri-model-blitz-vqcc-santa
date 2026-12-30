from pathlib import Path
import tempfile,sys,os
sys.path.insert(0,str(Path.cwd()))
import gpu_v8 as g
import numpy as np
from v8_utils import snapshot,restore,sha
assert not g.t.cuda.is_initialized()
class Fake:
    def __init__(self,*args,**kw):
        self.free=self
        self.accepted=0
    def fill_(self,x):pass
    def setmode(self,x):pass
    def set_guide(self,*x):pass
    def full(self,x):return 0.,1.
    def state(self):return self.x
    def solve(self,a,b,n,*args,**kw):
        self.x=(a,b)
        if hasattr(self,'snapshot96'):
            for j in range(1000,n+1,1000):self.snapshot96(j)
        self.accepted+=n
        return a,b,n
class Log:
    def __init__(self,d):self.path=d;d.mkdir(parents=True,exist_ok=True)
    def __call__(self,*a,**kw):
        if kw.get('wave')==120:raise InterruptedError
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    old=g.ROOT
    g.ROOT=root
    g.Engine=g.Guided=Fake
    g.angular_costs=lambda th,*a:np.ones_like(th)
    for name,r,c,start in [('k137',11,37,137000),('r9',9,48,55500),('r10',10,43,62000)]:
        import shutil
        shutil.copytree(old/'cold'/name,root/'cold'/name)
        log=Log(root/'runs'/name)
        for end in (250000,375000):g.continuous(log,None,None,name,r,c,42,end)
        m,z=restore(log.path/'s375000')
        assert m['steps']==375000 and z['w'].shape==(r,127,c)
    g.waves=lambda n,d:list(range(1,121))+[332,1072,3462,11182,25008,n]
    log=Log(root/'runs'/'test')
    try:g.lock(log,None,None,'k137/s375000',1280)
    except InterruptedError:pass
    assert (log.path/'resume80/run.json').exists()
    Log.__call__=lambda *a,**k:None
    g.lock(log,None,None,'k137/s375000',1280)
    assert restore(log.path/'final')[1]['locked'].all()
    assert not g.t.cuda.is_initialized()
    print('CPU simulated restart passed for 3 shapes and interrupted locking')

