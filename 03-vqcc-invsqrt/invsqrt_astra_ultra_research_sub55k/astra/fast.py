"""Replay the numerical scan faster, with one native CPU thread and Python integer references."""
from digits import *
import subprocess
def build():
    so=ROOT/('run.dll' if os.name=='nt' else 'run.so')
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','run.cpp','-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    f=lib.evaldigits
    f.restype=ctypes.c_int64
    f.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*3
    return f
def fastscan(params,name,tablefunc=tables):
    f=build()
    rec={}
    lookup=[]
    for t in params:
        p,n,J,L,r=t
        tbl=tablefunc(*t)
        a=np.array([-a-1 if s else a for a,s,_ in tbl],np.int32)
        d=np.concatenate([q for _,_,q in tbl]).astype(np.int32)
        rec[str(t)]=dict(rows=len(d),wraps=0)
        lookup.append((a,d))
    for x in chunks(262144):
        ref=reference(x)
        for t,(a,d) in zip(params,lookup):
            p,n,J,L,r=t
            y=np.empty(len(x),U)
            wraps=f(p,n,centre(p,0,0,r),r,len(x),int(x[0]),a.ctypes.data,d.ctypes.data,y.ctypes.data)
            if int(x[0])==1 and tablefunc is tables:
                yy,u=arithmetic(x[:500],t)
                assert np.array_equal(y[:500],yy)
            z=rec[str(t)]
            check(z,x,y,ref)
            z['wraps']+=wraps
    for t,d in rec.items():print(t,d['fails'],d['wraps'],d['margin_units'],round(d['max_ratio'],4))
    save(name,dict(variants=rec),['common.py','digits.py','fast.py','run.cpp',tablefunc.__module__+'.py'] if tablefunc is tables else ['common.py','digits.py','fast.py','run.cpp',sys.argv[0]])
if __name__=='__main__':
    fastscan([(p,n,J,L,r) for p in (27,28,29) for n in (24,25) for J,L in ((12,27),(12,26),(12,28),(13,28),(13,27),(13,29)) for r in (3,4)],'scan')

