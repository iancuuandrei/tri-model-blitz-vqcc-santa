"""An overlapping digit allows a single correction after *nine* linear steps."""
from model import *
import ctypes as ct

def envelope9(scale=2,mb=6,rb=5,db=3,mode=1):
    dd=ROOT/'overlap.dll'
    src=ROOT/'overlap.cpp'
    if not dd.exists() or dd.stat().st_mtime<max(src.stat().st_mtime,(BASE/'digits.cpp').stat().st_mtime):
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-static-libgcc','-static-libstdc++','-shared',str(src),'-o',str(dd)],check=True)
    lib=ct.CDLL(str(dd))
    fn=lib.envelope9
    fn.argtypes=[ct.c_void_p]*4+[ct.c_int]*6
    fn.restype=None
    vals=np.arange(256)
    delta=json.loads((ROOT/'certificate.json').read_text())['angles_delta']
    lut=np.ascontiguousarray((((vals[:,None]>>np.arange(8))&1)@np.pad(np.array(delta,dtype=np.int64),(0,7)).reshape(5,8).T).T)
    t,tm=refs()
    limit=44//scale
    minima=np.full((1<<mb,1<<rb,1<<db,2*limit+1),1<<60,np.int64)
    fn(*(a.ctypes.data for a in [t,tm,lut,minima]),scale,mb,rb,db,limit,mode)
    return minima

def summarize(M,mb,rb,db):
    a=M.reshape(1<<mb,M.shape[0]>>mb,1<<rb,M.shape[1]>>rb,1<<db,M.shape[2]>>db,-1).min(axis=(1,3,5))
    best=a.max(axis=3)
    return [mb,rb,db,int((best<=0).sum()),int(best.min())]
if __name__=='__main__':
    for s in [2,1,4]:
        M=envelope9(s)
        print('scale',s,'full',summarize(M,6,5,3),flush=True)
        for mb,rb,db in [(5,5,3),(5,4,3),(5,5,2),(4,5,3),(6,4,3),(6,5,2),(4,4,2)]:
            print(summarize(M,mb,rb,db),flush=True)
        np.save(ROOT/f'slack{s}.npy',M)

