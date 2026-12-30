from model import *
import ctypes as ct

def envelope(delta):
    dd=ROOT/'calibrate.dll'
    src=ROOT/'calibrate.cpp'
    if not dd.exists() or dd.stat().st_mtime<max(src.stat().st_mtime,(BASE/'digits.cpp').stat().st_mtime):
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-static-libgcc','-static-libstdc++','-shared',str(src),'-o',str(dd)],check=True)
    lib=ct.CDLL(str(dd))
    fn=lib.envelope
    fn.argtypes=[ct.c_void_p]*4
    fn.restype=None
    vals=np.arange(256)
    lut=np.ascontiguousarray((((vals[:,None]>>np.arange(8))&1)@np.pad(np.array(delta,dtype=np.int64),(0,7)).reshape(5,8).T).T)
    t,tm=refs()
    minima=np.full((64,8,89),1<<60,np.int64)
    fn(*(a.ctypes.data for a in [t,tm,lut,minima]))
    return minima

def optimize(cell,b,q,e):
    stride=1<<(2-e)
    a=cell.reshape(1<<b,64>>b,1<<q,8>>q,89).min(axis=(1,3))
    best=a[:,:,::stride].max(axis=2)
    idx=a[:,:,::stride].argmax(axis=2)
    return dict(bits=b,qbits=q,frac=e,margin=int(best.min()),bad=int((best<=0).sum()),table=idx.tolist())

if __name__=='__main__':
    source=json.loads((ROOT/'explore.json').read_text())[5]
    assert source['kw']==dict(l=12,bits=6,qbits=3,fn=4)
    cell=envelope(source['sol']['delta'])
    results=[optimize(cell,b,q,e) for b in range(2,7) for q in range(4) for e in range(3)]
    for t in results:
        if t['bad']<=2:print(t['bits'],t['qbits'],t['frac'],t['margin'],t['bad'])
    (ROOT/'samples.json').write_text(json.dumps(results,indent=2)+'\n')
    np.save(ROOT/'margins.npy',cell)

