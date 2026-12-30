from synthesis import *
import subprocess,ctypes as ct

def kernel():
    dd=HOME/'trees.dll';src=HOME/'trees.cpp'
    if not dd.exists() or dd.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-static-libgcc','-static-libstdc++','-shared',str(src),'-o',str(dd)],check=True)
    import shutil
    with os.add_dll_directory(str(Path(shutil.which('g++')).parent)):
        lib=ct.CDLL(str(dd))
    fn=lib.solve14
    fn.argtypes=[ct.c_void_p]*2;fn.restype=ct.c_int
    return fn
def best(fn,masks):
    out=np.zeros(3*16384,np.int32)
    assert np.all(masks!=0) and masks.flags.c_contiguous and masks.dtype==np.uint32
    n=fn(masks.ctypes.data,out.ctypes.data)
    idx=iter(map(int,out[:n]))
    def walk():
        j=next(idx)
        if j<0:
            s=next(idx)&0xffffffff
            return min((12-i for i in range(32) if s>>i&1),key=lambda j:(abs(j),j))
        return [j,walk(),walk()]
    t=walk()
    assert next(idx,None) is None
    return t

def masks_for(floor):
    low,high,score=bounds(floor)
    # Once the old low digits are obtained affinely we need no Lipschitz
    # restriction. The short decrement still requires T<=0 in the center.
    a=low.ravel();b=high.ravel()
    mask=(((1<<(13-a))-1)^((1<<(12-b))-1)).astype(np.uint32)
    return mask,score
if __name__=='__main__':
    fn=kernel()
    counts=[]
    for floor in [1,10000000,15000000,20000000,20681803]:
        masks,score=masks_for(floor)
        root=best(fn,masks)
        table,n=expand(root)
        margin=int(np.take_along_axis(score,table[:,:,:,None]+22,axis=3).min())
        counts.append([floor,n,margin])
        print(floor,n,margin,flush=True)
        if floor==20000000:save('freeorder.json',dict(binary_tree=root,leaves=n,minimum_cell_slack=margin))
    save('minima.json',counts)

