"""Keep a local cache for numerical screening, never read by the emitter."""
from model import *
def catalogue():
    path=ROOT/'front.npy'
    if path.exists():return np.load(path,mmap_mode='r')
    db=np.lib.format.open_memmap(path,mode='w+',dtype=[('k','u1'),('q','u1'),('D','i4'),('target','u8'),('tol','i8')],shape=(N,))
    for x in batches():
        k,q,D=initial(x)
        row=db[x[0]-1:x[-1]]
        row['k']=k;row['q']=q;row['D']=D
        t,tol=reference(x)
        row['target']=t-(offset(x).astype(np.uint64)<<61)
        row['tol']=tol
    db.flush()
    return db
def keys(low):
    db=catalogue()
    i=((db['D'].astype(np.int64)>>low)+(1<<(17-low)))+((db['q'].astype(np.int64)-128)<<(18-low))
    n=db['k'].astype(np.int64)
    x=np.arange(1,N+1,dtype=np.int64)
    t=x<<(2*n)
    t[:3]=[4194301,1527887,1600561]
    lo=np.full((1<<(25-low)),1<<23,dtype=np.int32)
    hi=np.zeros_like(lo)
    np.minimum.at(lo,i,t)
    np.maximum.at(hi,i,t)
    return dict(drop=low,classes=int(np.sum(hi!=0)),colliding_cells=int(np.sum(hi>lo)),samples_in_collisions=int(np.sum(hi[i]>lo[i])),max_gap=int((hi-lo).max()))
if __name__=='__main__':
    db=catalogue();r=[keys(j) for j in (4,3,2,1)]
    print(r);save('spacing.json',r)
