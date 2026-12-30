"""Independent expected phase words and integer tolerances for the native decoder."""
from build import *
from rate import batches,reference
def generate():
    data=ROOT/'expected.bin'
    with data.open('wb') as f:
        words_hash=hashlib.sha256()
        for x in batches():
            k,q,p,u,y,r=o.nu(x)
            obs=w.pairroute.observable(y,k)
            words_hash.update(obs.astype('<i8').tobytes())
            target,tol=reference(x)
            yr=(obs.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
            for i,di in enumerate(model['fit']['delta']):
                yr+=(((obs>>i)&1)*di).astype(np.uint64)
            a=np.column_stack([yr,target,tol.astype(np.uint64)])
            f.write(a.astype('<u8').tobytes())
    assert words_hash.hexdigest()==model['phase_word_sha256']
    print(data.stat().st_size,words_hash.hexdigest(),flush=True)
if __name__=='__main__':generate()

