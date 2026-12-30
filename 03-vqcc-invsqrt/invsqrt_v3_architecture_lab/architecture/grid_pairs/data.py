"""Form the legal prefix relations from the frozen 16 truth tables."""
from pathlib import Path
import sys,os,hashlib,json
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
GRID=HERE.parent/'grid'
sys.path.insert(0,str(GRID))
import numpy as np
from tables import Predicates
from extend import address
from lattice import normalized,batches,N,read
def sha(f):
    m=hashlib.sha256()
    with Path(f).open('rb') as src:
        for b in iter(lambda:src.read(1<<20),b''):m.update(b)
    return m.hexdigest()
def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2)+'\n')
def make():
    tables=Predicates()
    hsh=hashlib.sha256()
    db=np.empty(N,np.uint64)
    hist=read(GRID/'tables.json')
    assert tables.sha==hist['controllers_sha256']
    for x in batches():
        _,q,d,g=normalized(x)
        w=(g&32767)|((1^((g>>14)&1))<<16)
        for j in range(15,-1,-1):
            idx=address(q-128,w,j)
            f=(tables.data[j,idx>>3]>>(idx&7))&1
            w^=f.astype(np.int64)<<j
        hsh.update(((w^65536)-65536).astype('<i4').tobytes())
        db[x[0]-1:x[-1]]=(q-128)<<32|(g&32767)<<17|w
    assert hsh.hexdigest()==hist['code_sha256']
    uniq=np.unique(db)
    assert len(uniq)==len(np.unique(uniq>>17))
    uniq.astype('<u8').tofile(HERE/'legal.u64')
    save('inputs.json',dict(inputs=N,distinct=len(uniq),controllers_sha256=tables.sha,
         H_sha256=hsh.hexdigest(),legal_sha256=sha(HERE/'legal.u64')))
    print('legal cases',len(uniq),flush=True)
if __name__=='__main__':make()
