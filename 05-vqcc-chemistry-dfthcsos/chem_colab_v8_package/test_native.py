from pathlib import Path
import tempfile,shutil,os,sys
D=Path.cwd()
S=next(D.parent.parent.glob('chem_astra_gpu96_2x*'))
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
tmp=D.parent/'native_test'
tmp.mkdir(exist_ok=True)
if True:
    for f in [*D.glob('*.py'),*S.glob('*.dll')]:
        shutil.copyfile(f,Path(tmp)/f.name)
    sys.path[:0]=[str(tmp),str(D)]
    import batch96,polish96,jointfit96,leader96,ledger96,endgame96
    import numpy as np,sym85,sym87
    rng=np.random.default_rng(42)
    for n in (1219,1346):
        x=rng.integers(0,64,(n,5),dtype='u1')
        x^=(x&32)<<1
        y=np.zeros_like(x)
        ops,m=sym85.compile80(y,x,use_gauge=False,seed=80,beam=0)
        z=sym85.verify_trace(ops,y,x)
        v=sym87.replay(ops,[sym87.packed(row) for row in y],[sym87.packed(row) for row in x])
        print(n,z,v)



