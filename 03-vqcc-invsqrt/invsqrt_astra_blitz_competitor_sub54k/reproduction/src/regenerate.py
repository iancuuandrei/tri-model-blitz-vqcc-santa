# SPDX-License-Identifier: Apache-2.0
"""Cold reproduction path. Python 3.13, g++ 13 and the dependencies in requirements.txt."""
import os,subprocess,sys,json,shutil,gc
from pathlib import Path
src=Path(__file__).resolve().parent
root=src.parent
work=root/'work'
work.mkdir(exist_ok=True)
os.environ.update(TEMP=str(work),TMP=str(work),TMPDIR=str(work),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(*a):
    print(*a,flush=True)
    subprocess.run(list(map(str,a)),cwd=root,check=True)
def cache():
    from model import np,target,front,LIMIT
    x=np.arange(1,LIMIT+1,dtype=np.int32)
    tar,tol=target(x)
    np.savez(work/'ref.npz',target=tar,tol=tol)
    del tar,tol
    for f in (5,4):
        k,q,_,_,p,*_=front(x,f)
        np.savez(work/f'front{f}.npz',k=k,q=q,p=p)
        print('regenerated input set',f,len(p),flush=True)
def calibrate():
    from search_offset import fitcurve
    from curve import COEF
    new=tuple(fitcurve(5,1,1,5,False))
    assert new==COEF, 'CP-SAT selected a different witness, check solver version'
    (work/'coefficients.json').write_text(json.dumps(new)+'\n')
def confirm():
    from model import np,main,target,front
    from curve import correction
    from scale import CODE
    a=json.loads((work/'angles33.json').read_text())
    assert a['rot']==33 and a['margin']>0
    x=np.arange(1,256,dtype=np.int32)
    k,q,_,_,p,*_=front(x,5)
    u=2*p+correction()[(p>>7)+2048]
    u^=np.array(CODE,dtype=np.int32)[k-7]
    y,_=main(q,u)
    assert np.all((u>=-524288)&(u<524288)&(y>=2**25)&(y<2**26))
    target_,tol=target(x)
    W=y.astype(np.int64)<<k
    phase=((W.astype(np.uint64)>>33)<<61)+np.uint64(1<<61)
    for j,ang in enumerate(a['angles']):
        phase+=((~W>>j)&1).astype(np.uint64)*np.uint64(ang%(1<<64))
    assert np.min(tol-np.abs((phase-target_).view(np.int64)))>=a['margin']
    emitted=src/'angles.json'
    if emitted.exists():
        assert json.loads(emitted.read_text())['angles']==a['angles']
    emitted.write_text(json.dumps(a,indent=2),encoding='ascii',newline='\n')
    print('angle certificate',a['margin'],flush=True)
def regenerate():
    binary=work/('ranges.exe' if os.name=='nt' else 'ranges')
    run(os.environ.get('CXX','g++'),'-std=c++17','-O3','-march=native',src/'field_sweep.cpp','-o',binary)
    run(binary,5,0,0,work/'interval5.bin')
    py=sys.executable
    for action in ('coefficients','inputs'):
        run(py,'-B',__file__,action)
    run(py,'-B',src/'checkcurve.py')
    confirm()
    run(py,'-B',src/'build.py','output')
    run(py,'-B',src/'build.py','q35','--q35')
if __name__=='__main__':
    if len(sys.argv)==1:regenerate()
    elif sys.argv[1]=='inputs':cache()
    elif sys.argv[1]=='coefficients':calibrate()
    elif sys.argv[1]=='check':confirm()
    else:raise SystemExit('unexpected mode')

