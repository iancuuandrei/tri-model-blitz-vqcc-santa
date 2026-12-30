# SPDX-License-Identifier: Apache-2.0
"""Single-worker Windows CPU harness. Run from this directory with python -B."""
import os, sys, pathlib, ctypes as ct, hashlib, json, time, atexit, csv
from pathlib import Path
assert os.name=='nt'
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1',TEMP=str(HERE),TMP=str(HERE))
sys.dont_write_bytecode=True
k32=ct.WinDLL("kernel32",use_last_error=True)
stage=Path(sys.argv[0]).stem
light=stage in ('dual88','subspace88','headroom88','sens88','focused88','lambda88','refine6','audit88','copy88','deep6','validate88')
limit=116 if light else (196 if stage in ('shapeplus88','lock88') else 316)
if not k32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4*1024**2),ct.c_size_t(limit*1024**2),4):
    raise ct.WinError(ct.get_last_error())
import psutil
ps=psutil.Process()
# Allow one active compute lane even when Windows creates helper threads.
cpus=ps.cpu_affinity()
ps.cpu_affinity([cpus[min(20 if light else 8,len(cpus)-1)]])
def peak(): return ps.memory_info().peak_wset
start=time.time()
@atexit.register
def record():
    x=dict(pid=os.getpid(),start=start,seconds=round(time.time()-start,3),argv=sys.argv,peak_rss=peak(),threads=ps.num_threads(),torch='torch' in sys.modules,cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),omp=os.environ.get('OMP_NUM_THREADS'),blas=os.environ.get('OPENBLAS_NUM_THREADS'),mkl=os.environ.get('MKL_NUM_THREADS'))
    x.update(cap_mib=limit,affinity=ps.cpu_affinity(),worker_cpu_times=[(tr.user_time+tr.system_time) for tr in ps.threads() if tr.user_time+tr.system_time>.05])
    with open('resource_ledger.jsonl','a') as f:f.write(json.dumps(x)+'\n')
    assert x['peak_rss']<=350000000 and not x['torch']
import numpy as np
SOTA=HERE.parent
V=SOTA.parent/'data/official/verifiers/dfthcsos'
SRC=SOTA/'chem_astra_v6apex_rtx5050_allgreen'
TREE=SOTA/'chem_astra79_sub170ccx_and_tree_lab'/'tree_max_followers.npy'
sys.path.insert(0,str(V.parent))
from dfthcsos.scoreinfra import reference as rr,dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
N=76
ii,jj=np.tril_indices(N)
D=len(ii)
fac=np.where(ii==jj,1.,np.sqrt(2.))
fixed=rr.load_fixed_shifts()
S=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype(float)
beta=float(fixed['H1_I'].item())-.5*np.trace(S)
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,d):
    Path(path).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n',encoding='utf8')
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def rows(path,data):
    with open(path,'w',newline='',encoding='utf8') as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]))
        out.writeheader();out.writerows(data)
def base(c):return SRC/('submission_base_11_127_%d.npz'%c)
def f10():return SRC/'submission_11_127_37_f10_sweep10.npz'
def reference():
    with np.load('small.npz') as z:d=dict(z)
    d['tei']=np.load('tei.npy',mmap_mode='r')
    d['ecore']=float(d['ecore']);d['electrons']=int(d['electrons'])
    return d
def metric(t,q,w,o,bits=7,ref=None):
    if ref is None:ref=reference()
    m=dm.evaluate_dfthc_angle_words(q,w,o,S,beta,ref,brot=bits,tree_edges=t,energy_upper=rr.UPPER_ENERGY)
    m['chemistry_pass']=bool(m['error_1']<=.020 and m['error_2']<=.020 and m['gap_in_domain'] and m['Lambda']>49 and m['E_gap']>3.914898)
    return m
def decode(q,t,bits=7):
    return dm.reconstruct_u_vectors(np.asarray(q)/2**(bits-1),t)
def hprime(u,w,o):
    h=np.load('small.npz')['h1_thc']
    x=dm.reconstruct_x(u.reshape(*w.shape[:2],N),w)
    x=np.tril(x)+np.swapaxes(np.tril(x,-1),-1,-2)
    return dm.build_h1_prime(h,S,beta,rr.ELECTRONS,o,x)
def pack(u):return u[:,ii]*u[:,jj]*fac
def target():return np.load('M.npy',mmap_mode='r')
def check(t):
    m=np.zeros(N,int);seen={0}
    for p,c in t:
        assert p in seen and c not in seen;seen.add(c)
    assert len(seen)==N
    fail=[]
    for j in reversed(range(75)):
        p,c=t[j]
        if m[p]!=m[c]:fail.append(j)
        m[p]^=1<<(j%5)
    return not fail,int(m[0])
def from_archive(path):
    with np.load(path) as a:
        return a['tree_edges'],a['angle_words'],a['W'],a['H2_I']-a['W'].sum(1)
def continuous(c):
    p=SRC/'runs'/('A' if c==42 else 'D')/'continuous/gap_corrected'
    for k,d in read(p/'state.json').items():
        assert sha(p/(k+'.npy'))==d
    u,w,o=(np.load(p/(n+'.npy')) for n in ('u','w','o'))
    return u.reshape(-1,N)/np.linalg.norm(u.reshape(-1,N),axis=1)[:,None],w,o
def controls():
    out={}
    for path in (base(37),base(42),f10()):
        t,q,w,o=from_archive(path)
        v=metric(t,q,w,o)
        print(path.name,check(t),v,peak(),flush=True)
        assert v['chemistry_pass']
        out[path.name]=dict(sha=sha(path),safe=check(t),metrics=v)
    dump('baseline.json',out)
if __name__=='__main__':
    ref=rr.load_reference(rr.check_fcidump())
    print('reference loaded',peak(),flush=True)
    np.savez('small.npz',**{k:v for k,v in ref.items() if k!='tei'})
    np.save('tei.npy',ref['tei'])
    M=np.empty((D,D))
    for i,(p,q) in enumerate(zip(ii,jj)):
        M[i]=ref['tei'][p,q,ii,jj]*fac[i]*fac
    del ref
    sl=S[ii,jj]*fac;eye=(ii==jj)*1.
    M+=.5*np.outer(sl,eye);M+=.5*np.outer(eye,sl)
    np.save('M.npy',M)
    eig=np.linalg.eigvalsh(M)[::-1]
    np.save('spectrum.npy',eig)
    tail=(np.cumsum(np.maximum(eig,0)[::-1]**2)[::-1]+(np.minimum(eig,0)**2).sum())**.5
    print('rank floor',np.argmax(tail<=.02),'eig',eig[:5],eig[-5:],'tail',tail[[289,290,405,407,430,462]],'peak',peak(),flush=True)
    del M
    controls()
