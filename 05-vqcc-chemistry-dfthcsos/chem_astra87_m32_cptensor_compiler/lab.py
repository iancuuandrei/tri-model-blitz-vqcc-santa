# SPDX-License-Identifier: Apache-2.0
"""Native Windows CPU driver. Keep this process policy out of trainer imports."""
import os, sys, json, ctypes as ct, hashlib, time
from pathlib import Path
assert sys.platform == 'win32' and __debug__ and 'numpy' not in sys.modules
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS VECLIB_MAXIMUM_THREADS'.split():
    os.environ[k]='1'
for k in ('TMP','TEMP','TMPDIR'):
    os.environ[k]=str(HERE)
kernel=ct.WinDLL("kernel32",use_last_error=True)
handle=ct.c_void_p(-1)
# QUOTA_LIMITS_HARDWS_MAX_ENABLE. The evaluator's full virtual arrays can page.
if not kernel.SetProcessWorkingSetSizeEx(handle,ct.c_size_t(4194304),ct.c_size_t(32000000 if os.environ.get('CP_SMALL')=='1' else 306000000),4):
    raise ct.WinError(ct.get_last_error())
def rss():
    mem=(ct.c_size_t*11)()
    if not ct.windll.psapi.GetProcessMemoryInfo(handle,ct.byref(mem),ct.sizeof(mem)):
        raise ct.WinError()
    assert mem[1] < 350000000 and os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
    return int(mem[1])
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
def save(p, data):
    Path(p).write_text(json.dumps(data,indent=2,default=lambda t:t.item(),allow_nan=False)+'\n',encoding='utf-8')
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))
S=HERE.parent
V=S.parent/'data/official/verifiers/dfthcsos'
D78=S/'chem_astra_v6apex_rtx5050_allgreen'
D86=S/'chem_astra86_certify_f10_274m_allgreen'
D77=S/'chem_neon77_hybrid_38_47_allgreen'
D79=S/'chem_astra79_sub170ccx_and_tree_lab'
D85=S/'chem_astra85_omega_coupled_cotrain'
BASE={c:D78/f'submission_base_11_127_{c}.npz' for c in (42,37)}
F10=D86/'inputs/submission_11_127_37_f10_sweep10.npz'
PUB=D77/'release/submission.npz'
sys.path.insert(0,str(V.parent))
import numpy as np
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref,costs_prepare as costs
N=76
fixed=ref.load_fixed_shifts()
shift=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype('f8')
beta=fixed['H1_I'].item()-shift.trace()/2
def inputs(path):
    with np.load(path,allow_pickle=False) as z:
        return z['angle_words'].astype('u1'),z['tree_edges'].astype(int),z['W'].astype(float),z['H2_I'].astype(float)-z['W'].astype(float).sum(axis=1)
def decode(q,e):
    return dm.reconstruct_u_vectors(q/64,e)
def assess(q,e,w,o,raw):
    vals=dm.evaluate_dfthc_angle_words(q,w,o,shift,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    vals['passes']=bool(vals['gap_in_domain'] and 3.914898<vals['E_gap']<=2*vals['Lambda'] and vals['Lambda']>49 and max(vals['error_1'],vals['error_2'])<=.020)
    return vals
def model(r,c,ccx,lam):
    m=costs.SpinFreeData_V1(r,127,c,76,10,7)
    a=m.outer_state_prep_qubit_cost()
    b=m.inner_state_prep_qubit_cost()
    p=35+a['persistent']+b['persistent']
    t=max(a['temporary'],b['temporary'],82)
    components=[m.outer_state_prep(),m.inner_state_prep(),m.givens_rotations()]
    total=sum(components)+2*ccx
    return dict(shape=[r,127,c],pass_ccx=ccx,persistent=p,temporary=t,Q=p+t,T_nl=sum(components),components=components,T=total,lambda_eff=lam,score=lam*total*(p+t))
def prepare():
    f=ref.check_fcidump()
    pinfiles=[f,ref.PACKAGED_FIXED_SHIFTS,V/'verify.py',Path(dm.__file__),Path(ref.__file__),Path(costs.__file__),V/'scoreinfra/circuits.py',*BASE.values(),F10,PUB,D79/'tree_max_followers.npy',(D78/F10.name).with_suffix('.widths.json')]
    pins={str(p):sha(p) for p in pinfiles}
    for path,sig in read(D86/'verify_logs/provenance.json')['sha256']['Google'].items():
        if str(V/path) in pins: assert pins[str(V/path)]==sig
    assert sha(PUB)==read(D77/'release/manifest.json')['submission_npz_sha256']
    assert sha(F10)==sha(D78/F10.name)==read((D78/F10.name).with_suffix('.widths.json'))['sha256']
    print('loading official FCIDUMP',rss(),flush=True)
    raw=ref.load_reference(f)
    np.save('tei.npy',raw['tei'])
    np.savez('ref_meta.npz',**{k:z for k,z in raw.items() if k!='tei'})
    h0=raw['h1_thc']-0.5*raw['electrons']*shift+beta*np.eye(N)
    np.save('h0.npy',h0)
    ii,jj=np.tril_indices(N)
    s=np.sqrt(1.+(ii!=jj))
    u=shift[ii,jj]*s
    v=(ii==jj)*1.
    mat=np.empty((len(ii),len(ii)))
    for i,(p,q) in enumerate(zip(ii,jj)):
        mat[i]=raw['tei'][p,q,ii,jj]*s[i]*s+.5*(v[i]*u+u[i]*v)
    np.save('ref_packed.npy',mat)
    del raw, mat
    meta=dict(inputs=pins,cache={k:sha(k) for k in ('ref_packed.npy','tei.npy','ref_meta.npz','h0.npy')},pid=os.getpid(),peak_bytes=rss(),numpy=np.__version__,python=sys.version)
    save('provenance.json',meta)
    raw=reference()
    vals={}
    for c,f in BASE.items():
        t=time.perf_counter()
        q,e,w,o=inputs(f)
        v=assess(q,e,w,o,raw)
        z=read(f.with_suffix('.official.json'))['official']
        assert max(abs(v[k]-z[k]) for k in z)<1e-10
        vals[c]=dict(**v,model=model(11,c,3996,v['lambda_eff']),tree_sha256=digest(e),eval_seconds=time.perf_counter()-t)
        print(c,vals[c],rss(),flush=True)
    save('bases.json',dict(bases=vals,pid=os.getpid(),peak_bytes=rss()))
def reference():
    prov=read('provenance.json')
    for f,h in {**prov['inputs'],**prov['cache']}.items():
        assert sha(f)==h,f
    r=dict(np.load('ref_meta.npz'))
    for k in ('electrons','ecore','orbitals'): r[k]=r[k].item()
    r['tei']=np.load('tei.npy',mmap_mode='r')
    return r
if __name__=='__main__':prepare()

