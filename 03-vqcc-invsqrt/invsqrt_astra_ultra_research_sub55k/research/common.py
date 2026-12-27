# SPDX-License-Identifier: Apache-2.0
"""Bounded memory benchmark I utilities. Never writes outside the experiment."""
import guard
import os,sys,ctypes,hashlib,time,math,json,importlib.util,io
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
BASE=Path(__file__).resolve().parents[1]
VQ=BASE.parents[1]
ARENA=VQ.parent/'00-alphaevolve-arena'
OFF=Path(os.environ.get('INV_VERIFY',VQ/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py'))
for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(BASE/'scratch')
for d in ('scratch','receipts','work'):(BASE/d).mkdir(exist_ok=True)
if sys.platform=='win32':sys.path.insert(0,str(ARENA/'council_invsqrt_v2/scripts_astra/_km'))
import numpy as np
U=np.uint64; I=np.int64; MASK=2**64-1; N=3133452
def sha(f):
    with open(f,'rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
def digest(s):return hashlib.sha256(s).hexdigest()
def peak():
    if sys.platform=='win32':
        from ctypes import wintypes as w
        class Counters(ctypes.Structure):
            _fields_=[('size',w.DWORD),('faults',w.DWORD),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
        c=Counters()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),ctypes.sizeof(c))
        return c.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def check_rss():
    p=peak()
    assert p<=500000000,p
    return p
def write(name,obj):
    file=(BASE/'receipts'/(name+'.json')).resolve()
    assert file.is_relative_to(BASE)
    obj.update(peak_rss=check_rss(),script=Path(sys.argv[0]).name,code_sha256=sha(sys.argv[0]),common_sha256=sha(__file__))
    file.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda v:int(v) if isinstance(v,np.integer) else str(v))+'\n',encoding='utf-8',newline='\n')
    print(name,'peak',peak(),sha(file),flush=True)
def chunks(n=32768,stop=N):
    for i in range(1,stop+1,n):
        yield np.arange(i,min(stop+1,i+n),dtype=I)
@lru_cache(None)
def official():
    assert sha(OFF)=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
    spec=importlib.util.spec_from_file_location('ver_google',OFF)
    m=importlib.util.module_from_spec(spec);sys.modules['ver_google']=m
    spec.loader.exec_module(m);return m
@lru_cache(None)
def refs():
    f=BASE/'scratch/targets.u64'
    if not f.exists():
        v=official()
        spec=v.ProblemSpecInvSqrt.for_n_p(10)
        assert spec.max_x==N and spec.width==22 and spec.precision_bits==24
        with f.with_suffix('.tmp').open('wb') as out:
            for x in chunks():
                ref,tol=v.reference_values(spec,x.astype(U))
                np.column_stack((ref,tol)).tofile(out)
        f.with_suffix('.tmp').replace(f)
    assert f.stat().st_size==16*N
    return np.memmap(f,mode='r',dtype=U,shape=(N,2))
def ref(x):
    a=refs()[x-1];return a[:,0],a[:,1].view(I)
def price(m,r,td=0):
    if m<0 or (m==0 and r):return None
    return td/4+(r*(.56*math.log2(2**64*r/(math.pi*m))+5.3)/4 if r else 0)
class Check:
    def __init__(self):
        self.n=self.bad=0;self.m=1<<65;self.ratio=-1.;self.first=None;self.hasher=hashlib.sha256()
    def update(self,x,y,tup=None):
        assert self.n+1==int(x[0]) and int(x[-1])==self.n+len(x)
        target,tol=ref(x) if tup is None else tup
        theta=np.asarray(y,dtype=U)
        self.hasher.update(theta.tobytes())
        e=(theta-target).view(I)
        used=np.abs(e).view(U); allowed=tol.astype(U)
        bad=np.flatnonzero(used>allowed)
        self.bad+=len(bad)
        if self.first is None and len(bad): self.first=int(x[bad[0]])
        # -2^63 minus a positive tolerance fits after unsigned subtraction viewed as int64.
        slack=(allowed-used).view(I);k=int(slack.argmin())
        if int(slack[k])<self.m:
            self.m=int(slack[k]);self.minx=int(x[k]);self.minerr=int(e[k]);self.mintol=int(tol[k])
        u=used/allowed; k=int(u.argmax())
        if float(u[k])>self.ratio:
            self.ratio=float(u[k]);self.worst=int(x[k]);self.worsterr=int(e[k]);self.worsttol=int(tol[k])
        self.n+=len(x)
    def result(self,r=None,td=0):
        assert self.n==N,self.n
        a=dict(inputs=self.n,failures=self.bad,first_failure=self.first,min_margin=self.m,min_x=self.minx,min_error=self.minerr,min_tol=self.mintol,
               worst_ratio=self.ratio,worst_x=self.worst,worst_error=self.worsterr,worst_tol=self.worsttol,phase_sha256=self.hasher.hexdigest())
        if r is not None:a.update(rotations=r,direct_T=td,rotation_eq=price(self.m,r))
        return a
def native(circuit,seed=711991,n=8192,expected=None):
    """Round-trip canonical KMB. Real simulator, one independent measurement draw per input."""
    import kickmix as km
    v=official()
    if isinstance(circuit,str): c=km.Circuit(circuit)
    elif isinstance(circuit,bytes):c=km.Circuit.from_file(io.BytesIO(circuit),format='kmb')
    else:c=circuit
    spec=v.ProblemSpecInvSqrt.for_n_p(10,shots_per_x=1)
    xq,anc=v.validate_registers(c,spec)
    buf=io.BytesIO(); c.to_file(buf,format='kmb');kmb=buf.getvalue()
    rt=km.Circuit.from_file(io.BytesIO(kmb),format='kmb');assert rt==c
    test=Check();products=ts=rotations=0
    x_mis=dirty=word_mis=0
    t=time.perf_counter()
    for x in chunks(n):
        s=km.Simulator(batch_size=len(x),seed=seed+int(x[0]),debug_print=False,counting_operations=True)
        b=v.to_bits(x.astype(U),22)
        s.clear_for_shot();s.write_across_shots(xq,b);s.do(rt)
        x_mis+=int(np.sum((s.read_across_shots(xq)!=b).any(axis=0)))
        if len(anc):dirty+=int(np.sum(s.read_across_shots(anc).any(axis=0)))
        theta=np.fromiter((v.half_turns_to_units(s.read_shot_phase(i)) for i in range(len(x))),U,len(x))
        test.update(x,theta)
        if expected is not None:word_mis+=int(np.sum(theta!=expected(x)))
        st=s.operation_statistics()
        products+=int(st.num_toffoli_like);ts+=int(st.num_t_like)
        rotations+=int(st.num_z_pow(min_clifford_hierarchy_level=4))
        check_rss()
    r=rotations/N;td=ts/N;d=test.result(r,td)
    ok=x_mis+dirty+test.bad+word_mis==0 and (not r or test.m>0)
    d.update(status='PASS' if ok else 'FAIL',input_not_restored=x_mis,dirty_scratch=dirty,phase_disagreement=(word_mis if expected is not None else None),
             Q=c.num_qubits,operations=len(c),reaction_depth=c.reaction_depth(),static_products=int(c.operation_statistics().num_toffoli_like),
             products=products/N,total_products=products,total_direct_T=ts,total_rotations=rotations,score=(products/N+price(test.m,r,td))*c.num_qubits if ok else None,
             sha256=digest(kmb),kmb_size=len(kmb),roundtrip=True,seed=seed,seed_rule='seed + first x in batch',batch=n,shots_per_x=1,
             verifier_sha256=sha(OFF),kickmix_sha256=sha(km.__file__),wall_seconds=round(time.perf_counter()-t,3))
    return d
if __name__=='__main__':
    v=official()
    print(sha(OFF),refs()[0],refs()[-1],flush=True)
    write('reference',dict(n=N,verifier=sha(OFF),targets=sha(BASE/'scratch/targets.u64'),first=refs()[0].tolist(),last=refs()[-1].tolist()))
