# SPDX-License-Identifier: Apache-2.0
"""Job 04dd. Run beside job_04db in the same provisioned Colab v9 bundle.
python -B -u job_04dd_v10_a100_planted_purehigh_sub235m.py --workers 3
Use --contract independent (default ladder), shared, or both. --smoke --cpu never imports torch.
--packing e2 uses #150 trace, --packing schur uses the same prefix DP after eliminating W.
CPU smoke accepts --bundle <raw_check directory> --fixture <real 7-bit candidate.npz>.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, math, os, shutil, subprocess, sys
import threading, time, traceback, uuid, atexit
from pathlib import Path
if not __debug__:raise RuntimeError("Run with assertions enabled")
_COLAB=Path('/content/titan_7bbe6381f300/colab_v9_sub200m')
ROOT=_COLAB if _COLAB.is_dir() and '--smoke' not in sys.argv else Path(__file__).resolve().parent
os.environ['TITAN_TF32']='0'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
if '--cpu' in sys.argv or '--smoke' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if os.name=='nt':
        import ctypes as ct
        handle=ct.c_void_p(-1)
        if not ct.windll.kernel32.SetProcessWorkingSetSizeEx(handle,ct.c_size_t(1<<20),ct.c_size_t(214000000),4):
            raise ct.WinError()
        def memory_log():
            data=(ct.c_size_t*11)()
            assert ct.windll.psapi.GetProcessMemoryInfo(handle,data,ct.sizeof(data))
            out=ROOT/'logs';out.mkdir(exist_ok=True)
            with (out/'peak.jsonl').open('a') as f:
                print(json.dumps(dict(pid=os.getpid(),argv=sys.argv,peak_rss_bytes=int(data[1]))),file=f)
            assert int(data[1])<=240000000 and 'torch' not in sys.modules
        atexit.register(memory_log)
RUN='V10_job04dd_planted_purehigh_sub235m'
HASH='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
NAMES='11_127_35 12_111_35 12_111_33 15_95_29 15_95_27 11_127_37 11_127_33 14_95_31 9_127_48'.split()
PREVIOUS=['V10_job04db_strict_fp32_sub243m','V10_job04e_prefix_relax_l12_sub235m',
          'V10_job04c_deep_b111_b127_b95','V10_job04d_car5_trellis_r2l_sub240m',
          'V10_job04b_b95_b111_sota_killer']
LOCK=threading.RLock()
def sha256_file(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,writer):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('wb') as fp:
            writer(fp);fp.flush();os.fsync(fp.fileno())
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)
def write_json(path,obj):
    data=(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n').encode()
    atomic(path,lambda fp:fp.write(data))
def read_json(path):return json.loads(Path(path).read_text())
def checkpoint(path,**values):atomic(path,lambda fp:np.savez(fp,**values))
def sync_dir(src,dst):
    if dst is None or not src.exists():return
    with LOCK:
        todo=[]
        for f in src.rglob('*'):
            rel=f.relative_to(src)
            if f.is_symlink() or not f.is_file() or any(v.startswith('.') for v in rel.parts):continue
            if f.suffix not in ('.npz','.json','.npy','.jsonl','.log') or '.partial.' in f.name or '.tmp.' in f.name:continue
            if f.name=='candidate.npz':
                receipt=f.parent/'export.json'
                if not receipt.exists():continue
                info=read_json(receipt)
                if not info['chemistry_pass'] or info['sha256']!=sha256_file(f):raise ValueError('bad candidate receipt')
            todo.append((f.name=='export.json',f,dst/rel))
        for _,f,target in sorted(todo):
            for attempt in range(3):
                try:
                    digest=sha256_file(f)
                    if target.is_file() and sha256_file(target)==digest:break
                    def copy(fp):
                        with f.open('rb') as inp:shutil.copyfileobj(inp,fp)
                        fp.flush()
                        if sha256_file(fp.name)!=digest:raise OSError('source changed during sync')
                    atomic(target,copy)
                    if sha256_file(target)!=digest:raise OSError('sync mismatch')
                    break
                except OSError:
                    if attempt==2:raise
                    time.sleep(attempt+1)
def runtime_path(root):
    sys.path.insert(0,str(root))
    official=ROOT.parent.parent/'data/official/verifiers'
    if official.is_dir():sys.path.insert(0,str(official))
def replay(paths):
    import raw_check
    assert sha256_file(raw_check.ref.PACKAGED_FCIDUMP)==HASH
    raw_check.run(paths)
    rows=[]
    for path in paths:
        z=read_json(path.with_suffix('.raw.json'))
        assert z['sha256']==sha256_file(path)
        for k in ('error_1','error_2','E_gap','Lambda','lambda_eff'):
            assert z['metrics'][k] is not None and math.isfinite(z['metrics'][k])
        rows.append(z)
    return rows



# SPDX-License-Identifier: Apache-2.0
"""Common NumPy grid algebra used by measurement, actual lock, and smoke."""
import numpy as np
STEP156=np.pi/64
LAYOUTS={"P7_m20_m16":[20]*4+[16]*3,"P9_m20_m16":[20]*5+[16]*4,
         "P11_m20_m16_m14":[20]*4+[16]*4+[14]*3,"P7_L12":[20]*4+[16]*3}
def widths(ms,shared=False):
    p=np.zeros((15,5),int)
    for i,m in enumerate(ms,15-len(ms)): p[i]=(30-m+4-np.arange(5))//5
    # Hold the last endpoint of each tier to the next tier's longer prefix.
    if shared:p[15-len(ms):-1]=p[16-len(ms):]
    return p.ravel()
def pack_order(ed,s,limit=20):
    # #150 exact prefix knapsack, then heaviest legal split first.
    prev={0:-1}; children=[[] for _ in ed];par=[]
    for i,(a,b) in enumerate(ed):
        assert a in prev and b not in prev
        d=prev[a];par.append(d)
        if d>=0:children[d].append(i)
        prev[a]=prev[b]=i
    def dp(i):
        tab={1:(float(s[i]),[i])}
        for j in children[i]:
            sub=dp(j); new={}
            for n,(x,u) in tab.items():
                for m,(y,v) in sub.items():
                    if n+m<=limit and (n+m not in new or x+y>new[n+m][0]):
                        new[n+m]=(x+y,u+v)
            tab=new
        tab[0]=(0.,[])
        return tab
    pick=set(dp(0)[limit][1])
    todo=set(range(75));order=[]
    while todo:
        i=max((j for j in todo if par[j] not in todo),key=lambda j:(j in pick,s[j],-j))
        order.append(i);todo.remove(i)
    assert set(order[:limit])==pick
    return np.array(order)
def chart156(rows,ed,car):
    # Continuous lift, in ticks. Center every angle at 0 or 64 to encode b6 XOR b5.
    v=np.array(rows,float,copy=True).reshape(-1,76)
    x=np.empty((len(v),75));mid=64*car[:,np.arange(75)%5].astype(int)
    for k in range(74,-1,-1):
        a,b=ed[k];aa,bb=v[:,a],v[:,b]
        sign=np.where((aa<0)|((aa==0)&(bb>0)),-1.,1.)
        angle=np.arctan2(sign*bb,abs(aa))/STEP156
        flip=angle>=31.5
        x[:,k]=angle-64*flip
        v[:,a]=np.hypot(aa,bb)*sign*np.where(flip,-1.,1.)*np.where(mid[:,k],-1.,1.)
    return x,mid
def decode156(q,ed):
    u=np.zeros((len(q),76));u[:,0]=1.
    for j,(a,b) in enumerate(ed):
        z=q[:,j]*STEP156
        u[:,b]=u[:,a]*np.sin(z);u[:,a]*=np.cos(z)
    return u
def choices(x,step,H,h=1.,grad=0.):
    # Exact minimization on the car5 branch, including both endpoints of the allowed interval.
    x0=(x-H)/step
    lo=-32//step
    hi=32//step-1
    a=H+step*np.clip(np.floor(x0),lo,hi)
    b=H+step*np.clip(np.ceil(x0),lo,hi)
    da=(a-x)*STEP156;db=(b-x)*STEP156
    return np.where(grad*da+h*da**2<=grad*db+h*db**2,a,b)
def optimal(x,h,p,shared=False):
    """Exact finite-data minimizing dither. In shared mode enumerate a common lift per lane."""
    assert x.shape==h.shape and np.min(h)>=0
    n=(len(x)+15)//16; bank=np.arange(len(x))//16
    H=np.zeros((n,75),int)
    for lane in range(5):
        ks=np.flatnonzero((np.arange(75)%5==lane)&(p>0))
        if not len(ks):continue
        d=(1<<p[ks])[None,:]
        costs=[]
        for r in range(int(d.max())):
            q=choices(x[:,ks],d,r%d)
            cost=np.add.reduceat(h[:,ks]*(q-x[:,ks])**2,np.arange(0,len(x),16),axis=0)
            costs.append(cost.sum(1,keepdims=True) if shared else cost)
        H[:,ks]=np.argmin(costs,axis=0)%d
    return H,choices(x,1<<p,H[bank])
def check_planes(q,car,p,shared=True,l12=False):
    assert q.dtype==np.uint8 and q.shape==(len(car),75) and q.max()<128
    banks=np.arange(len(q))>>4
    assert np.array_equal(((q>>6)^(q>>5))&1,car[:,np.arange(75)%5])
    assert np.array_equal(car,car[::16][banks])
    mask=(1<<p)-1
    assert not np.any((q^q[::16][banks])&mask)
    proof=[]
    for i in range(15):
        sl=slice(5*i,5*i+5)
        if not np.any(p[sl]):continue
        z=q[::16,sl]
        bits=[(z[:,j]>>b)&1 for j in range(5) for b in range(p[5*i+j])]
        table=np.column_stack([car[::16]]+bits)
        high=np.arange(len(table))
        base=np.column_stack([np.ones(len(table),dtype='u1'),((high[:,None]>>np.arange(7))&1).astype('u1')])
        rank=_gf2_rank(np.column_stack([base,table]))-_gf2_rank(base)
        prev=slice(5*i-5,5*i)
        msk=np.minimum(mask[prev],mask[sl])
        delta=q[:,sl]^q[:,prev]
        if shared:assert not np.any(delta&msk)
        if l12 and i>=12:
            for a in [0,2,4]:
                v=np.arange(a,len(q)-9,16)
                assert not np.any(delta[v]^delta[v+1]^delta[v+8]^delta[v+9])
        proof.append(dict(batch=i,planted_bits=len(bits),pure_high_rank=rank,
                          shared_bits=int(np.minimum(p[prev],p[sl]).sum()),
                          mismatches=int(np.count_nonzero(delta&msk))))
    return proof

def _gf2_rank(M):
    import numpy as np
    A = M.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = np.where(A[r:, c] == 1)[0]
        if len(piv) == 0:
            continue
        A[[r, r + piv[0]]] = A[[r + piv[0], r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def make_car5_rows(A: int, seed: int = 1405):
    import numpy as np
    H16 = (A + 15) // 16
    rng = np.random.default_rng(seed + A)
    h_idx = np.arange(H16)
    base = np.column_stack(
        [np.ones(H16, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)]
    )
    r_base = _gf2_rank(base)
    for _ in range(256):
        car_bank = rng.integers(0, 2, size=(H16, 5), dtype=np.uint8)
        if _gf2_rank(np.hstack([base, car_bank])) == r_base + 5:
            return car_bank[np.arange(A) >> 4].astype(np.uint8)
    raise RuntimeError(f"Failed to sample rank-5 car5 for A={A}")




# End shared algebra.
def front_schedule(n,stages):
    assert 4<=stages<15000 and n>15000
    m=round(.62*stages)
    counts=np.rint(np.r_[np.geomspace(12,15000,m),np.geomspace(15001,n,stages-m)]).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    assert counts[-1]==n and counts[m-1]==15000
    return counts

def close_l12(words,old,new,mid,x,h,grad):
    """Complete each four-row parity on the final lock in a quartet.
    B11..14 use the same widths. First fully fixed quartet selects the common syndrome.
    The minimum-cost single newly fixed pivot is exact given the other three words.
    """
    for a in (0,2,4):
        starts=np.arange(a,len(words)-9,16)
        ix=starts[:,None]+np.array([0,1,8,9])
        was=old[ix,55:].all(1).reshape(-1,4,5)
        now=(old[ix,55:]|new[ix,55:]).all(1).reshape(-1,4,5)
        done=was.copy()
        xor=np.bitwise_xor.reduce(words[ix,55:],axis=1).reshape(-1,4,5)
        for bank,batch,lane in zip(*np.where(now&~was)):
            cols=np.flatnonzero(done[bank,:,lane])
            if len(cols):
                diff=int(xor[bank,cols[0],lane]^xor[bank,batch,lane])
                if diff:
                    k=55+5*batch+lane
                    rows=ix[bank];r=rows[new[rows,k]]
                    before=words[r,k].astype(int)
                    after=before^diff
                    def energy(z):
                        d=(((z-mid[r,k]+64)%128-64)-x[r,k])*STEP156
                        return grad[r,k]*d+h[r,k]*d*d
                    j=np.argmin(energy(after)-energy(before))
                    words[r[j],k]=after[j]
                    xor[bank,batch,lane]^=diff
            done[bank,batch,lane]=True

class GridLock:
    """The CPU smoke and the GPU worker use the same discrete decisions."""
    def __init__(self,A,title,contract):
        self.shared=contract=='shared';self.l12=title=='P7_L12'
        self.p=widths(LAYOUTS[title],self.shared)
        if self.l12:self.p[55:60]=self.p[60:65]
        self.car=make_car5_rows(A)
        self.mid=64*self.car[:,np.arange(75)%5].astype(int)
        self.bank=np.arange(A)//16
        self.H=np.full(((A+15)//16,75),-1,int)
        self.H[:,self.p==0]=0
        self.q=np.zeros((A,75),'u1')
        self.fixed=np.zeros_like(self.q,bool)
        self.flips=0
    def add(self,x,h,grad,new):
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(grad)) and np.all(np.isfinite(h))
        assert not np.any(new&self.fixed) and np.min(h)>=0
        # Freeze H only on first use. Later locks condition on the already frozen H.
        need=np.logical_or.reduceat(new,np.arange(0,len(new),16),axis=0)&(self.H<0)
        if need.any():
            if self.shared:need=np.any(need.reshape(-1,15,5),axis=1)[:,np.arange(75)%5]&(self.p>0)
            banks=np.flatnonzero(need.any(1))
            rows=np.where(np.isin(self.bank,banks))[0]
            cand,_=optimal(x[rows],h[rows],self.p,self.shared)
            b,k=np.where(need)
            self.H[b,k]=cand[np.searchsorted(banks,b),k]
        r,k=np.where(new)
        H=self.H[self.bank[r],k]
        assert np.all(H>=0)
        step=1<<self.p[k]
        chosen=choices(x[r,k],step,H,h[r,k],grad[r,k])
        self.flips+=int(np.sum(chosen!=choices(x[r,k],step,H)))
        self.q[r,k]=((chosen+self.mid[r,k])%128).astype('u1')
        if self.l12:close_l12(self.q,self.fixed,new,self.mid,x,h,grad)
        self.fixed|=new
        assert not np.any((self.q[r,k]^H)&(step-1))
        return ((self.q[r,k].astype(int)-self.mid[r,k]+64)%128-64+self.mid[r,k])*STEP156
    def freeze_two(self,ticks,h,grad,target):
        remaining=~self.fixed[76:]
        n=target-int((~remaining).sum())
        assert 0<n<=remaining.sum()
        priority=np.where(remaining,h,-1.).ravel()
        ids=np.argpartition(priority,-n)[-n:]
        new=np.zeros_like(self.fixed);new[76:].reshape(-1)[ids]=True
        def extend(a):return np.pad(a,((76,0),(0,0)))
        v=self.add(extend(ticks-self.mid[76:]),extend(h),extend(grad),new)
        return new[76:],v
    def freeze_one(self,x,h):
        assert self.fixed[76:].all() and not self.fixed[:76].any()
        def extend(a):return np.pad(a,((0,len(self.q)-76),(0,0)))
        self.add(extend(x),extend(h),np.zeros(self.q.shape),~self.fixed)
        return self.proof()
    def proof(self):
        assert self.fixed.all() and self.H.min()>=0
        proof=check_planes(self.q,self.car,self.p,self.shared,self.l12)
        for row in proof:
            assert row['pure_high_rank']==5+row['planted_bits'],row
        return proof

def freeze_gpu(job,plan,target):
    """Exact raw residual derivative. The solver uses the v9 tilted LM target."""
    from topology import stiffness
    from lm_engine import cpu,gpu,t,N,D
    th,w=job.split(job.x)
    u,aux=job.chart.forward(th)
    h=stiffness(th,w,job.chart.ed,u,aux[0])
    y=(w.mT@job.p.project(u.view(job.r,job.b,N))).reshape(-1,D)
    gy=4*(y@(y.T@y-job.p.M))
    f=(w@gy.view(job.r,job.c,D)).reshape(-1,D)*job.p.s
    gu=2*(f[:,job.p.sym.long()]@u.unsqueeze(-1)).squeeze(-1)
    grad=job.chart.backward(gu.contiguous(),aux)
    mask,v=plan.freeze_two(cpu(th)/STEP156,cpu(h),cpu(grad),target)
    mask=gpu(mask,t.bool)
    th[mask]=gpu(v)
    job.active[mask]=False
    assert int((~job.active).sum())==target
    # Keep the original periodic guide only for unplanted lanes.
    rate=min(.078,max(.00045,.004*(target/job.nu/.02)**.74))
    cut=h[mask].min().clamp_min(1.e-20)
    job.guide=rate*h*.25*(h/(h+cut))**3*job.active*gpu(plan.p==0,t.bool)[None,:]

def trace_gpu(p,u,w,ed):
    """Exact fixed-W e2 Hessian trace from #150, including residual terms."""
    from topology import basis,angles
    from lm_engine import cpu,gpu,t,D
    th=gpu(angles(u.reshape(-1,76),ed))
    U=gpu(u).reshape(-1,76);W=gpu(w)
    r,b,c=W.shape
    Y=(W.mT@p.project(U.view(r,b,76))).reshape(-1,D)
    E=Y.T@Y-p.M
    Z=(W@Y.view(r,c,D)).reshape(-1,D)
    A=Z@E
    mass=Z.square().sum(-1)
    sq=W.square().sum(-1).ravel()
    support=np.zeros((75,76),float)
    for k,(i,j) in enumerate(ed):
        support[k,[i,j]]=1
        for a,b0 in ed[k+1:]:support[k,b0]=support[k,a]
    support=gpu(support)
    amp=(U.square()@support.T).sqrt()
    J=basis(th,ed)*amp[:,:,None]
    result=[]
    for k in range(75):
        v=J[:,k];acc=-U*support[k]
        F=(v[:,p.i]*U[:,p.j]+v[:,p.j]*U[:,p.i])*p.scale
        G=(acc[:,p.i]*U[:,p.j]+acc[:,p.j]*U[:,p.i]+2*v[:,p.i]*v[:,p.j])*p.scale
        result.append(4*(mass*F.square().sum(-1)+(Z*F).sum(-1).square()+(A*G).sum(-1)+sq*((F@E)*F).sum(-1)).sum())
    return cpu(t.stack(result))

def certify_trial(directory,trial,plan):
    proof=plan.proof()
    with np.load(trial,allow_pickle=False) as z:
        assert np.array_equal(plan.q,z['angle_words']) and int(z['brot'])==7
        assert np.max(abs(decode156(plan.q[76:],z['tree_edges'])-z['U'].reshape(-1,76)))<1e-12
    raw=replay([trial])[0]
    info=dict(raw,planes=proof,errdiff_changes=plan.flips,p=plan.p.tolist(),
              contract='shared' if plan.shared else 'independent',L12=plan.l12)
    if raw['chemistry_pass']:
        # Immutable directory keyed by content. Commit marker last on both filesystems.
        dest=directory/'winners'/raw['sha256']
        dest.mkdir(parents=True,exist_ok=True)
        dst=dest/'candidate.npz'
        atomic(dst,lambda fp:fp.write(trial.read_bytes()))
        assert sha256_file(dst)==raw['sha256']
        info['path']=str(dst)
        write_json(dest/'export.json',info)
    return info


def run_worker(name: str, budget_s: int, stages: int, steps: int, out_dir: Path, backup_base: Path | None, args) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "0"  # CRITICAL: strict FP32/FP64 — prevents A100 TF32 PCG breakdown!
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch as t
    from chemistry import covariance
    from common import save, sha, log
    from continuation import History
    from lm_engine import LM, Problem, clock, cpu, finish, flush, gpu, start, tangent, unit, N, D
    from topology import select, STEP
    from v9_lock import Lock
    from lambda_floor_polish import context, hprime, polish, factors, decode, read as lfp_read
    from joint_tree_1body import solve_one
    from shared_residue import plan as sr_plan, parity as sr_parity
    import coupled as co
    co.AIM = 3.914906
    import recover as re

    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False

    class DirectContinuation:
        def __init__(self, p, u, w, cone=False, beta=1e-6, eps=1e-4, mem=18):
            self.p = p
            self.cone = cone
            self.beta, self.eps = gpu(0.0 if cone else beta), eps
            self.r, self.b, self.c = r, b, c = w.shape
            self.nu = r * b * N
            self.x = self.join(gpu(u), gpu(np.sqrt(np.maximum(np.abs(w), 1e-12))) if cone else gpu(w))
            self.z = self.x.clone()
            self.g, self.step, self.origin = [t.zeros_like(self.x) for _ in range(3)]
            self.hist = History(len(self.x), mem)
            self.u_metric = t.empty((r * b, r * b) if not cone else (r, b, 1), device="cuda", dtype=t.float32)
            self.w_metric = t.empty((r, b, c), device="cuda", dtype=t.float64)
            self.l = gpu(np.zeros((r, b, b)))
            self.h = gpu(np.zeros((r, c, c)))
            self.e0 = t.empty_like(p.M, dtype=t.float32)
            self.y0 = t.empty((r, c, D), device="cuda", dtype=t.float32)
            self.p0 = t.empty((r, b, D), device="cuda", dtype=t.float32)
            self.target = p.M if cone else p.target
            self.it = self.calls = self.back = self.anchors = 0

        def split(self, v):
            return v[:self.nu].view(self.r, self.b, N), v[self.nu:].view(self.r, self.b, self.c)

        def join(self, a, b):
            return t.cat((a.flatten(), b.flatten()))

        def weights(self, q):
            return q.square() if self.cone else q

        def state(self):
            u, q = self.split(self.x)
            return cpu(u), cpu(self.weights(q))

        def anchor(self):
            u, q = self.split(self.x)
            p = self.p.project(u)
            W = self.weights(q)
            y = W.mT @ p
            flat = y.view(-1, D)
            e = t.addmm(self.target, flat.T, flat, beta=-1.0)
            self.p0.copy_(p)
            self.y0.copy_(y)
            self.e0.copy_(e)
            self.origin.copy_(self.x)
            self.anchors += 1
            return float(t.linalg.norm(e)) * 1000.0

        def metric(self):
            u, q = self.split(self.x)
            w = self.weights(q)
            k = (u @ u.mT).square()
            h = w.mT @ k @ w
            if self.cone:
                a = 2 * ((w @ h) * w).sum(-1, True)
                b = 4 * w * h.diagonal(dim1=-2, dim2=-1)[:, None, :]
                self.u_metric.copy_(1.0 / (a + 0.006 * a.mean().clamp_min(1e-14)))
                self.w_metric.copy_(1.0 / (b + 0.006 * b.mean().clamp_min(1e-14)))
            else:
                y = w.float().mT @ self.p.project(u.float()).float()
                g = (w.float() @ y).flatten(0, 1)
                v = u.float().flatten(0, 1)
                m = 2 * (v @ v.T) * (g @ g.T)
                d = m.diagonal()
                d.add_(0.008 * d + 0.00012 * d.mean().clamp_min(1e-12))
                self.u_metric.copy_(t.linalg.inv_ex(m)[0])
                dk, uk = np.linalg.eigh(cpu(k))
                dh, uh = np.linalg.eigh(cpu(h))
                self.l.copy_(gpu(uk))
                self.h.copy_(gpu(uh))
                lift = 0.002 if self.it < 900 else 0.00065
                self.w_metric.copy_(gpu(1.0 / (np.maximum(dk, 0)[:, :, None] * np.maximum(dh, 0)[:, None, :] + lift)))

        def pre(self, x):
            a, b = self.split(x)
            if self.cone:
                return self.join(a * self.u_metric, b * self.w_metric)
            l, h = self.l, self.h
            ap = (self.u_metric @ a.float().reshape(-1, N)).view_as(a).double()
            bp = l @ ((l.mT @ b @ h) * self.w_metric) @ h.mT
            return self.join(ap, bp)

        def fg(self):
            p = self.p
            u, q = self.split(self.z)
            u0, q0 = self.split(self.origin)
            w, w0 = self.weights(q), self.weights(q0)
            dp = p.k("diff", ((u + u0) * 0.5).float(), (u - u0).float(), p.ij, t.empty_like(self.p0))
            proj = self.p0 + dp
            dy = t.baddbmm((w - w0).float().mT @ proj, w0.float().mT, dp)
            delta = dy.view(-1, D).T @ (self.y0 + 0.5 * dy).view(-1, D)
            e = (delta + delta.T) + self.e0
            err = t.sum(e.square(), dtype=t.float64)
            y = self.y0 + dy
            g = (y.view(-1, D) @ e).view_as(y)
            gw = (proj @ g.mT).double()
            gu = p.k("adj", u.float(), (w.float() @ g).contiguous(), p.sym, t.empty_like(u, dtype=t.float32))
            if self.cone:
                gw *= 2 * q
                tax = t.zeros_like(err)
            else:
                soft = t.sqrt(w * w + self.eps ** 2)
                norm = soft.sum(1)
                mass = w.sum(1)
                tax = 0.5 * ((norm + mass) * (norm - mass)).sum()
                gw += self.beta * (norm[:, None, :] * w / soft - mass[:, None, :])
            return t.stack((0.25 * err + self.beta * tax, 1000 * err.sqrt(), (dy * dy).sum(), tax)), self.join(tangent(u, gu.double()), gw)

        def refresh(self):
            exact = self.anchor()
            self.z.copy_(self.x)
            info, g = self.fg()
            self.g.copy_(g)
            self.info = cpu(info)
            return exact

        def solve(self, seconds, tag, limit=500000):
            zero = nextlog = clock()
            self.metric()
            self.refresh()
            self.ng = t.zeros_like(self.g)
            last = 0
            while self.it < limit and clock() - zero < seconds:
                if self.it and self.it % 140 == 0:
                    self.metric()
                a, b = self.split(self.hist.apply(self.g, self.pre))
                self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                slope = float(self.step @ self.g)
                if not math.isfinite(slope) or slope <= 0:
                    self.hist.clear()
                    a, b = self.split(self.hist.apply(self.g, self.pre))
                    self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                    slope = float(self.step @ self.g)
                    if not (math.isfinite(slope) and slope > 0):
                        break
                step = 1.0
                for _ in range(18):
                    u_tr, w_tr = self.split(self.x - step * self.step)
                    self.z.copy_(self.join(unit(u_tr), w_tr))
                    info, g = self.fg()
                    trial = cpu(info)
                    self.calls += 1
                    if math.isfinite(trial[0]) and trial[0] <= self.info[0] - 1e-4 * step * slope:
                        break
                    step *= 0.5
                    self.back += 1
                else:
                    self.hist.clear()
                    self.refresh()
                    if self.it == last:
                        break
                    last = self.it
                    continue
                self.ng.copy_(g)
                if float(self.hist.insert(self.z - self.x, self.ng - self.g, self.pre)) <= 0:
                    self.hist.clear()
                self.x.copy_(self.z)
                self.g.copy_(self.ng)
                self.it += 1
                self.info = trial
                if self.info[2] > 0.0006 or self.it % 200 == 0:
                    self.refresh()
                if clock() > nextlog:
                    log("bfgs", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.info[1]))
                    nextlog = clock() + 30
            log("bfgs_end", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.anchor()))
            return self.state()

    def run_cont(p, u, w, secs, tag, cone=False, beta=1e-6, eps=1e-4, limit=500000):
        job = DirectContinuation(p, u, w, cone=cone, beta=beta, eps=eps)
        u, w = job.solve(secs, tag, limit=limit)
        del job
        flush()
        return u, w

    def run_lm(p, u, w, stage, secs, schedule, mu=3e-4):
        solver = LM(p, u, w, mu=mu)
        zero = clock()
        nextlog = zero
        for end, beta, eps, cg in schedule:
            solver.beta, solver.eps, solver.cg = beta, eps, cg
            solver.ready = False
            while clock() - zero < secs * end:
                try:
                    solver.step()
                except RuntimeError as exc:
                    log("lm_recover", stage=stage, err=str(exc), mu=solver.mu)
                    solver.mu = min(max(solver.mu * 10.0, 1e-2), 10.0)
                    solver.ready = False
                    if solver.mu >= 10.0:
                        break
                    continue
                now = clock()
                if now >= nextlog:
                    log("lm", stage=stage, elapsed=round(now - zero, 1), fit=solver.err, mu=solver.mu)
                    nextlog = now + 30
            p.snap(*solver.state(), stage, elapsed=round(clock() - zero, 1), beta=beta)
        res = solver.state()
        del solver
        flush()
        return res

    r, b, c = map(int, name.split("_"))
    A = 76 + r * b
    start()
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    try:
        assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
        p = Problem()
        summary_rec = {"shape": name, "A": A, "R_B": r * b, "R_C": r * c, "strict_fp32": True}

        # Pick best warm continuous checkpoint across all prior A100 runs (or trim 11_127_37/35 -> 33/31!)
        u = w = None
        best_ec = 1e9
        best_src = None
        search_roots = ([backup_base] if backup_base is not None else []) + [ROOT / "runs"]
        run_subs = [RUN]+PREVIOUS
        warm=None
        for rc_dir in search_roots:
            for sub in run_subs:
                for fn in (f"{name}.npz", f"{name}_high.npz"):
                    sp = rc_dir / sub / name / "continuous" / fn
                    if sp.is_file():
                        try:
                            with np.load(sp, allow_pickle=False) as z:
                                uc,wc=z["U"].astype(float),z["W"].astype(float)
                        except Exception as exc:
                            print("Unreadable warm checkpoint",sp,repr(exc),flush=True)
                            continue
                        if uc.shape == (r, b, N) and wc.shape == (r, b, c):
                            ec = float(p.error(gpu(uc), gpu(wc)))
                            if ec < best_ec:
                                best_ec, u, w, best_src = ec, uc, wc, str(sp)

        if u is None and r == 11 and b == 127 and c < 37:
            # Trim from best 11_127_35 or 11_127_37 continuous/100.npz!
            parent_cands = []
            for rc_dir in search_roots:
                for sub in run_subs:
                    for pname in ("11_127_35", "11_127_37"):
                        parent_cands.append(rc_dir / sub / pname / "continuous" / f"{pname}.npz")
            parent_cands.append(ROOT / "checkpoints" / "100.npz")
            for sp in parent_cands:
                if sp.is_file():
                    with np.load(sp, allow_pickle=False) as z:
                        uc, wc = z["U"].astype(float), z["W"].astype(float)
                    if uc.shape == (11, 127, N) and wc.shape[2] >= c:
                        wc_t = covariance(uc, wc, c, p.target, 12) if wc.shape[2] > c else wc
                        ec = float(p.error(gpu(uc), gpu(wc_t)))
                        if ec < best_ec:
                            best_ec, u, w, best_src = ec, uc, wc_t, f"trim({sp})"

        if u is not None:
            warm=(best_ec,u.copy(),w.copy())
            print(f"[{name}] Warm-start from {best_src}: e_c={best_ec:.4f} mHa", flush=True)
            summary_rec["warm_source"] = best_src
            summary_rec["warm_e_c_mHa"] = best_ec
        else:
            from seeds import initialize
            u, w = initialize(p, r, b, c + 4, seed=709 + 19 * r + 5 * b)
            u, w = run_cont(p, u, w, max(75.0, 0.14 * budget_s), f"{name}_pos", cone=True, limit=12000)
            u, w = run_cont(p, u, w, max(150.0, 0.24 * budget_s), f"{name}_over", beta=6e-6, eps=1e-4)
            w = covariance(u, w, c, p.target, 10)

        if warm is not None:p.snap(u,w,name+'_warm')
        begin = clock()
        def left(frac):
            return max(10.0, budget_s * frac - (clock() - begin))

        u, w = run_cont(p, u, w, left(0.18), f"{name}_bfgs1", beta=1.0e-6, eps=6e-5)
        p.snap(u, w, f"{name}_bfgs1")
        u, w = run_lm(p, u, w, f"{name}_lm1", left(0.58), [(0.45, 7e-7, 5e-5, 180), (1.0, 4e-7, 4e-5, 220)], mu=3e-4)
        u, w = run_cont(p, u, w, left(0.75), f"{name}_bfgs2", beta=3.5e-7, eps=4e-5)
        p.snap(u, w, f"{name}_bfgs2")
        u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 2.2e-7, 3e-5, 260)], mu=1e-4)


        # Select by measured continuous error after polishing, including the unmodified warm start.
        pool=[(float(p.error(gpu(u),gpu(w))),u,w)]
        if warm is not None:pool.append(warm)
        for cp in (out_dir/'continuous'/f'{name}{tail}.npz' for tail in ('','_high')):
            if cp.is_file():
                with np.load(cp,allow_pickle=False) as z:
                    ua,wa=z['U'].astype(float),z['W'].astype(float)
                pool.append((float(p.error(gpu(ua),gpu(wa))),ua,wa))
        e_cont,uc,wc=min((x for x in pool if math.isfinite(x[0])),key=lambda z:z[0])
        p.chem.prev=None
        wc,oc,_=p.chem.correct(uc,wc)
        summary_rec.update(e_c_mHa=float(p.error(gpu(uc),gpu(wc))),before_correction_mHa=e_cont,layouts={})
        original=select(uc,wc,oc,p,name+'_04dd')
        trace=trace_gpu(p,uc,wc,original)
        # Default runs #150's exact trace. Optional ablation keeps its DP but prices
        # splits with the Schur diagonal after conditional elimination of W.
        objective=trace
        if args.packing=='schur':
            from topology import angles,stiffness
            th=gpu(angles(uc.reshape(-1,N),original))
            chart=Lock(p,original,uc,wc,beta=5e-7).chart
            vectors,aux=chart.forward(th)
            objective=cpu(stiffness(th,gpu(wc),original,vectors,aux[0]).sum(0))
            del chart,th,vectors,aux
        order=pack_order(original,objective,20)
        summary_rec.update(packing=args.packing,objective=objective.tolist())
        ed=original[order].copy()
        car=make_car5_rows(A)
        x0,mid=chart156(uc,ed,car[76:])
        U=decode156(x0+mid,ed)
        assert np.max(abs(abs(np.sum(U*uc.reshape(-1,76),1))-1))<2e-12
        summary_rec.update(order=order.tolist(),trace_e2=trace.tolist())
        checkpoint(out_dir/'packed.npz',U=uc,W=wc,H2_I=oc,tree_edges=ed,car=car)
        write_json(out_dir/'progress.json',summary_rec)
        raw_model=re.rawmodel(ed)
        os.environ['COUPLED_GPU']='1'
        def train(title,contract,directory):
            plan=GridLock(A,title,contract)
            job=Lock(p,ed,uc,wc,beta=5e-7)
            job.x=job.join(gpu((x0+mid)*STEP156),gpu(wc))
            stages_end=front_schedule(job.nu,stages)
            state=directory/'state.npz'
            begin_stage=1
            if state.exists():
                with np.load(state,allow_pickle=False) as z:
                    assert str(z['fingerprint'])==fingerprint
                    plan.q,plan.fixed,plan.H,plan.flips=z['q'],z['fixed'],z['H'],int(z['flips'])
                    job.x=job.join(gpu(z['th']),gpu(z['W']))
                    job.active=gpu(~plan.fixed[76:],t.bool)
                    begin_stage=int(z['stage'])+1
            for j in range(begin_stage,stages+1):
                n=int(stages_end[j-1])
                freeze_gpu(job,plan,n)
                job.solve((steps if n<.12*job.nu else max(1,int(.85*steps))) if j<stages else 640)
                if j in {1,stages//6,stages//3,stages//2,2*stages//3,4*stages//5,9*stages//10,stages-1}:
                    job.polish(6,90)
                if j%25==0 or j in (1,stages):
                    th0,w0=job.state()
                    q0=np.rint(th0/STEP156).astype(int)%128
                    frozen=plan.fixed[76:]
                    assert np.array_equal(q0[frozen],plan.q[76:][frozen])
                    assert np.max(abs(th0[frozen]/STEP156-np.rint(th0[frozen]/STEP156)))<1e-8
                    assert np.isfinite(w0).all() and np.isfinite(th0).all()
                    checkpoint(state,fingerprint=fingerprint,q=plan.q,fixed=plan.fixed,H=plan.H,flips=plan.flips,
                               th=th0,W=w0,stage=j)
                    print(name,title,contract,j,stages,'frozen',n,'raw e2',job.measure()['raw'],flush=True)
            th,wf=job.state()
            assert plan.fixed[76:].all() and not bool(job.active.any())
            del job
            flush()
            v=decode156(plan.q[76:],ed).reshape(r,b,N)
            p.chem.prev=None
            wb,ob,_=p.chem.correct(v,wf)
            wb,ob,_=polish(v,wb,ob,n=220)
            base,g0=context()
            Y=factors(v,wb)
            H=hprime(Y,ob,base)
            # Anneal the H1 table first, then project its planted lanes. Bank 4 is shared with H2.
            one,ob,_=solve_one(H,ed,car[:76].astype(int),sr_plan(0,levels=[]),wb,ob,Y,g0,
                               bits=7,seed=401,rounds=260,limit=46.99998)
            H=hprime(Y,ob,base)
            x=((one.astype(int)-plan.mid[:76]+64)%128-64).astype(float)
            plan.freeze_one(x,one_weights(one,ed,H))
            q=plan.q.copy()
            best=None
            for eta in (None,1.2e-6,3e-7,1e-7):
                if eta is not None:
                    Y=co.tensor(v,wb)
                    H=raw_model.base-co.unpack(ob.ravel()@Y)
                    q[:76],rows,err=co.polish_one(H,q[:76],ed,rounds=14,protected=plan.p>0)
                    if err>.0192:ob=co.absorb_one(raw_model,Y,wb,ob,rows,cut=.0192)
                    wb,ob=co.gap_retract(raw_model,Y,wb,ob)
                    wb,ob,_=co.fit(raw_model,q,wb,ob,380,14.,eta,.01975)
                m=re.screen(raw_model,q,ed,wb,ob)
                err=max(m['e1_mHa'],m['e2_mHa'])
                if not all(math.isfinite(z) for z in (err,m['lambda_eff'],m['E_gap'])):continue
                passed=err<=20 and m['E_gap']>3.914898 and m['Lambda']>49
                key=(not passed,m['lambda_eff'] if passed else err,err)
                if best is None or key<best[0]:best=(key,q.copy(),wb.copy(),ob.copy())
            if best is None:raise ArithmeticError('No finite refit')
            _,plan.q,wb,ob=best
            trial=directory/'.local'/'trial.npz'
            checkpoint(trial,U=v,W=wb,H2_I=ob+wb.sum(1),tree_edges=ed,angle_words=plan.q,brot=7,**p.chem.fixed)
            return certify_trial(directory,trial,plan)

        contracts=['independent','shared'] if args.contract=='both' else [args.contract]
        for contract in contracts:
            for title in args.layouts:
                tag=title+'_'+contract
                fingerprint=hashlib.sha256(uc.tobytes()+wc.tobytes()+ed.tobytes()+
                    str((tag,args.packing,stages,steps,sha256_file(__file__))).encode()).hexdigest()
                directory=out_dir/tag/fingerprint
                try:
                    if (directory/'result.json').exists():info=read_json(directory/'result.json')
                    else:
                        info=train(title,contract,directory)
                        write_json(directory/'result.json',info)
                    summary_rec['layouts'][tag]=info
                    print(name,tag,'raw chemistry pass',info['chemistry_pass'],info['metrics'],flush=True)
                except Exception as exc:
                    traceback.print_exc()
                    summary_rec['layouts'][tag]=dict(error=repr(exc))
                finally:flush()
                write_json(out_dir/'progress.json',summary_rec)
                if backup_base is not None:sync_dir(directory,backup_base/RUN/name/tag/fingerprint)
        write_json(out_dir/'result.json',summary_rec)
        if any('error' in row for row in summary_rec['layouts'].values()):
            raise RuntimeError('One or more layouts failed. See progress.json')
    finally:finish()



def one_weights(q,ed,H):
    from scipy.optimize import linear_sum_assignment
    v=decode156(q,ed)
    ev,V=np.linalg.eigh(H)
    order=linear_sum_assignment(-np.abs(v@V))[1]
    strength=np.empty(q.shape)
    for k in range(74,-1,-1):
        a,b=ed[k]
        v[:,a]=np.hypot(v[:,a],v[:,b])
        strength[:,k]=2*(ev[order]*v[:,a])**2
    return strength

def cpu_diagonal(x,W,ed,bundle):
    """Streaming Schur diagonal and exact raw gradient for the CPU integration test."""
    from schur_fast import schur_numpy
    from lambda_floor_polish import I,J,SCALE
    M=np.load(bundle/'M.npy',mmap_mode='r')
    r,b,c=W.shape
    u=decode156(x,ed).reshape(r,b,76)
    y=np.empty((r,c,len(I)))
    for i,z in enumerate(u):y[i]=W[i].T@(z[:,I]*z[:,J]*SCALE)
    y=y.reshape(-1,len(I))
    gy=np.empty_like(y)
    K=y@y.T
    for i in range(0,len(I),128):
        sl=slice(i,i+128)
        gy[:,sl]=4*(K@y[:,sl]-y@M[:,sl])
    hs=[];gs=[]
    for z,bw,t,dy in zip(u,W,x.reshape(r,b,75),gy.reshape(r,c,-1),strict=True):
        a=np.zeros((b,76));a[:,0]=1
        Jv=np.zeros((b,75,76))
        for j,(i,k) in enumerate(ed):
            co=np.cos(t[:,j]*STEP156);sn=np.sin(t[:,j]*STEP156)
            a[:,k]=a[:,i]*sn;a[:,i]*=co
            Jv[:,:j,k]=Jv[:,:j,i]*sn[:,None]
            Jv[:,:j,i]*=co[:,None]
            Jv[:,j,i]=-a[:,k];Jv[:,j,k]=a[:,i]
        G=np.empty((b,76,76))
        G[:,I,J]=G[:,J,I]=(bw@dy)/SCALE
        gs.append((Jv@(2*G@z[:,:,None]))[:,:,0])
        hs.append(schur_numpy(z,bw,Jv))
    return np.vstack(hs).clip(0),np.vstack(gs)

def smoke(args):
    assert args.cpu and os.environ['CUDA_VISIBLE_DEVICES']==''
    bundle=args.bundle or ROOT
    if not (bundle/'raw_check.py').exists() and args.bundle is None:
        bundle=next(ROOT.parent.glob('chem_v10_147_*'))
    runtime_path(bundle)
    fixture=args.fixture or ROOT.parent/'chem_v10_a100_overnight/job04c_winners/11_127_37/candidate.npz'
    if not fixture.is_file():raise FileNotFoundError('Provide --fixture pointing to a real job04c candidate')
    out=(args.out or ROOT/'smoke').resolve()
    src=out/'local';dst=out/'replica'
    with np.load(fixture,allow_pickle=False) as z:f=dict(z)
    original=f['angle_words'];ed0=f['tree_edges'];W=f['W']
    A=len(original);car=make_car5_rows(A)
    v=decode156(original,ed0)
    x,mid=chart156(v,ed0,car)
    h0,_=cpu_diagonal((x+mid)[76:],W,ed0,bundle)
    order=pack_order(ed0,h0.sum(0),20)
    ed=ed0[order]
    assert np.array_equal(v,decode156(original[:,order],ed))
    x,mid=chart156(v,ed,car)
    ticks=x+mid
    assert np.max(abs(abs(np.sum(v*decode156(ticks,ed),1))-1))<2e-12
    h,grad=cpu_diagonal(ticks[76:],W,ed,bundle)
    from lambda_floor_polish import context,hprime,factors
    H=hprime(factors(v[76:].reshape(*W.shape[:2],76),W),f['H2_I']-W.sum(1),context()[0])
    h1=one_weights(ticks[:76],ed,H)
    cases={}
    for contract in ('independent','shared'):
        for title in LAYOUTS:
            plan=GridLock(A,title,contract)
            th=ticks[76:].copy()
            for n in front_schedule(h.size,8):
                mask,values=plan.freeze_two(th,h,grad,int(n))
                th[mask]=values/STEP156
            proof=plan.freeze_one(x[:76],h1)
            assert np.array_equal(np.rint(th).astype(int)%128,plan.q[76:])
            assert plan.flips>0
            k=title+'_'+contract
            cases[k]=dict(planes=proof,flips=plan.flips)
            # Both gauge- and residue-corrupting mutations must fail.
            for bit in (64,1):
                plan.q[1,-1]^=bit
                try:plan.proof()
                except AssertionError:pass
                else:raise AssertionError('mutation accepted')
                plan.q[1,-1]^=bit
    assert len(cases)==8
    trial=src/'smoke_grid.npz'
    checkpoint(trial,**{**f,'tree_edges':ed,'angle_words':plan.q,
                       'U':decode156(plan.q[76:],ed).reshape(f['U'].shape)})
    control=src/'base.npz'
    atomic(control,lambda fp:fp.write(fixture.read_bytes()))
    a=replay([control,trial])
    assert a[0]['chemistry_pass']
    checkpoint(src/'state.npz',stage=1,q=plan.q,fixed=plan.fixed,H=plan.H)
    sync_dir(src,dst)
    checkpoint(src/'state.npz',stage=8,q=plan.q,fixed=plan.fixed,H=plan.H)
    sync_dir(src,dst)
    assert sha256_file(src/'state.npz')==sha256_file(dst/'state.npz')
    with np.load(dst/'state.npz') as z:
        assert int(z['stage'])==8 and np.array_equal(z['q'],plan.q)
        check_planes(z['q'],car,plan.p,True,True)
    assert not list(dst.rglob('*.tmp'))
    b=replay([dst/control.name,dst/trial.name])
    diff=max(1000*abs(i['metrics'][k]-j['metrics'][k]) for i,j in zip(a,b) for k in ('error_1','error_2'))
    assert diff<1e-12 and all(i['sha256']==j['sha256'] for i,j in zip(a,b))
    assert 'torch' not in sys.modules
    result=dict(cases=cases,raw=a,replayed=b,max_diff_mHa=diff,sha=HASH,atomic_sync=True,
                torch_imported=False,bundle=str(bundle),fixture=str(fixture),script_sha=sha256_file(__file__))
    write_json(out/'result.json',result)
    print('SMOKE PASS',len(cases),'layouts/contracts, maximum replay drift mHa',diff,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--backup',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--worker',choices=NAMES)
    parser.add_argument('--budget',type=int)
    parser.add_argument('--stages',type=int)
    parser.add_argument('--steps',type=int,default=220)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--packing',choices=['e2','schur'],default='schur')
    parser.add_argument('--contract',choices=['independent','shared','both'],default='shared')
    parser.add_argument('--layouts',nargs='+',choices=list(LAYOUTS),default=['P7_L12','P9_m20_m16','P11_m20_m16_m14'])
    parser.add_argument('--shapes',nargs='+',choices=NAMES,default=['12_111_35','12_111_33','15_95_27'])
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--bundle',type=Path)
    args=parser.parse_args()
    if args.smoke and args.cpu:return smoke(args)
    if args.smoke or args.cpu:parser.error('use --smoke --cpu together')
    if os.name=='nt':parser.error('production requires the Linux Colab bundle')
    if len(set(args.shapes))!=len(args.shapes) or len(set(args.layouts))!=len(args.layouts):parser.error('duplicate task')
    drive=Path('/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m')
    backup=args.backup or (drive/'checkpoints/7bbe6381f300' if drive.exists() else None)
    if backup is not None:backup=backup.resolve()
    out=(args.out or (ROOT/'runs'/RUN/(args.worker or ''))).resolve()
    out.mkdir(exist_ok=True,parents=True)
    if args.worker:
        return run_worker(args.worker,args.budget or 1800,args.stages or 500,args.steps,out,backup,args)
    dest=backup/RUN if backup else None
    if dest is not None and (dest==out or dest.is_relative_to(out)):raise ValueError('backup overlaps output')
    summary=dict(job=RUN,workers=args.workers,tasks={})
    def launch(name):
        folder=out/name
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',name,
             '--budget',str(args.budget or (2100 if name=='9_127_48' else 1800)),
             '--stages',str(args.stages or (540 if name=='9_127_48' else 500)),
             '--steps',str(args.steps),'--out',str(folder),'--contract',args.contract,'--packing',args.packing,'--layouts',*args.layouts]
        if backup:cmd+=['--backup',str(backup)]
        t0=time.time();print('START',name,flush=True)
        rc=subprocess.call(cmd)
        with LOCK:
            row=dict(rc=rc,elapsed_s=time.time()-t0)
            if rc==0:row.update(read_json(folder/'result.json'))
            summary['tasks'][name]=row
            write_json(out/'summary.json',summary)
        print('DONE',name,rc,flush=True)
    stop=threading.Event()
    def periodic():
        while not stop.wait(300):
            try:sync_dir(out,dest)
            except Exception:traceback.print_exc()
    thread=threading.Thread(target=periodic,daemon=True)
    thread.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(launch,args.shapes))
    finally:
        stop.set();thread.join();sync_dir(out,dest)
    if any(v['rc'] for v in summary['tasks'].values()):raise SystemExit(1)
if __name__=='__main__':main()


