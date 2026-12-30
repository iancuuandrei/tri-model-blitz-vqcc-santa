# SPDX-License-Identifier: Apache-2.0
"""Council 1, track B. Execute only through the council guard."""
from pathlib import Path
import hashlib, sys, os, time, json, math, itertools, ctypes, gc
import psutil
ps=psutil.Process()
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd() and HERE.name=='astra_b28_smallr' and len(ps.cpu_affinity())==1
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'))
import numpy as np
from scipy import linalg as la
from scipy.optimize import linear_sum_assignment
start=time.perf_counter()
def log(*a): print(round(time.perf_counter()-start,2),ps.memory_info().peak_wset,*a,flush=True)
SOTA=HERE.parents[2]
V4=SOTA/'chem_astra_v4apex_rtx5050_allgreen'
V6=SOTA/'chem_astra_v6apex_rtx5050_allgreen'
V3=SOTA/'chem_astra_v3apex_rtx5050_allgreen'
C84=SOTA/'chem_astra84_compiler_gap_cracker'
C85=SOTA/'chem_astra85_omega_coupled_cotrain'
OFF=SOTA.parent/'data'/'official'/'verifiers'
cache=HERE.parent/'chair'/'femoco_ref_cache.npz'
sys.path[:0]=[str(OFF),str(C85)]
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
import omega_cotrain85 as om
import bank_solver82 as bank
files={}
def pin(p):
    p=Path(p).resolve()
    with p.open('rb') as f: files[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
    return p
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,x):
    Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.tolist())+'\n',encoding='utf-8')
def ref_small():
    with np.load(pin(cache)) as z:
        return {k:z[k] for k in z.files if not k.startswith('M_')}
ref=ref_small()
n=76
i,j,sc=map(ref.get,('tril_i','tril_j','w_pair'))
D=len(i)
assert np.array_equal((i,j),np.tril_indices(76))
assert np.array_equal(sc,np.where(i==j,1.,np.sqrt(2.)))
def projectors(u):
    v=u.reshape(-1,n)
    return (v[:,i]*v[:,j]*sc).reshape(*u.shape[:-1],D)
def decode(q,e): return dm.reconstruct_u_vectors(q/64.,e)
def normal(u):return u/np.linalg.norm(u,axis=-1,keepdims=True)
def cold(run):
    if run.suffix=='.npz':
        with np.load(pin(run)) as z:
            w=z['w']
            return normal(z['u'].reshape(*w.shape[:2],76)),w
    meta=json.loads(pin(run/'state.json').read_text())
    for name in ['u','w']:
        path=pin(run/(name+'.npy'))
        assert files[str(path)]==meta[name]
    w=np.load(run/'w.npy')
    u=normal(np.load(run/'u.npy').reshape(*w.shape[:2],76))
    return u,w
def table(name):
    with np.load(pin(V4/(name+'.npz'))) as z:
        for k in ['Hsym_lower','H1_I']: assert np.array_equal(z[k].ravel(),ref[k].ravel())
        w=z['W']
        return z['angle_words'],z['tree_edges'],w,z['H2_I']-w.sum(1)
def y_of(u,w):return (w.transpose(0,2,1)@projectors(u)).reshape(-1,D)
def err(y,M):return float(1e3*np.linalg.norm(y.T@y-M))
b63='submission_b63'
r426='submission_28_63_24_j5_rank426'
c9=V6/'runs/C/continuous/phase5'
c28=V4/'runs/B28/continuous/phase5'
c24=V3/'runs/B24/continuous/phase5.npz'


def h0():
    return ref['h1_thc']-0.5*ref['electrons']*ref['S']+float(ref['beta_1'])*np.eye(n)
def fromvec(v):
    x=np.empty((*v.shape[:-1],n,n));x[...,i,j]=x[...,j,i]=v/sc
    return x
def energy(h,w,o):
    ev=la.eigvalsh(h)
    gap=float(ref['energy_upper']-ref['ecore']+ref['electrons']*ref['beta_1']+np.sum(abs(ev)-ev)+.5*np.vdot(o,o))
    lam=float(abs(ev).sum()+dm.lambda_h2(w,o))
    return dict(E_gap=gap,Lambda=lam,lambda_eff=math.sqrt(max(0,gap*(2*lam-gap))))
def ok(m):
    return bool(m['error_1']<=.020 and m['error_2']<=.020 and m['Lambda']>49 and 3.914898<m['E_gap']<2*m['Lambda'])
def cheap(q,e,w,o,M):
    u=normal(decode(q,e));y=y_of(u[76:].reshape(*w.shape[:2],n),w)
    h=h0()-fromvec(o.ravel()@y)
    x=fromvec(y).reshape(w.shape[0],w.shape[2],n,n)
    e1=dm.h1_thc_reconstruction_error(u[:76],ref['h1_thc'],ref['S'],ref['beta_1'],113,o,x)
    e2=err(y,M)*1e-3
    m=dict(error_1=e1,error_2=e2,**energy(h,w,o))
    m['passed']=ok(m)
    return m
def signerr(u,v):
    return float(np.max(np.abs(u-np.sign(np.sum(u*v,axis=1))[:,None]*v)))
def gauge():
    return np.repeat(np.random.default_rng(6174).integers(0,2,(115,5),dtype='u1'),16,axis=0)
def curvature(q,e,w,o):
    u=decode(q,e)
    h=h0()-fromvec(o.ravel()@y_of(u[76:].reshape(*w.shape[:2],n),w))
    ev,V=la.eigh(h)
    rows,idx=linear_sum_assignment(-abs(u[:n]@V))
    assert np.array_equal(rows,np.arange(n))
    H=bank.curvature(q,e,w,ev[idx])
    z=(w@o[:,:,None]).reshape(-1)
    support=np.eye(n)
    for k in reversed(range(75)):
        a,b=e[k]
        support[a]+=support[b]
        H[n:,k]+=.12*2*(np.pi/64)**2*z*z*((u[n:]**2)@support[a])
    return H
def terminal(e,H,count):
    from itertools import combinations
    leaves=[k for k in range(75) if not np.isin(e[k],e[k+1:]).any()]
    assert len(leaves)>=5*(count+1)
    if count==1:
        prices=[]
        for a,b in combinations(leaves,2):
            h=np.minimum(H[:,a],H[:,b])
            score=np.sort(h[76:].reshape(28,63),axis=1)[:,:38].sum()+.12*np.sort(h[:76])[:45].sum()
            prices.append((float(score),a,b))
        lanes=[]
        for score,a,b in sorted(prices):
            if all(a not in l and b not in l for l in lanes): lanes.append([a,b])
            if len(lanes)==5:break
    else:
        # Put one costly and several complementary low-curvature splits in each lane.
        hc=np.sqrt(H[:,leaves]+1e-32)
        norms=hc.mean(0)
        pool=set(leaves)
        lanes=[]
        for lane in range(5):
            take=[max(sorted(pool),key=lambda col:norms[leaves.index(col)])]
            pool.remove(take[0])
            while len(take)<=count:
                def cost(k):
                    x=np.sort(H[:,take+[k]],axis=1)[:,:-1]
                    v=np.sqrt(x@np.linspace(1.,.7,x.shape[1])+1.e-25)
                    return np.minimum(v[76:],np.quantile(v[76:],.9)).mean()+.04*v[:76].mean()
                best=min(sorted(pool),key=cost)
                take.append(best);pool.remove(best)
            lanes.append(take)
    tail=np.asarray(lanes).T.ravel().tolist()
    assert len(set(e[tail].ravel()))==2*len(tail)
    return [k for k in range(75) if k not in tail]+tail
def locks(M,tables,spec=((1,[24,22,23]),(2,[24,22])),sweeps=2,trials=3):
    q0,e0,w0,o=table(b63)
    g=gauge()
    H0=curvature(q0,e0,w0,o)
    anch=decode(q0,e0)
    rec=[]
    for count,widths in spec:
        cols=terminal(e0,H0,count)
        e=e0[cols]
        q=om.replant(q0[:,cols],e,g)
        H=H0[:,cols]
        p=om.joint_order(q,e,w0,H,g,locks=count,L=12,sweeps=sweeps,seed=985)
        order=p['order']
        sym=signerr(decode(p['q'],e),anch[order])
        assert sym<1.e-13
        w=p['W'];head=75-5*(count+1)
        source=p['q'][:,head:].reshape(len(q),count+1,5)
        h=p['H'][:,head:].reshape(source.shape)
        log('perm',count,cols[head:],sym,p['history'])
        for m in widths:
            P=bank.output_basis(m,82)
            z=om.project_chain(source,h,P,L=12,trials=trials,seed=985)
            q1=p['q'].copy()
            q1[:,head:]=z['words'].reshape(len(q),-1)
            met=cheap(q1,e,w,o,M)
            diff=q1!=p['q']
            log('lock',count,m,int(diff.sum()),z['loss'],met)
            a=dict(count=count,m=m,L=12,permutation_sha=sha(order),tail=cols[head:],within_rho_swaps_search_sweeps=sweeps,
                   changed_banks=int((order//16!=np.arange(len(order))//16).sum()),moved_one=int((order[:76]!=np.arange(76)).sum()),
                   sign_max_abs=sym,perm_loss=p['history'],changed_entries=int(diff.sum()),trials=trials,projection_loss=z['loss'],
                   projected_word_sha=sha(q1),projected=met)
            a['cuts']=[]
            a['loaders']=[]
            for k in range(15-count,15):
                prev=q1[:,5*k-5:5*k];nxt=q1[:,5*k:5*k+5]
                a['cuts'].append([rank_cuts(prev,nxt,k,l) for l in (0,30-m)])
                a['loaders'].append(compile47(prev,nxt,k))
            key=f'f{count}_m{m}'
            tables[key+'_raw']=(q1,e,w,o)
            if count==1 and m in (22,24):
                W,O,hist=projected_blocks(q1,e,w,o,M,iterations=24)
                q2,oe=repair_one(q1,e,W,O,count,waves=8)
                om.validate_chain(q2[:,head:].reshape(len(q),count+1,5),P,12)
                assert np.array_equal(q2[:,65:70]^q2[:,70:],q1[:,65:70]^q1[:,70:])
                a['recovery']=dict(iterations=24,alpha=.055,W_history=hist,one_waves=oe,words=sha(q2),W=sha(W),o=sha(O))
                tables[key+'_refit']=(q2,e,W,O)
                log('recovered',key,hist[-1],oe[-1],energy(h0()-fromvec(O.ravel()@y_of(decode(q2[n:],e).reshape(28,63,n),W)),W,O))
            rec.append(a)
    return rec


def group_whiten(u):
    # q_r = B_r P_r is orthonormal in each group. P_r[b] is packed u_b u_b^T.
    gram=(u@u.transpose(0,2,1))**2
    B=np.array([la.solve_triangular(la.cholesky(g,lower=True),np.eye(len(g)),lower=True) for g in gram])
    return B
def tr(a):return a.swapaxes(-1,-2)
def diagonal_blocks(m):
    return m[np.arange(len(m)),np.arange(len(m))]
def spectral(z,c):
    v,E=np.linalg.eigh((z+tr(z))*.5)
    y=E[:,:,-c:]*np.sqrt(v[:,-c:].clip(0))[:,None,:]
    return y
def grams(u,B):
    r,b,_=u.shape
    p=u.reshape(-1,n)
    g=((p@p.T)**2).reshape(r,b,r,b).transpose(0,2,1,3)
    return B[:,None]@g@tr(B)[None,:]
def projstep(w,g):
    return (g@w[None,:,:,:]).transpose(0,2,1,3).reshape(len(w),w.shape[1],-1)
def cap_fit(u,PM,M2,c,sweeps,initial=None):
    """Exact block PSD projection at fixed directions with a rank cap in each block."""
    r,b,_=u.shape
    B=group_whiten(u)
    g=grams(u,B)
    P=projectors(u)
    T=B@(PM@tr(P))@tr(B)
    assert np.max(abs(diagonal_blocks(g)-np.eye(b)))<1e-8
    if initial is None:
        w=spectral(T,c)
        # Exact global ray minimizer before block relaxation.
        A=w@tr(w);l=projstep(w,g)
        w*=np.sqrt(np.sum(A*T)/np.sum(A*(l@tr(l))))
    else:
        z=np.linalg.solve(tr(B),initial)
        w=spectral(z@tr(z),c)
    def energy2():
        l=projstep(w,g)
        return float(M2+np.sum((w@tr(w))*(l@tr(l)-2*T)))
    history=[math.sqrt(max(0,energy2()))*1.e3]
    for step in range(sweeps):
        for k in (range(r) if step%2==0 else reversed(range(r))):
            z=g[k]@w
            z[k]=0
            z=z.transpose(1,0,2).reshape(b,-1)
            w[k]=spectral((T[k]-z@z.T)[None],c)[0]
        history.append(math.sqrt(max(0,energy2()))*1.e3)
        assert history[-1]<history[-2]+1e-5
    return tr(B)@w,history
def orbital_step(u,w,PM,M,base):
    # Normalized coordinate update of every atom along its projected negative gradient.
    r,b,c=w.shape
    y=y_of(u,w)
    G=y@y.T
    z=G@y-(tr(w)@PM).reshape(-1,D)
    dz=(w@z.reshape(r,c,D)).reshape(-1,D)
    mass=np.einsum('rbc,rbc->rb',w@diagonal_blocks(G.reshape(r,c,r,c).transpose(0,2,1,3)),w)
    v=u.reshape(-1,n)
    move=np.empty_like(v)
    for k in range(0,len(v),96):
        sl=slice(k,k+96)
        move[sl]=(fromvec(dz[sl])@v[sl,:,None])[:,:,0]
    move-=np.sum(v*move,axis=1)[:,None]*v
    move/=mass.ravel().clip(1.e-12)[:,None]
    move/=np.maximum(1.,np.linalg.norm(move,axis=1,keepdims=True)*2)
    move=move.reshape(u.shape)
    for step in (.10,.018):
        un=normal(u-step*move)
        e=err(y_of(un,w),M)
        if e<base:return un,e,step
    return u,base,0.
def fresh_atoms(M):
    # Cold pivoted Nystrom directions. Rank-1 projector candidates from each symmetric pivot.
    diag=M.diagonal().copy()
    L=np.empty((D,48))
    piv=[]
    for k in range(L.shape[1]):
        t=int(np.argmax(diag));piv.append(t)
        L[:,k]=(M[:,t]-L[:,:k]@L[t,:k])/np.sqrt(diag[t])
        diag-=L[:,k]**2
    Mj=fromvec(L.T)
    vals,vecs=np.linalg.eigh(Mj)
    # Large-norm pivot factors first, balance squared contribution across blocks.
    ix=np.argsort(-np.linalg.norm(L,axis=0))
    return vals[ix],tr(vecs)[ix],piv
def cold_basis(data,r,b):
    # For each group, seed projectors using eigenpairs of its Nystrom factors,
    # discounting directions already represented by larger eigenpairs.
    val,evec,_=data
    U=[]
    for h in range(r):
        part=np.arange(h,len(val),r)
        amp=abs(val[part].ravel())
        cand=evec[part].reshape(-1,n)
        ix=np.argsort(-amp)[:min(3*b,len(cand))]
        v=cand[ix]
        gram=(v@v.T)**2
        residual=np.ones(len(ix));cols=np.empty((b,len(ix)))
        sel=[]
        for k in range(b):
            t=int(np.argmax(amp[ix]**2*residual));sel.append(t)
            assert residual[t]>1.e-12
            cols[k]=(gram[t]-cols[:k,t]@cols[:k])/np.sqrt(residual[t])
            residual-=cols[k]**2
        U.append(v[sel])
    return np.array(U)
def shape_cost(r,b,c):
    s=SpinFreeData_V1(r,b,c,76,10,7)
    a=s.outer_state_prep_qubit_cost();z=s.inner_state_prep_qubit_cost()
    A=n+r*b;bits=(A-1).bit_length()
    Q=int(35+a['persistent']+z['persistent']+max(a['temporary'],z['temporary'],128-35-bits))
    T=list(map(int,(s.outer_state_prep(),s.inner_state_prep(),s.givens_rotations())))
    budgets={str(t):((1000*t-1)//(46935*Q)-sum(T))//2 for t in (243730000,220000000,200000000)}
    return dict(shape=[r,b,c],A=A,s=bits,H8=(A+7)//8,H16=(A+15)//16,Q=Q,T_nl=sum(T),parts=T,ccx_budgets_at_46_935=budgets)
def capacity(sweeps=4,do_cold=True,do_update=True):
    M=np.load(cache)['M_shifted']
    M2=float(np.vdot(M,M))
    eig=la.eigvalsh(M,check_finite=False)[::-1]
    neg=float(np.linalg.norm(eig.clip(max=0)))
    def floor(k):return 1e3*math.hypot(neg,np.linalg.norm(eig[k:].clip(min=0)))
    log('floor',floor(290),floor(432))
    assert abs(floor(290)-19.858426)<1e-5
    out=[]
    seeds=fresh_atoms(M)
    for r,b,c,source in [(9,127,48,c9),(24,63,18,c24),(28,63,15,c28)]+[(r,127,min(127,432//r),None) for r in range(8,2,-1)]:
        row=shape_cost(r,b,c);row['rank_floor_mHa']=floor(r*min(b,c))
        if source:
            u,initial=cold(source)
            assert initial.shape[:2]==(r,b)
            row['seed']=str(source)
        else:
            u=cold_basis(seeds,r,b);initial=None
            row['seed']='cold-pivoted-Nystrom'
        PM=(projectors(u).reshape(-1,D)@M).reshape(r,b,D)
        w,hist=cap_fit(u,PM,M2,c,sweeps,initial)
        delta=err(y_of(u,w),M)
        assert abs(delta-hist[-1])<3.e-6
        row.update(PSD_sweeps_mHa=hist,rerun_mHa=delta)
        if do_update:
            u,delta,step=orbital_step(u,w,PM,M,delta)
            row.update(orbital_step=step)
        row.update(upper_mHa=delta,u_sha=sha(u),w_sha=sha(w))
        log('capacity',r,b,c,hist,delta)
        out.append(row)
        del PM,u,w
    return dict(negative_tail_mHa=1000*neg,rank_290_mHa=floor(290),nystrom_pivots=seeds[2],shapes=out)


# Boolean operations are represented by their complete truth tables as Python integers.
# Reversible affine changes of basis, affine fanout, HMR + conditional Z/CZ cost no CCX.
import random
from functools import lru_cache
def each(x):
    while x:
        l=x&-x
        yield l.bit_length()-1
        x^=l
def pack(x):return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def unpack(x,n):return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
def add(B,x,t=0):
    while x:
        k=x.bit_length()-1
        p=B.get(k)
        if p is None:
            B[k]=(x,t)
            return
        x^=p[0];t^=p[1]
    return t
def solve(B,x):
    tag=0
    while x:
        row=B.get(x.bit_length()-1)
        if row is None:return
        x^=row[0];tag^=row[1]
    return tag
def span(values):
    B={}
    for k,x in enumerate(values):add(B,x,1<<k)
    return B
def combo(seq,select):
    v=0
    for k in each(select):v^=seq[k]
    return v
def gfcols(x):
    b={};ix=[];out=[]
    for j,c in enumerate(x.T):
        t=add(b,pack(c),1<<len(ix))
        if t is None:
            t=1<<len(ix);ix.append(j);out.append(0)
        else:
            t^=1<<len(ix)
        for k in each(t):out[k]|=1<<j
    return ix,out
@lru_cache(None)
def solver():
    dll=ctypes.CDLL(str(pin(C84/'rank84.dll')))
    fn=dll.plane84
    fn.argtypes=[ctypes.c_int]*7+[ctypes.c_void_p]*3
    fn.restype=ctypes.c_int
    return fn
def planes(x,seed):
    """Call #84's single-threaded plane search only. Independently solve the high terms."""
    H,L,m=x.shape
    M=np.ascontiguousarray(x[1:]).reshape(H-1,-1)
    kernel=bank.null(M)
    d=len(kernel);rank=L*m-d
    raw=None
    if L>=3 and d>=max(1,m//2-3):
        basis=np.ascontiguousarray(kernel[:63].reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
        buf=np.zeros((256,3),'u4');stat=np.zeros(64,'i4')
        for dt in range(min(m//2+L-3,d),max(0,m//2-4),-1):
            if (m*L-dt)%2:continue
            cnt=solver()(m,L,len(basis),dt,4,seed+100*dt,1,basis.ctypes.data,buf.ctypes.data,stat.ctypes.data)
            assert cnt>=0
            if cnt:
                raw=buf[:cnt].tolist()
                break
    if raw is None:
        # A two-output odd-length identity avoids singletons.
        raw=[]
        for j in range(0,m-1,2):
            if L%2:
                raw.append([3<<j,1,2])
                inds=[[1]+list(range(2,L)),[0]+list(range(2,L))]
            else:inds=[list(range(L))]*2
            for k,idx in enumerate(inds):
                raw.extend([1<<(j+k),1<<a,1<<b] for a,b in zip(idx[::2],idx[1::2]))
        if m%2:
            raw.extend([1<<(m-1),1<<k,(1<<(k+1)) if k+1<L else 0] for k in range(0,L,2))
    B={}
    for t,(s,a,b) in enumerate(raw):
        for j,u in enumerate((a,b)):
            if not u:continue
            v=sum(s<<(m*k) for k in each(u))
            assert add(B,v,1<<(2*t+j)) is None
    F=[0]*(2*len(raw))
    for h,row in enumerate(M,1):
        ids=solve(B,pack(row));assert ids is not None
        for k in each(ids):F[k]|=1<<h
    return [(s,a,b,F[2*k],F[2*k+1]) for k,(s,a,b) in enumerate(raw)],rank
def bits30(x):
    return ((x[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(x),30)
def tt(mask,h=16):return pack(np.arange(h)&mask==mask)
def mixed(x,y):
    # Remove the axes, then binary Mobius transform over the four low bits.
    D0=bits30(x^y).reshape(115,16,30)
    A=D0^D0[:,:1]^D0[:1]^D0[:1,:1]
    for b in [1,2,4,8]:
        k=np.arange(16);a=k[(k&b)!=0];A[:,a]^=A[:,a^b]
    idx,fan=gfcols(A.reshape(-1,30))
    return A[:,:,idx],fan,D0
g555=[[1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15]]
factors={3:(1,2),7:(3,4),11:(3,8),12:(4,8),13:(12,1),14:(12,2),
         5:(1,4),6:(2,4),9:(1,8),10:(2,8),15:(5,10)}
def make_writes(A,fan,seed):
    seq=[];groups=[]
    for group,mon in enumerate(g555):
        cols=[k for k in mon if np.any(A[:,k])]
        atoms,rank=planes(A[:,cols],seed+group)
        # Delay the final degree-four monomial until the first write needing it.
        if group==2:
            atoms.sort(key=lambda t:bool((t[1]|t[2])&(1<<cols.index(15))))
        groups.append(dict(ANF=cols,rank=rank,writes=len(atoms)))
        for s,a,b,f,g in atoms:
            ma=sum(1<<cols[t] for t in each(a))
            mb=sum(1<<cols[t] for t in each(b))
            seq.append((group,combo(fan,s),ma,mb,f,g))
    return seq,groups


def annihilator(fixed,live,future):
    # Choose a width-safe victim outside the longest protectable request prefix.
    # A binary linear form vanishing on that prefix lets CXs preserve its intersection
    # with the cache, even when the actual future controls are not yet resident.
    protected=span(fixed)
    def hits():
        for v in reversed(live):
            x=v
            while x:
                k=x.bit_length()-1
                if k not in protected:
                    y=1<<k
                    for j in sorted(protected):
                        if j>k and (y&protected[j][0]).bit_count()%2:y|=1<<j
                    return y
                x^=protected[k][0]
    for v in future:
        if len(protected)==114:break
        was=len(protected)
        add(protected,v)
        if len(protected)!=was and len(protected)>=len(live) and hits() is None:
            # Remove only the new pivot; the old rows have not changed.
            protected.popitem()
            break
    phi=hits();assert phi
    return phi
class Live:
    """One 'high' CCX multiplies two independent affine forms of the current basis.
    Every release is witnessed by an HMR correction over the retained anchor basis.
    A basis with the constant first represents one fewer physical wire.
    """
    def __init__(self,gg,seed):
        self.rng=random.Random(seed)
        self.free=[(1<<115)-1]+[tt(1<<k,115) for k in range(7)]+gg
        self.v=self.free.copy();self.hist=self.free.copy()
        self.creations=[];self.evicted=0;self.peak=0;self.low=0
        self.base=len(self.free)
        self.sig=hashlib.sha256()
        self.phase_terms=[];self.phase_space={}
        def expose(k):
            for j in range(k+1):
                y=self.v[k]&self.v[j]
                if add(self.phase_space,y,1<<len(self.phase_terms)) is None:self.phase_terms.append(y)
        for k in range(len(self.free)):expose(k)
        assert len(span(self.free))==len(self.free)
        if not gg:
            # Split the seven high bits as 3+4 for a universal quadratic HMR basis.
            for lo,hi in ((0,3),(3,7)):
                for t in range(1,1<<(hi-lo)):
                    if t.bit_count()==1 or not tt(t<<lo,115):continue
                    a=t&-t;b=t^a
                    self.product(1<<self.v.index(tt(a<<lo,115)),1<<self.v.index(tt(b<<lo,115)))
                    expose(len(self.v)-1)
        while len(self.phase_space)<115:
            self.random_extend()
            expose(len(self.v)-1)
        self.fixed=self.v.copy()
        assert len(self.phase_space)==115
    def track(self):
        self.peak=max(self.peak,46+len(self.v)-self.base+self.low)
        assert self.peak<=128
    def product(self,a,b):
        # The two affine controls can be exposed and uncomputed by CNOT and X.
        assert (a>>1) and (b>>1) and (a>>1)!=(b>>1)
        x=combo(self.v,a)&combo(self.v,b)
        self.creations.append((a,b))
        self.v.append(x);self.hist.append(x)
        self.track()
        self.sig.update(f'P{a},{b},{x};'.encode())
    def random_extend(self):
        data=span(self.v)
        while True:
            a=self.rng.getrandbits(len(self.v));b=self.rng.getrandbits(len(self.v))
            if solve(data,combo(self.v,a)&combo(self.v,b)) is None:
                self.product(a,b)
                return
    def purge(self,future):
        phi=annihilator(self.fixed,self.v,future)
        hits=[k for k,x in enumerate(self.v) if (x&phi).bit_count()%2]
        assert hits[0]>=len(self.fixed)
        t=hits[-1];x=self.v[t]
        for k in hits[:-1]:self.v[k]^=x
        del self.v[t]
        # CZ, Z and global NEG terms conditioned on this outcome cancel every phase.
        coeff=solve(self.phase_space,x)
        assert combo(self.phase_terms,coeff)==x
        self.sig.update(f'E{hits},{coeff};'.encode())
        self.evicted+=1
    def steer(self,S,extra):
        # Find x and y such that x*y lies in span(live,extra) outside span(live).
        # For a fixed x the other argument follows by one GF(2) elimination.
        N=len(self.v);T=S.copy()
        for v in extra:
            add(T,v,1<<len(T))
        assert len(T)>N
        for trial in range(2000):
            a=self.rng.getrandbits(N)
            x=combo(self.v,a);B=T.copy();sh=len(T)
            for k,y in enumerate(self.v[1:],1):
                t=add(B,x&y,1<<(sh+k))
                if t is not None and (t&((1<<sh)-1))>>N:
                    b=t>>sh
                    self.product(a,b)
                    assert solve(T,self.v[-1]) is not None
                    assert add(S,self.v[-1],1<<N) is None
                    return
        raise ArithmeticError(('steer',N,len(T)))
    def prime(self,future):
        # First use arbitrary products to bootstrap a sufficiently large live basis.
        while len(self.v)<(30 if self.base==8 else 24):self.random_extend()
        assert len(span(self.v))==len(self.v)
        cap=self.base+82-self.low
        S=span(self.v);T=S.copy();extra=[]
        for x in future:
            if len(T)==cap:break
            if add(T,x) is None:extra.append(x)
        while len(S)<len(T):self.steer(S,extra)
    def require(self,future,low):
        cap=self.base+82-low
        while len(self.v)>cap:self.purge(future)
        self.low=low;self.track()
        if len(self.hist)==len(self.fixed):self.prime(future)
        S=span(self.v)
        for x in future[:2]:
            if solve(S,x) is None:
                if len(self.v)==cap:
                    self.purge(future)
                    S=span(self.v)
                self.steer(S,[x])
        for x in future[:2]:
            mask=solve(S,x)
            assert mask is not None and combo(self.v,mask)==x
        assert len(S)==len(self.v)
    def finish(self):
        # Undo remaining live products in the X basis. Anchors are unmodified.
        for x in self.v[len(self.fixed):]:
            assert combo(self.phase_terms,solve(self.phase_space,x))==x
        for k in reversed(range(self.base,len(self.fixed))):
            a,b=self.creations[k-self.base]
            assert a<(1<<k) and b<(1<<k)
            assert (combo(self.v,a)&combo(self.v,b))==self.v[k]
        self.v=self.free.copy()
        assert len(self.hist)-self.base==len(self.creations)
def compile47(x,y,k):
    A,fan,D0=mixed(x,y)
    seq,groups=make_writes(A,fan,1700+k*13)
    gauge=(y>>6)^((y>>5)&1)
    assert np.array_equal(gauge,gauge[::16][np.arange(len(y))//16])
    if k:assert np.array_equal(gauge,(x>>6)^((x>>5)&1))
    gg=[pack(t) for t in gauge[::16].T]
    live=Live(gg if k else [],900+k)
    future=[v for *_,f,g in seq for v in (f,g)]
    lo_base={1,2,4,8};low=set(lo_base);made=set();prev=-1
    low_tt=[tt(h) for h in range(16)]
    # Accumulate the physical product truth table (including both separable spills).
    res=D0.copy()
    for t,(group,s,a,b,f,g) in enumerate(seq):
        if group!=prev:
            low=set(lo_base);prev=group
        for z in g555[group]:
            if z in low:continue
            if z==15 and not ((a|b)>>z):continue
            left,right=factors[z]
            assert left in low and right in low and z not in made
            assert low_tt[z]==(low_tt[left]&low_tt[right])
            made.add(z);low.add(z)
        assert all(z in low for z in each(a|b))
        live.require(future[2*t:],len(low)-4)
        l1=combo(low_tt,a);l2=combo(low_tt,b)
        # One CCX, two independent controls (low masks independent), arbitrary fanout.
        assert l1 and l1!=l2 and not (l1&1 or l2&1)
        if not l2:assert f and not g
        prod=(unpack(f,115)[:,None]^unpack(l2,16))&(unpack(g,115)[:,None]^unpack(l1,16))
        res^=prod[:,:,None]*unpack(s,30)
        live.sig.update(f'W{s},{l1},{l2},{f},{g};'.encode())
    assert len(made)==11
    # Every nonlinear low monomial is HMR-erased in reverse order within its own stage.
    H=span(live.hist)
    assert len(H)==115
    hi=np.zeros_like(res[:,0]);lo=np.zeros_like(res[0])
    lowspan=span(low_tt)
    for t in range(30):
        hh=pack(res[:,0,t]);ll=pack(res[0,:,t]^res[0,0,t])
        hi[:,t]=unpack(combo(live.hist,solve(H,hh)),115)
        lo[:,t]=unpack(combo(low_tt,solve(lowspan,ll)),16)
    assert np.array_equal(res,hi[:,None,:]^lo[None,:,:])
    # Bit 6 xor bit 5 is exposed by a CX before/after. B0 writes it from high history.
    if not k:
        assert not x.any()
        for z in gg:assert combo(live.hist,solve(H,z))==z
    live.finish()
    nr=len(live.creations)
    return dict(k=k,m=len(fan),groups=groups,hi=nr,lo=len(made),writes=len(seq),CCX=nr+len(made)+len(seq),
                peak_width=live.peak,high_evictions=live.evicted,fixed_high=len(live.fixed),trace=live.sig.hexdigest(),
                all_directions=2*len(x),hmr_count=nr+len(made),ordered_depth4_delayed=True)
def compile15(y,indices=range(15)):
    ans=[]
    for k in indices:
        nxt=y[:,k*5:k*5+5]
        before=y[:,k*5-5:k*5] if k else np.zeros_like(nxt)
        v=compile47(before,nxt,k)
        ans.append(v)
        log('symbolic',k,v['m'],v['hi'],v['writes'],v['CCX'],v['peak_width'])
    return ans


def projected_models():
    out=[]
    S={(r,127,min(127,432//r)) for r in range(3,10)}
    S.update([(5,127,81),(6,127,67),(7,127,58),(8,127,51),(9,127,45),
              (11,127,37),(24,63,18),(28,63,15),(28,63,24)])
    for dims in sorted(S):
        z=shape_cost(*dims)
        def price(cost):return 46.935*z['Q']*(z['T_nl']+2*cost)
        if z['H8']<=184:
            # Simplified calibration, deliberately neglecting reloads, no feasibility inference.
            leader=z['H8']-(z['s']-3+6)+4+96
            z['m8_ccx']=leader
            z['plain3_8']=price(15*leader+5)
            for L,fix in ((12,11+132),(6,3+66)):
                follow=z['H16']-(z['s']-4+6)+fix
                z[f'ten_F22_L{L}']=price(5*leader+5+10*follow)
                z[f'F22_L{L}_cost']=follow
        if dims in [(11,127,37),(24,63,18),(28,63,15),(28,63,24)]:
            z['same_CCX_3996']=price(3996)
            z['same_CCX_3892']=price(3892)
            z['same_CCX_3500']=price(3500)
        out.append(z)
    return out
def rank_cuts(x,y,k,extra=0):
    """Lower bounds within 3 separate, sequential groups of #84 paired-plane writes."""
    A,fan,_=mixed(x,y)
    g=((y>>6)^((y>>5)&1))[::16]
    base=[(1<<115)-1]+[tt(1<<t,115) for t in range(7)]
    if k:base+=[pack(col) for col in g.T]
    sets=[];ranks=[]
    for group in g555:
        X=A[:,group,:].reshape(115,-1)
        sets.append([pack(col) for col in X.T])
        ranks.append(len(span(sets[-1])))
    def d(a,b):
        # Even allowing extra free arbitrary high controls, this many directions are necessary.
        return max(0,len(span(base+sum(sets[a:b],[])))-len(base)-extra)
    cut=[d(0,3),d(0,1)+d(1,3)-82,d(0,2)+d(2,3)-82,
        d(0,1)+d(1,2)+d(2,3)-164]
    writes=sum((v+1)//2 for v in ranks)
    lo=max(0,len(span(pack(t) for t in A[:,1:].transpose(1,0,2).reshape(15,-1)))-4)
    return dict(block_ranks=ranks,dims=[d(k,k+1) for k in range(3)],cuts=cut,high_min=max(cut),
                writes_min=writes,low_min=lo,total_min=writes+max(cut)+lo)
def baseline47():
    q,e,w,o=table(b63)
    y=om.replant(q,e,gauge())
    drift=signerr(decode(y,e),decode(q,e));assert drift<1.e-13
    rows=compile15(y)
    lower=[]
    for k in range(15):
        nxt=y[:,5*k:5*k+5]
        x=y[:,5*k-5:5*k] if k else np.zeros_like(nxt)
        cost=rank_cuts(x,nxt,k)
        assert cost['total_min']<=rows[k]['CCX']
        lower.append(cost)
    return dict(post_sign_sha=sha(y),sign_error=drift,per_loader=rows,cuts=lower,
                lower_CCX=sum(x['total_min'] for x in lower),CCX=sum(x['CCX'] for x in rows))


def projected_blocks(q,e,w,o,M,iterations=25,alpha=.055):
    """Fixed-word joint weight correction, in whitened local coordinates.
    Minimize E2^2 + alpha * distance to a frozen one-body spectral target squared.
    Each line minimization uses the actual quartic, including all cross terms.
    """
    u=normal(decode(q,e));r,b,c=w.shape
    P0=projectors(u[n:].reshape(r,b,n))
    B=group_whiten(u[n:].reshape(r,b,n))
    Q=B@P0;flat=Q.reshape(-1,D)
    z=np.linalg.solve(tr(B),w)
    G=grams(u[n:].reshape(r,b,n),B)
    G0=G.transpose(0,2,1,3).reshape(r*b,r*b).copy()
    Dloc=(flat@M).reshape(r,b,D)@tr(Q)
    M2=np.vdot(M,M)
    h=h0()-fromvec(o.ravel()@y_of(u[n:].reshape(r,b,n),w))
    ev,V=la.eigh(h)
    _,perm=linear_sum_assignment(-abs(u[:n]@V))
    htarget=u[:n].T@(ev[perm,None]*u[:n])
    v=(h0()-htarget)[i,j]*sc
    v2=np.dot(v,v)
    dz=(flat@v).reshape(r,b)
    def interaction(t):
        # diagonal blocks of G diag(t_r) G
        a=G@t[None]
        return (a@tr(G)).sum(axis=1)
    def hsq(z):
        a=(z@o[:,:,None]).reshape(-1)
        return a@(G0@a)-2*np.vdot(dz,a)+v2
    def components(z):
        A=z@tr(z);R=interaction(A)-Dloc
        return float(M2+np.vdot(A,R-Dloc)),float(hsq(z)),R
    a,b1,K=components(z);history=[]
    ridge=1.e-5
    lastgrad=lastp=None
    for it in range(iterations):
        proj=dz-(G0@(z@o[:,:,None]).reshape(-1)).reshape(r,b)
        grad=2*(K@z)-alpha*proj[:,:,None]*o[:,None,:]
        scale=2*(tr(z)@z)+alpha*o[:,:,None]*o[:,None,:]+ridge*np.eye(c)
        d=-tr(np.linalg.solve(scale,tr(grad)))
        if lastgrad is not None:
            beta=max(0.,np.vdot(d,grad-lastgrad)/lastprod)
            if np.vdot(grad,d+beta*lastp)<.05*np.vdot(grad,d):p=d+beta*lastp
            else:p=d
        else:p=d
        lastprod=np.vdot(d,grad);lastgrad=grad;lastp=p
        E=p@tr(z);E+=tr(E).copy();F=p@tr(p)
        I=interaction(E);J=interaction(F)
        da=(p@o[:,:,None]).ravel()
        pol=np.array([a+alpha*b1,2*np.vdot(grad,p),
            2*np.vdot(K,F)+np.vdot(I,E)+alpha*(da@(G0@da)),2*np.vdot(I,F),np.vdot(J,F)])
        roots=np.roots([4*pol[4],3*pol[3],2*pol[2],pol[1]])
        opts=[0.]+[x.real for x in roots if abs(x.imag)<1e-10 and x.real>0]
        step=min(opts,key=lambda x:np.polynomial.polynomial.polyval(x,pol))
        if not step:break
        z+=step*p
        K+=step*I+(step*step)*J
        a+=2*step*(np.vdot(K-step*I-step**2*J,E))+step**2*(pol[2]-alpha*(da@(G0@da)))+step**3*pol[3]+step**4*pol[4]
        b1=hsq(z)
        if it in (0,3,7,15,iterations-1):
            aa,bb,KK=components(z)
            assert abs(a-aa)<5.e-9 and abs(b1-bb)<5.e-9
            assert np.max(abs(K-KK))<1e-8
            history.append((it+1,math.sqrt(aa)*1e3,math.sqrt(bb)*1e3))
    W=tr(B)@z
    y=(tr(z)@Q).reshape(-1,D)
    O=o.copy()
    # Orthogonal Newton projection to the desired gap. Neither W nor e2 changes.
    for _ in range(12):
        h=h0()-fromvec(O.ravel()@y)
        g=energy(h,W,O)['E_gap']-3.914912
        if abs(g)<1e-10:break
        e0,V=la.eigh(h)
        mask=V[:,e0<0]
        qneg=(mask@mask.T)[i,j]*sc
        grad=O.ravel()+2*y@qneg
        O-=g*grad.reshape(O.shape)/np.dot(grad,grad)
    return W,O,history
def save_research_data(q,e,w,o,count,m):
    np.savez('lock_%d_%d.npz'%(count,m),words=q,edges=e,W=w,o=o)


def repair_one(q,e,w,o,count,waves=7):
    """Fixed W,o, discrete local one-body search. Only common XOR on locked terminal lanes."""
    h=h0()-fromvec(o.ravel()@y_of(decode(q[n:],e).reshape(*w.shape[:2],n),w))
    ev,V=la.eigh(h)
    q=q.copy()
    head=75-5*(count+1)
    g=gauge()[:n]
    wave_err=[]
    for it in range(waves):
        u=decode(q[:n],e)
        _,ix=linear_sum_assignment(-abs(u@V))
        weights=ev[ix]
        D1=u.T@(weights[:,None]*u)-h
        wave_err.append(float(np.linalg.norm(D1)*1000))
        v=np.zeros_like(u);v[:,0]=1.
        amp=np.empty((n,75))
        th=q[:n]*np.pi/64
        co=np.cos(th);si=np.sin(th)
        for k,(a,b) in enumerate(e):
            amp[:,k]=v[:,a];v[:,b]=v[:,a]*si[:,k];v[:,a]*=co[:,k]
        paths=np.tile(np.eye(n),(n,1,1))
        # Keep the best tested action in each row, then accept sequentially against exact residuals.
        best=np.zeros(n);move=np.zeros((n,75),'u1');un=u.copy();z=np.arange(n)
        def price(choices,cols,a):
            upd=(choices@(D1)) * choices
            val=2*weights[:,None]*(upd.sum(2)-np.sum((u@D1)*u,axis=1)[:,None])
            val+=2*weights[:,None]**2*(1.-np.sum(choices*u[:,None],axis=2)**2)
            sel=np.argmin(val,axis=1)
            use=val[z,sel]<best-1.e-16
            rows=z[use]
            best[rows]=val[rows,sel[rows]]
            un[rows]=choices[rows,sel[rows]]
            move[rows]=0
            move[np.ix_(rows,cols)]=a[rows,sel[rows]]
        for lane in range(5):
            cols=np.arange(head+lane,75,5)
            raw=((q[:n,None,cols]&63)^np.arange(64)[:,None])
            physical=raw|(((raw>>5)^g[:,None,lane,None])<<6)
            choices=np.broadcast_to(u[:,None],(n,64,n)).copy()
            for hidx,col in enumerate(cols):
                a,b=e[col]
                ang=physical[:,:,hidx]*np.pi/64
                choices[:,:,a]=np.cos(ang)*amp[:,None,col]
                choices[:,:,b]=np.sin(ang)*amp[:,None,col]
            price(choices,cols,(physical^q[:n,None,cols]).astype('u1'))
        steps=np.array([-2,-1,1,2])
        for k in reversed(range(75)):
            a,b=e[k]
            left=paths[:,a].copy();right=paths[:,b]
            paths[:,a]=co[:,k,None]*left+si[:,k,None]*right
            if k>=head:continue
            base=paths[:,a]*amp[:,k,None]
            tangent=(co[:,k,None]*right-si[:,k,None]*left)*amp[:,k,None]
            raw=np.clip(bank.signed(q[:n,k])[:,None]+steps,-32,31)%64
            physical=raw|(((raw>>5)^g[:,None,k%5])<<6)
            theta=(physical-q[:n,k,None])*np.pi/64
            v=u[:,None]+(np.cos(theta)-1)[:,:,None]*base[:,None]+np.sin(theta)[:,:,None]*tangent[:,None]
            price(v,[k],(physical^q[:n,k,None])[:,:,None].astype('u1'))
        won=0
        for row in np.argsort(best):
            if best[row]>=0:break
            du=weights[row]*(np.outer(un[row],un[row])-np.outer(u[row],u[row]))
            if 2*np.vdot(D1,du)+np.vdot(du,du)<0:
                D1+=du;q[row]^=move[row];won+=1
        assert np.max(abs(decode(q[:n],e).T@(weights[:,None]*decode(q[:n],e))-h-D1))<2.e-13
        if won==0:break
    return q,wave_err
def official(tables):
    # Recover unshifted integrals in 76-row slices so that the verifier can allocate its delta.
    gc.collect()
    m=np.load(cache)['M_packed']
    m/=sc[:,None];m/=sc[None,:]
    a,b=np.indices((n,n));hi=np.maximum(a,b)
    idx=(hi*(hi+1)//2+np.minimum(a,b)).ravel()
    # Keep the read-only reference file-backed, as in #88. The evaluator may also
    # require a contiguous copy of its N^4 residual. A stricter local RSS cap preserves
    # the enclosing guard limits. No change to job commitment, affinity or the mutex.
    import tempfile
    k32=ctypes.WinDLL('kernel32',use_last_error=True)
    assert k32.SetProcessWorkingSetSizeEx(ctypes.c_void_p(-1),ctypes.c_size_t(4<<20),
                                         ctypes.c_size_t(710<<20),4)
    fh=tempfile.TemporaryFile(dir=HERE)
    tei=np.memmap(fh,mode='w+',dtype='f8',shape=(n*n,n*n))
    for k in range(0,n*n,n):
        tei[k:k+n]=m[np.ix_(idx[k:k+n],idx)]
    tei.flush()
    del m,tei
    tei=np.memmap(fh,mode='r',dtype='f8',shape=(n*n,n*n))
    native=dict(oei=ref['oei'],electrons=int(ref['electrons']),ecore=float(ref['ecore']),tei=tei.reshape((n,)*4))
    assert np.max(abs(native['oei']-.5*np.einsum('prrq->pq',native['tei'])-ref['h1_thc']))<1e-12
    ans={}
    for name,(q,e,w,o) in tables.items():
        vals=dm.evaluate_dfthc_angle_words(q,w,o,ref['S'],float(ref['beta_1']),native,brot=7,tree_edges=e,energy_upper=float(ref['energy_upper']))
        vals['passed']=ok(vals)
        log('official',name,vals)
        ans[name]=vals
    del native,tei
    fh.close()
    return ans


def load_bounds():
    # The memo contains only this member's earlier guarded numeric run. If absent or
    # mismatched, replay the whole reference-only + three cold-initialized sweeps.
    p=HERE/'bounds.json'
    if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()=='4a142f9c69aa8a51dd4e32c5973d3e256df2f953c7c0f1e49332071b282a4671':
        memo=json.loads(p.read_text())
        if all(files[str(pin(path))]==h for path,h in memo['files'].items()):
            return memo['data'],memo['peak'],True
    z=capacity()
    return z,ps.memory_info().peak_wset,False
def main():
    from dfthcsos.scoreinfra import reference as rr
    for p in (HERE/'check.py',HERE.parent/'guard.py',HERE.parent/'limit.py',HERE.parent/'BRIEF.md',
              OFF/'dfthcsos'/'verify.py',OFF/'dfthcsos'/'scoreinfra'/'circuits.py',
              OFF/'dfthcsos'/'scoreinfra'/'costs_prepare.py',Path(dm.__file__),Path(rr.__file__),
              rr.PACKAGED_FIXED_SHIFTS,C85/'omega_cotrain85.py',C85/'bank_solver82.py',
              C85/'omega_perm85.cpp',C85/'omega_perm85.dll',C84/'rank84.cpp',C84/'rank84.dll'):
        pin(p)
    assert str(ref['fcidump_sha256'])==rr.FCIDUMP_SHA256
    assert all(np.array_equal(ref[k],v) for k,v in rr.load_fixed_shifts().items())
    assert np.array_equal(dm.symmetric_from_lower(ref['Hsym_lower'],76),ref['S'])
    assert abs(float(ref['H1_I'])-.5*np.trace(ref['S'])-float(ref['beta_1']))<1e-12
    log('Council B audit')
    cap,peak,reuse=load_bounds()
    dims=shape_cost(28,63,24)
    assert dims['T_nl']==5885 and dims['Q']==390
    tables={b63:table(b63),r426:table(r426)}
    table('submission')
    assert files[str(V4/'submission.npz')]==files[str(V4/(r426+'.npz'))]
    q,e,w,o=tables[b63]
    tables['planted_b63']=(om.replant(q,e,gauge()),e,w,o)
    base=baseline47()
    log('verified total',base['CCX'],'cut LB',base['lower_CCX'])
    dump('trace.json',dict(data=base,files=files,peak=ps.memory_info().peak_wset))
    lock_rows=locks(np.load(cache)['M_shifted'],tables)
    dump('probes.json',lock_rows)
    # Save the packed verification state before allocating the full ERI tensor.
    rawdata=dict(scope='VERIFIED packed and symbolic calculations',baseline=base,locks=lock_rows,inputs_sha256=files,
                 VERIFIED_capacity=cap,bounds_run_peak_RSS_bytes=peak,projections_46_935=projected_models(),
                 peak_RSS_bytes=max(peak,ps.memory_info().peak_wset))
    dump('receipt.json',rawdata)
    direct=official(tables)
    assert all(direct[k]['passed'] for k in (b63,r426,'planted_b63'))
    for a in lock_rows:
        key=f"f{a['count']}_m{a['m']}"
        m=direct[key+'_raw']
        for field in ('error_1','error_2','E_gap','lambda_eff','Lambda'):
            assert abs(a['projected'][field]-m[field])<1e-9
    for k in ('CCX','lower_CCX'):
        base['score_'+k]=direct['planted_b63']['lambda_eff']*dims['Q']*(dims['T_nl']+2*base[k])
    base['same_cost_at_rank426_lambda_only']=direct[r426]['lambda_eff']*390*(5885+2*base['CCX'])
    out=dict(scope='VERIFIED symbolic XOR on all reachable addresses, HMR phase identities, direct official math, SpinFreeData_V1. No KMB or salts.',
        inputs_sha256=files,fcidump_sha256_from_cache=str(ref['fcidump_sha256']),python=sys.version,numpy=np.__version__,
        certified_context_only=dict(source='#86 per BRIEF.md',score=274279553.9219718,CCX=3996),
        baseline=base,shape=dims,locks=lock_rows,official_angle_word_metrics=direct,
        VERIFIED_capacity=cap,bounds_memo_used=reuse,bounds_run_peak_RSS_bytes=peak,
        projections_46_935=projected_models(),cpu_affinity=ps.cpu_affinity(),guarded_wall_s=time.perf_counter()-start)
    out['peak_RSS_bytes']=max(peak,ps.memory_info().peak_wset)
    assert out['peak_RSS_bytes']<880000000
    dump('receipt.json',out)
    log('receipt done',base['CCX'],base['score_CCX'])
if __name__=='__main__':main()

