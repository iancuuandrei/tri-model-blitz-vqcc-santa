# SPDX-License-Identifier: Apache-2.0
"""D-CHEM-0040. CPU only. Run using python -I -B guard.py check.py [stage]."""
import sys, os, gc, time, hashlib, json, math, gzip, itertools, random
from collections import Counter
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
SOTA=HERE.parents[1]
VER=SOTA.parent/'data/official/verifiers/dfthcsos'
J=SOTA/'chem_astra_gpu98_227k_sub256m_and_r9_gamma0/runs/endgame/joint0_1.npz'
T=SOTA/'chem_astra100_certify_gpu98_260m_allgreen/release/submission.npz'
SCHEMA=HERE.parent/'DISCOVERY_ARCHIVE/SCHEMA.json'
PS=psutil.Process()
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert len(PS.cpu_affinity())==1 and Path.cwd()==Path(os.environ["TEMP"])==HERE
assert os.environ["CUDA_VISIBLE_DEVICES"] in ("","-1")
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
assert all(os.environ[k]=="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
clock=time.monotonic()
def log(*a):print(round(time.monotonic()-clock,2),*a,flush=True)
def digest(file):
    with open(file,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(file,data):
    temp=Path(str(file)+'.partial')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+"\n",'utf8')
    temp.replace(file)
def read(file):return json.loads(Path(file).read_text('utf8'))
def peak():
    val=PS.memory_info().peak_wset
    assert val<650000000 and 'torch' not in sys.modules
    return val
def pin():
    files={J:'cc2b3222cff149f381699ee5c2395b902ff137e365c7cb2e22d5b5dae7ad8fbf',
     T:'5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292',
     VER/'FeMoCo76o113e.fcidump':'e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd',
     VER/'FeMoCo76o113e.fixed_shifts.npz':'7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87',
     VER/'scoreinfra/dfthc_math.py':'ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8',
     VER/'scoreinfra/reference.py':'a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39',
     VER/'verify.py':'0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d',
     SCHEMA:'d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6'}
    for p,h in files.items():assert digest(p)==h,p
    return {str(p):h for p,h in files.items()}
inputs=pin()
sys.path.insert(1,str(VER))
# The #98 CPU checker used this CPython 3.13 NumPy build. No GPU library is loaded.
sys.path.insert(2,r'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Lib\site-packages')
import numpy as np
from scoreinfra import reference as source, dfthc_math as dm
from scipy import linalg as la
from scipy.optimize import linear_sum_assignment
start=sys.argv[1] if len(sys.argv)>1 else 'all'
N=76; A=1473; B=127; R=11; C=37
I,Jj=np.tril_indices(N); D=len(I); sc=np.where(I==Jj,1.,np.sqrt(2.))
fixed=source.load_fixed_shifts()
S=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype(float)
beta=float(fixed['H1_I'].item())-.5*np.trace(S)
def table(file):
    with np.load(file,allow_pickle=False) as d:
        return d['angle_words'].astype('u1'),d['W'].astype(float),d['H2_I'].astype(float),d['tree_edges'].astype(int)
q,w,wb,edge=table(J)
off=wb-w.sum(1)
def gauge(q):return (q>>6)^((q>>5)&1)
def canon(bits,g=0):return (bits&63)|((((bits>>5)&1)^g)<<6)
def dec(q,e=edge):
    z=dm.reconstruct_u_vectors(q/64.,e)
    return z/np.linalg.norm(z,axis=1,keepdims=True)
def refload():
    global ref
    ref=source.load_reference(source.check_fcidump())
    log('official raw read',peak())
    # read-only file-backed copy permits paging during N^4 contractions
    h=ref.pop('tei')
    h.tofile('work/tei.bin')
    ref['tei']=np.memmap('work/tei.bin',mode='r',dtype='float64',shape=h.shape)
    del h
    np.savez('work/ref.npz',**{k:v for k,v in ref.items() if k!='tei'})
    gc.collect()
def reopen():
    global ref
    b=read('work/base.json')
    for p,h in b['cache'].items():assert digest(p)==h
    with np.load('work/ref.npz') as z:ref={k:z[k] if z[k].shape else z[k].item() for k in z.files}
    ref['tei']=np.memmap('work/tei.bin',mode='r',dtype='float64',shape=(N,)*4)
def exact(z,ww=w,oo=off,e=edge):
    m=dm.evaluate_dfthc_angle_words(z,ww,oo,S,beta,ref,brot=7,tree_edges=e,energy_upper=source.UPPER_ENERGY)
    peak()
    if not np.isfinite(m['lambda_eff']):m['lambda_eff']=None
    return m
def baseline():
    Path('work').mkdir(exist_ok=True)
    for path in [J,T]:
        z,ww,h,e=table(path)
        g=gauge(z).reshape(A,15,5)
        log(path.name,np.__version__,z.shape,ww.shape,'gauge',g.sum(),'varies by batch',np.count_nonzero(g^g[:,0:1]),'varies by bank',[(m,np.count_nonzero(g^g[np.arange(A)//m*m])) for m in (8,16,32)])
        log('edges',e.tolist()[:24],'counts',np.sum(g,axis=(0,2)))
    refload()
    out={'inputs':inputs,'numpy':np.__version__,'cache':{p:digest(p) for p in ['work/tei.bin','work/ref.npz']}}
    for path,goal in [(J,read(J.with_suffix('.cpu.json'))['official']),(T,read(T.parents[1]/'verify_logs/salt0.json')['metrics'])]:
        z,ww,h,e=table(path)
        got=exact(z,ww,h-ww.sum(1),e)
        windows=goal if path==J else read(J.parents[2]/'arms/N1final/lambda/margin2.cpu.json')['official']
        assert got==windows
        assert np.array_equal(dec(z,e)[76:].reshape(11,127,76),np.load(path)['U'])
        log(path.name,got,'identical Windows',got==windows,'vs archive',got==goal,peak())
        out[path.name]={'metrics':got,'identical_windows':got==windows,'U_bit_exact':True,'historical':goal,'identical':got==goal,'hex_errors':[got[k].hex() for k in ('error_1','error_2')]}
    out['peak']=peak()
    dump('work/base.json',out)
if start in ('all','base'):baseline()



def repeat():
    reopen()
    b=read('work/base.json')
    for path in [J,T]:
        z,ww,h,e=table(path)
        got=exact(z,ww,h-ww.sum(1),e)
        goal=b[path.name]['historical']
        log(np.__version__,path.name,got,got==goal)
        assert np.array_equal(dec(z,e)[76:].reshape(11,127,76),np.load(path)['U'])
if start=='repeat':repeat()


def projected(v):return v[...,I]*v[...,Jj]*sc
def packed(m):return m[...,I,Jj]*sc
def target():
    M=np.empty((D,D))
    x=ref['tei'].reshape(N*N,N*N)
    iz=I*N+Jj
    for a in range(0,D,96):
        M[a:a+96]=x[iz[a:a+96,None],iz]
    b=np.where(I==Jj)[0]
    M[:,b]+=.5*S[I,Jj,None]
    M[b]+=.5*S[I,Jj]
    M*=sc
    M*=sc[:,None]
    return M
def mass_chart(v):
    # At rotation j, subsequent rotations preserve the two orthogonal
    # subtrees. r is their sum, s is its pi/2 rotation.
    r=np.eye(N)
    p=dec(q)
    before=[]
    a=np.zeros_like(p)
    a[:,0]=1
    for j,(i,k) in enumerate(edge):
        before.append(a[:,i].copy())
        theta=q[:,j].astype(float)*np.pi/64
        a[:,i]=before[-1]*np.cos(theta)
        a[:,k]=before[-1]*np.sin(theta)
    norms=np.linalg.norm(a,axis=1)
    for j in reversed(range(N-1)):
        i,k=edge[j]
        theta=q[:,j].astype(float)*np.pi/64
        scale=before[j]/norms
        # The two subtrees can differ by row. Propagate derivative only
        # along subsequent edges instead of forming a dense Jacobian.
        s=np.zeros_like(p)
        s[:,i]=-scale*np.sin(theta)
        s[:,k]=scale*np.cos(theta)
        for t in range(j+1,N-1):
            b,c=edge[t]
            ang=q[:,t].astype(float)*np.pi/64
            s[:,c]=s[:,b]*np.sin(ang)
            s[:,b]*=np.cos(ang)
        r[i]+=r[k]
        yield j,p*r[i],s,np.flatnonzero(r[i])
def single_one(v,ww,oo):
    X=dm.reconstruct_x(v[N:].reshape(R,B,N),ww)
    X=np.tril(X)+np.tril(X,-1).swapaxes(2,3)
    hp=dm.build_h1_prime(ref['h1_thc'],S,beta,source.ELECTRONS,oo,X)
    val,U=np.linalg.eigh(hp)
    ov=np.abs(v[:N]@U)
    _,perm=linear_sum_assignment(-ov)
    lam=val[perm]
    E=(v[:N].T*lam)@v[:N]-hp
    # Minimum reassignment penalty to return an occupied column to a.
    co=ov[:,perm]
    cost=co.diagonal()[:,None]-co
    for j in range(N):cost=np.minimum(cost,cost[:,j,None]+cost[j])
    assert np.min(cost.diagonal())>-1e-10
    return hp,val,U,ov,perm,E,cost
ticks=np.arange(128,dtype=float)*np.pi/64
cs=np.cos(ticks)-1
sn=np.sin(ticks)
coef=np.stack([cs,sn,np.cos(2*ticks)-1,np.sin(2*ticks)],1)
def one_at(terms,u,r,s):
    hp,val,U,ov,perm,E,cost=terms
    delta=np.zeros((N,128))
    changes=0
    risk=np.zeros(N,bool)
    base=(E*E).sum()
    for a in range(N):
        x=u[a]+cs[:,None]*r[a]+sn[:,None]*s[a]
        lam=val[perm[a]]
        z=x@u[a]
        delta[a]=2*lam*(((x@E)*x).sum(1)-u[a]@E@u[a])+2*lam**2*(1-z*z)
        alt=np.abs(x@U)
        margin=alt[:,perm]-cost[:,a]
        margin[:,a]=-np.inf
        for t in np.flatnonzero(margin.max(1)>=alt[:,perm[a]]-1e-12):
            new=ov.copy()
            new[a]=alt[t]
            _,pi=linear_sum_assignment(-new)
            if np.array_equal(pi,perm):continue
            changes+=1
            risk[a]=True
            g=u.copy()
            g[a]=x[t]
            residual=(g.T*val[pi])@g-hp
            delta[a,t]=np.vdot(residual,residual)-base
    return delta,changes,risk
def two_at(u,r,s,active,E,y,ey,mu,yy):
    iix=np.zeros(N,bool)
    iix[active]=True
    ii=np.flatnonzero(iix[I]|iix[Jj])
    n=len(u)
    e=E[np.ix_(ii,ii)]
    K=coef
    result=np.empty((n,len(ticks)))
    for beg in range(0,n,160):
        z=slice(beg,beg+160)
        # Exact d = pack(u' u'^T - u u^T) is a 4-vector Fourier expansion.
        a,b,c=u[z]-r[z],r[z],s[z]
        i,j=I[ii],Jj[ii]
        vec=np.empty((len(a),4,len(ii)))
        vec[:,0]=a[:,i]*b[:,j]+a[:,j]*b[:,i]
        vec[:,1]=a[:,i]*c[:,j]+a[:,j]*c[:,i]
        vec[:,2]=.5*(b[:,i]*b[:,j]-c[:,i]*c[:,j])
        vec[:,3]=.5*(b[:,i]*c[:,j]+c[:,i]*b[:,j])
        vec*=sc[ii]
        tmp=(vec.reshape(-1,len(ii))@e).reshape(vec.shape)
        quad=tmp@vec.swapaxes(1,2)
        del tmp
        drd=quad.reshape(-1,16)@(K[:,:,None]*K[:,None,:]).reshape(128,16).T
        ad=np.einsum('ijk,ik->ij',vec,y[z][:,ii])@K.T
        lin=np.einsum('ijk,ik->ij',vec,ey[z][:,ii])@K.T
        # ||d||^2 = 2(1-(1+mass*(cos-1))^2), stable at zero.
        t=np.sum(b*b,axis=1)[:,None]*cs
        dd=-2*t*(2+t)
        m=mu[z,None]
        result[z]=4*lin+2*m*drd+2*yy[z,None]*dd+2*ad*ad+4*m*ad*dd+(m*dd)**2
    return result
def sensitive():
    reopen()
    u=dec(q)
    P=projected(u[N:])
    Y=(w.swapaxes(1,2)@P.reshape(R,B,D)).reshape(R*C,D)
    del P
    E=Y.T@Y
    E-=target()
    two0=np.linalg.norm(E)*1000
    one=single_one(u,w,off)
    one0=np.linalg.norm(one[5])*1000
    log('packed errors',one0,two0)
    assert abs(two0-17.420036102453747)<1e-8 and abs(one0-15.892538652200784)<1e-8
    ref.pop('tei')
    y=(w@Y.reshape(R,C,D)).reshape(-1,D)
    ey=y@E
    yy=np.sum(y*y,axis=1)
    mu=np.sum(w*w,axis=2).ravel()
    del Y
    gc.collect()
    arr=np.lib.format.open_memmap('work/ticks.npy',mode='w+',dtype='float64',shape=(75,A,128))
    count=0
    risk=np.zeros((N,75),bool)
    for j,r,s,ix in mass_chart(u):
        arr[j,:N],extra,risk[:,j]=one_at(one,u[:N],r[:N],s[:N])
        count+=extra
        arr[j,N:]=two_at(u[N:],r[N:],s[N:],ix,E,y,ey,mu,yy)
        arr[j]*=1e6
        arr[j,:,0]=0
        if not j%5:log('exact ticks',j,'active',len(ix),'reassignments',count,peak())
    arr.flush()
    del arr,E,y,ey
    gc.collect()
    np.save('work/assignment.npy',risk)
    dump('work/sensitivity.json',dict(ticks=digest('work/ticks.npy'),reassignments=count,assignment_risk=int(risk.sum()),peak=peak(),packed_baseline_mHa=[one0,two0]))
if start in ('all','sense'):sensitive()


def indices(shape):return np.arange(np.prod(shape)).reshape(shape)
def caps(mask):
    return [int(v) for v in mask.reshape(A,15,-1).sum((0,2))]
def weights():
    a=read('work/base.json')[J.name]['metrics']
    return np.where(np.arange(A)<N,(19.5**2-(a['error_2']*1000)**2)/(19.5**2-(a['error_1']*1000)**2)*(A-N)/N,1.)
def mask_order(cost):
    # A stable sort preserves the prefix property even under exact ties.
    return np.argsort(cost.ravel(),kind='stable')
def mask_at(order,p):
    sel=np.zeros(len(order),bool)
    sel[order[:round(len(order)*p/100)]]=True
    return sel.reshape(A,-1,6)
def shifts(mask):
    return (mask.astype('u1')@(1<<np.arange(6,dtype='u1'))).astype('u1')
def gen_masks():
    a=np.load('work/ticks.npy',mmap_mode='r')
    assert read('work/sensitivity.json')['ticks']==digest('work/ticks.npy')
    bit=np.arange(6)
    d=np.arange(64)
    gray=d^(d>>1)
    fold=d^((d>>5)*31)
    # Gray and folded sign/magnitude are reversible linear coordinates.
    # Absolute magnitude of -32 does not fit in 5 bits.
    modes={'binary':d,'gray':gray,'fold':fold}
    out={}
    checks={}
    data={}
    for mode,codes in modes.items():
        tab=np.argsort(codes)[codes[:,None]^d]
        cost=np.empty((A,75,6))
        literal=np.empty_like(cost)
        single=np.empty_like(cost)
        expected=np.empty_like(cost)
        for j in range(75):
            z=q[:,j].astype(int)
            raw=canon(tab[z&63],gauge(z[:,None]))
            delta=a[j,np.arange(A)[:,None],(raw-z[:,None])&127]
            s=delta[:,1<<bit]
            single[:,j]=s
            literal[:,j]=a[j,np.arange(A)[:,None],((z[:,None]^(1<<bit))-z[:,None])&127]
            for t in range(6):
                cost[:,j,t]=delta[:,:2<<t].max(1)
                expected[:,j,t]=delta[:,:2<<t].mean(1)
            if mode=='binary':
                assert np.array_equal(literal[:,j,:5],s[:,:5])
                cost[:,j,5]=np.maximum(cost[:,j,5],literal[:,j,5])
        # A reassignment changes the eigenvalues on other rows. Guard the
        # whole word by its full orbit worst case if such a swap is possible.
        risk=np.load('work/assignment.npy')
        unguarded=cost.copy()
        cost[:N][risk]=np.maximum(cost[:N][risk],a[:,:N].max(2).T[risk,None])
        order=mask_order(cost*weights()[:,None,None])
        rec={}
        for p in (10,15,20,25,30,35,40,45,50,54,60,65,70):
            mask=mask_at(order,p)
            assert not (mask[:,:,1:]&~mask[:,:,:-1]).any()
            selected=mask.sum(-1)
            e=np.take_along_axis(np.concatenate((np.zeros((A,75,1)),expected),2),selected[:,:,None],axis=-1)[:,:,0]
            cut=float((cost*weights()[:,None,None])[mask].max())
            rec[p]=dict(counts=caps(mask),cutoff_mHa2=cut,isolated_expected_increase_mHa2=[e[:N].sum(),e[N:].sum()],
                    isolated_by_batch=e[N:].reshape(-1,15,5).sum((0,2)).tolist(),free_words=int((selected==6).sum()))
            if mode=='binary' and p in (30,45,54):
                assert np.max(literal[mask]*np.broadcast_to(weights()[:,None,None],literal.shape)[mask])<=cut+1e-14
                data['mask'+str(p)]=shifts(mask)
                # Largest symmetric, modular all-ticks interval per word.
                f=np.empty_like(q)
                for j in range(75):
                    v=np.maximum(a[j,:,1:65],a[j,:,127:63:-1])
                    f[:,j]=(np.maximum.accumulate(v*weights()[:,None],axis=1)<=cut).sum(1)
                data['tol'+str(p)]=f
                rec[p]['interval_counts_ge_1_2_4_8_16_32_64']=[int((f>=x).sum()) for x in (1,2,4,8,16,32,64)]
                rec[p]['sign_eligible_count']=int(mask[:,:,5].sum())
                rec[p]['symmetric_lowbit_fraction']=float(np.mean((f[:,:,None]>=(2<<bit)-1)))
                log(mode,p,rec[p]['counts'],rec[p]['isolated_expected_increase_mHa2'],rec[p]['isolated_by_batch'])
        if mode=='binary':
            data.update(single_literal=literal,single_sign_preserving=single,cost=cost,unguarded_cost=unguarded,assignment_risk=risk,order=order,
                minus_one=np.array(a[:,:,127].T),plus_one=np.array(a[:,:,1].T))
        out[mode]=rec
        log(mode,[(p,round(float(x['isolated_expected_increase_mHa2'][1]),3)) for p,x in rec.items()])
    np.savez_compressed('stiffness.npz',**data)
    dump('work/masks.json',dict(calibration=out,peak=peak(),digest=digest('stiffness.npz')))
if start in ('all','masks'):gen_masks()


def refit(z,nsweeps=3,pre=None):
    """Gauss-Seidel, each conditional PSD rank-C block solved by positive eigen truncation.
    Whiten row span, optimize in Frobenius coordinates, then rotate copies to
    minimize the distance to the incoming X. Keep the physical offsets fixed.
    """
    u=dec(z)[N:]
    M=target() if pre is None else pre
    G=(u@u.T)**2
    P=projected(u)
    whit=[]; Np=[]; curr=[]
    for r in range(R):
        sl=slice(r*B,(r+1)*B)
        a,b=la.eigh(G[sl,sl],check_finite=False)
        choose=a>max(a)*1e-12
        W=b[:,choose]/np.sqrt(a[choose])
        whit.append(W)
        v=W.T@P[sl]
        Np.append((v@M)@v.T)
        curr.append((b[:,choose]*np.sqrt(a[choose])).T@w[r])
    del P,M
    gp=[[whit[r].T@G[r*B:r*B+B,s*B:s*B+B]@whit[s] for s in range(R)] for r in range(R)]
    del G
    orig=[x.copy() for x in curr]
    trace=[]
    for sweep in range(nsweeps):
        gain=0.
        for r in range(R):
            Y=np.hstack([gp[r][s]@curr[s] for s in range(R) if s!=r])
            residual=Np[r]-Y@Y.T
            a,b=la.eigh(residual,check_finite=False,driver='evd')
            new=b[:,-C:]*np.sqrt(np.maximum(a[-C:],0))
            prev=curr[r]@curr[r].T
            gain+=np.sum((residual-prev)**2)-np.sum((residual-new@new.T)**2)
            curr[r]=new
        trace.append(float(gain*1e6))
        assert gain>=-1.e-10
    fit=np.empty_like(w)
    for r in range(R):
        a,b,c=la.svd(curr[r].T@orig[r],check_finite=False)
        fit[r]=whit[r]@(curr[r]@(a@c))
    return fit,trace
def measure(z,nsweeps=3):
    frozen=exact(z)
    ww,gain=refit(z,nsweeps)
    gc.collect()
    h=off+ww.sum(1)
    fitted=exact(z,ww,h-ww.sum(1))
    diff=1e6*(frozen['error_2']**2-fitted['error_2']**2)
    assert abs(diff-sum(gain))<2e-6*max(1.,abs(diff)),(diff,sum(gain))
    return dict(word_sha256=sha(z.tobytes()),frozen=frozen,refit=fitted,gain_mHa2=gain,
        W_sha256=sha(ww.tobytes()),H2_I_sha256=sha(h.tobytes()),peak=peak())
def four(m):
    return [round(1000*m[k][v],6) for k in ('frozen','refit') for v in ('error_1','error_2')]
def sl(k):return slice(None) if k=='all' else slice(5*k,5*k+5)
def fill(mask,k,seed):
    z=q.copy()
    V=q[:,sl(k)]
    rnd=np.random.default_rng(seed).integers(64,size=V.shape,dtype='u1')
    z[:,sl(k)]=canon((V^(mask[:,sl(k)]&rnd)),gauge(V))
    assert np.array_equal(gauge(z),gauge(q))
    return z
def draws(mode):
    reopen()
    archive=np.load('stiffness.npz')
    out={}
    for p in (30,45,54):
        mask=archive['mask'+str(p)]
        for k in (1,6,13,14,'all'):
            name=f'{p}_{k}'
            file=Path('work/draw_'+name+'.json')
            if file.exists() and mode=='resume':
                out[name]=read(file)
                continue
            row=[]
            for j in range(5):
                seed=4000000+p*10000+(k if k!='all' else 15)*100+j
                z=fill(mask,k,seed)
                info=measure(z)
                log(name,j,four(info),info['gain_mHa2'],peak())
                row.append(dict(seed=seed,changed_words=np.count_nonzero(z!=q),**info))
                if mode=='test':return
            out[name]=row
            dump(file,row)
            gc.collect()
    dump('work/draws.json',out)
if start in ('all','test','draws','resume'):draws(start)


import logical as cg
TARGETS=(1,6,11,13,14)
def packed_metric(z,M,ww=w,oo=off):
    v=dec(z)
    X=dm.reconstruct_x(v[N:].reshape(R,B,N),ww)
    X=np.tril(X)+np.tril(X,-1).swapaxes(2,3)
    e1=1000*dm.h1_thc_reconstruction_error(v[:N],ref['h1_thc'],S,beta,source.ELECTRONS,oo,X)
    Y=packed(X).reshape(R*C,D)
    E=Y.T@Y
    E-=M
    return [e1,1000*np.linalg.norm(E)]
def aware():
    with np.load('stiffness.npz') as z:cost=z['cost']*weights()[:,None,None]
    v=dec(q)
    # Conservative screening charge for two-body rows changing h1_prime:
    # square norm of the isolated target perturbation, before reassignment.
    z2=(np.einsum('rbc,rc->rb',w,off).ravel()**2)*1e6
    for j,r,_,_ in mass_chart(v):
        mass=np.sum(r[N:]*r[N:],1)
        for t in range(6):
            b=(2<<t)-1
            base=q[N:,j]&b
            step=np.maximum(base,b-base).astype(int) if t<5 else 32
            delta=mass*cs[step]
            dd=-2*delta*(2+delta)
            if t==5:dd=np.where(mass>=.5,2.,dd)
            cost[N:,j,t]+=.68*z2*dd
    cost[:N]=np.maximum(cost[:N],0)
    return cost
def screening():
    reopen()
    M=target()
    ref.pop('tei')
    with np.load('stiffness.npz') as z:cost=z['cost']*weights()[:,None,None]
    budget=aware()
    np.save('work/aware.npy',budget)
    rec={}
    for k in (1,6,11,13,14,'all'):
        order=mask_order(cost[:,sl(k)])
        memo={}
        def data(p,j,fit=False):
            key=(p,j)
            seed=400000+100*(15 if k=='all' else k)+j
            if key not in memo or (fit and 'refit' not in memo[key]):
                free=mask_at(order,p)
                mask=np.zeros_like(q)
                mask[:,sl(k)]=shifts(free)
                v=fill(mask,k,seed)
                if key not in memo:
                    memo[key]=dict(seed=seed,p=p,j=j,frozen=packed_metric(v,M),sha256=sha(v.tobytes()))
                if fit and 'refit' not in memo[key]:
                    ww,gain=refit(v,3,M)
                    m=packed_metric(v,M,ww,(off+ww.sum(1))-ww.sum(1))
                    assert abs(m[1]**2+sum(gain)-memo[key]['frozen'][1]**2)<1e-5
                    memo[key].update(refit=m)
            return memo[key]
        def ok(p,fit):
            for j in range(5):
                if data(p,j,fit)['refit' if fit else 'frozen'][1]>19.5:return False
            return True
        lo,hi=0,60
        while hi-lo>1:
            mid=(hi+lo)//2
            if ok(mid,False):lo=mid
            else:hi=mid
        p0=lo
        while ok(lo+1,True):lo+=1
        assert ok(lo,True)
        p1=lo
        # The threshold scan is a bracket, never a proof of monotonicity.
        rec[str(k)]=dict(frozen=p0,refit=p1,tests=list(memo.values()),width=len(order),peak=peak())
        dump('work/bracket_'+str(k)+'.json',rec[str(k)])
        log('e2 bracket',k,p0,p1,'five worst',max(data(p0,j)['frozen'][1] for j in range(5)),
            max(data(p1,j,True)['refit'][1] for j in range(5)),peak())
        gc.collect()
    dump('work/brackets.json',rec)
def confirm():
    reopen()
    checks={}
    with np.load('stiffness.npz') as z:cost=z['cost']*weights()[:,None,None]
    for k in (1,6,11,13,14,'all'):
        rec=read('work/bracket_'+str(k)+'.json')
        order=mask_order(cost[:,sl(k)])
        terms=[]
        for key in ('frozen','refit'):
            p=rec[key]
            tested=sorted((r for r in rec['tests'] if r['p']==p and key in r),key=lambda r:-r[key][1])
            assert len(tested)==5
            first_bad=next(r for r in rec['tests'] if r['p']==p+1 and key in r and r[key][1]>19.5)
            for r in tested+[first_bad]:
                mask=np.zeros_like(q)
                mask[:,sl(k)]=shifts(mask_at(order,r['p']))
                v=fill(mask,k,r['seed'])
                assert sha(v.tobytes())==r['sha256']
                if key=='refit':
                    ww,gain=refit(v)
                    gc.collect()
                    got=exact(v,ww,(off+ww.sum(1))-ww.sum(1))
                else:got=exact(v)
                e=[1000*got[t] for t in ('error_1','error_2')]
                assert np.allclose(e,r[key],atol=1e-8,rtol=0) and (e[1]<=19.5)==(r['p']==p)
                terms.append(dict(kind=key,seed=r['seed'],p=r['p'],nfree=int(mask_at(order,r['p']).sum()),metrics=got))
        checks[str(k)]=terms
        dump('work/confirm_'+str(k)+'.json',terms)
        log('confirmed',k,rec['frozen'],rec['refit'],peak())
    dump('work/confirmed.json',dict(data=checks,peak=peak()))
def test_logic():
    with np.load('stiffness.npz') as z:ms=z['mask45']
    for k in (1,14):
        x,y=cg.ends(q,k)
        f=cg.mat(ms[:,sl(k)]).astype(bool)
        d=cg.mat(x^y)
        log('diag',k,cg.mask_diagnostics(d,f))
        v,p=cg.pair16(x,y,f,40,5)
        log('pair',p['W'])
        plans=[(v,p)]
        z,p=cg.factor32(d,f)
        log('cp',p['curve'])
        plans.append((cg.asword(x,z),p))
        t=cg.cluster(d,f)
        log('classes',t['count'],len(t['clique']))
        z,p=cg.template32(d,f,t,256)
        plans.append((cg.asword(x,z),p))
        for v,p in plans:
            ops=cg.emit(x,v,k,p)
            report=cg.proof(ops,x,v)
            log(p['kind'],k,report['ccx'],report['Q'],report['errors'],len(ops))
if start=='logic':test_logic()
if start in ('all','brackets'):screening()
if start in ('all','confirm'):confirm()


def single_checks():
    reopen()
    ticks_on_disk=np.load('work/ticks.npy',mmap_mode='r')
    base=read('work/base.json')[J.name]['metrics']
    out=[]
    for a,j,delta in [(15,1,1),(32,13,-1),(0,0,32),(75,64,-32),(93,3,-1),(1472,74,1),(500,31,16),(256,1,-32),(421,5,96)]:
        v=q.copy()
        v[a,j]=(int(v[a,j])+delta)%128
        m=exact(v)
        key='error_1' if a<N else 'error_2'
        obs=1e6*(m[key]**2-base[key]**2)
        pred=float(ticks_on_disk[j,a,delta%128])
        assert abs(obs-pred)<1e-6*max(1.,abs(obs)),(a,j,obs,pred)
        out.append(dict(a=a,j=j,step=delta,dm_delta=obs,formula_delta=pred,metrics=m))
    dump('work/single_checks.json',dict(controls=out,peak=peak()))
    log('isolated checks',max(abs(r['formula_delta']-r['dm_delta']) for r in out))
if start in ('all','ticks'):single_checks()


def hard_mask(co,k,budget):
    cs=co[:,sl(k)].copy()
    # Charge a full-prefix bound per bit (overcounts lower prefixes).
    flat=cs.ravel()
    order=np.argsort(flat,kind='stable')
    low=np.searchsorted(np.cumsum(flat[order]),budget,side='right')
    m=np.zeros(len(order),bool)
    m[order[:low]]=True
    m=m.reshape(cs.shape)
    assert not (m[:,:,1:]&~m[:,:,:-1]).any()
    return m.reshape(A,-1)
def mask_bank(k,kind,co):
    if kind.startswith('safe'):
        return hard_mask(co,k,int(kind[4:]))
    with np.load('stiffness.npz') as ar:
        if kind.startswith('grid'):
            cost=ar['cost']*weights()[:,None,None]
            return mask_at(mask_order(cost[:,sl(k)]),int(kind[4:])).reshape(A,-1)
        return cg.mat(ar['mask'+kind][:,sl(k)]).astype(bool)
def costof(plan):
    return 92+plan['W'] if plan['kind']=='M16' else 66+len(plan['terms'])
def planinfo(plan):
    keep={k:v for k,v in plan.items() if k not in ('hi','lo','terms','pairs')}
    if 'terms' in plan:keep.update(R=len(plan['terms']))
    return dict(**keep,ccx=costof(plan))
def best16(x,y,f,fast=False):
    found=[]
    for seed,plant in [(40,0),(401,5),(402,8)] if not fast else [(401,5),(40,0)]:
        try:v,p=cg.pair16(x,y,f,seed,plant)
        except ValueError:continue
        found.append((v,p))
    assert found
    v,p=min(found,key=lambda z:z[1]['W'])
    p['trials']=[[r['seed'],r['plant'],r['prefix'],r['W']] for _,r in found]
    return v,p
def chemistry_pass(m):
    return m['error_1']<=.02 and m['error_2']<=.02 and m['Lambda']>49 and m['E_gap']>3.914898 and m['gap_in_domain']
def screen_candidates():
    reopen()
    M=target()
    ref.pop('tei')
    co=np.load('work/aware.npy')
    for k in TARGETS:
        file=Path('work/search_'+str(k)+'.json')
        if file.exists() and start=='searchmore':continue
        x,y=cg.ends(q,k)
        d=cg.mat(x^y)
        stats=[]
        for kind in ('30','45','54','safe130'):
            f=mask_bank(k,kind,co)
            row=dict(k=k,mask=kind,stars=int(f.sum()),diagnostics=cg.mask_diagnostics(d,f))
            obj=cg.cluster(d,f)
            labels=cg.cluster(cg.mat(y),f)
            row['templates']={key:{'greedy':t['count'],'clique':t['clique'],'sizes':t['merged_sizes']} for key,t in [('delta',obj),('y',labels)]}
            v,p=best16(x,y,f)
            opt=[(v,p)]
            alt,p=cg.factor32(d,f)
            opt.append((cg.asword(x,alt),p))
            temp=[]
            for K in (128,256,obj['count']):
                out,r=cg.template32(d,f,obj,K)
                temp.append((cg.asword(x,out),r))
            row['templates']['prices']=[planinfo(r) for _,r in temp]
            opt.append(min(temp,key=lambda t:costof(t[1])))
            row['trials']=[]
            for v,p in opt:
                assert not np.any(cg.mat(v^y)&~f)
                z=q.copy();z[:,sl(k)]=v
                met=packed_metric(z,M)
                info=dict(**planinfo(p),e1_e2_packed_mHa=met,sha=sha(z.tobytes()),changed_bits=int(cg.mat(v^y).sum()),
                          m=cg.mixed_rank(cg.mat(x^v)),changed_words=int((v!=y).sum()))
                np.save('work/candidate_%s_%s_%s.npy'%(k,kind,p['kind']),v)
                row['trials'].append(info)
            log('search',k,kind,'stars',int(f.sum()),'clique',len(obj['clique']),obj['count'],
                [(m['kind'],m['ccx'],[round(z,3) for z in m['e1_e2_packed_mHa']]) for m in row['trials']],peak())
            stats.append(row)
            dump('work/interim.json',stats)
        dump(file,stats)
if start in ('all','search','searchmore'):screen_candidates()


def native8(z,k,planes=None):
    # Existing read-only CPU library from #98. Its C++ source agrees
    # byte-for-byte with #100. Only symbolic #100 emitters are imported.
    folder=J.parents[2]
    src=T.parents[1]/'src'
    hashes={folder/'leader.dll':'012df4bae72af9da238867c80a722b0bbec9edd43eacc794011d6a0ee8471947',
        src/'leader.py':'ad9fbee4b8e71742a41a3a41721b07eafc70d128218fb99b0334b78a6255fb22',
        src/'cache89.py':'141bd76634cd39ea67cdb49c4fb63662e2d2e2403c2d15a14684609e0f38ae65',
        src/'gates77.py':'5f7847868e5570694656627d8d690808c902f44152457b509ac58476165b98fc'}
    assert digest(src/'leader.cpp')==digest(folder/'leader.cpp')=='bd803d38a46c66233f34efc52b9f4df7d75fa8f69fa65261248f52bc246b0d56'
    for f,h in hashes.items():assert digest(f)==h,f
    os.environ['ASTRA_NATIVE']=str(folder)
    if str(src) not in sys.path:sys.path.insert(1,str(src))
    import cache89
    G=cg.rowints(gauge(z[::8,:5]).T)
    for trial in range(2):
        try:
            ops,info=cache89.compile_leader_38(z,k,G,n_threads=1,verify=False,pairs_cached=planes,n_pref_lock=8 if k else 9,
                prefix_start=78 if k else 75,n_keep_anc_override=3 if k else 8,pool=30 if k else 23,
                cut=(max(0,min(19,len(planes[0])-78)) if planes else (19 if k else 14)),budget=180000,sched_seed=413+trial)
            break
        except (ValueError,AssertionError) as err:
            log('M8 bounded retry',k,trial,str(err))
    else:raise ValueError(('M8 miss',k))
    # Uniform gate alphabet. Z_IF(x) = CZ_IF(x,b) CZ_IF(x,!b).
    fixed=[]
    def zif(a,r):
        b=0 if a else 1
        fixed.extend([('CZ_IF',a,b,r),('X',b),('CZ_IF',a,b,r),('X',b)])
    for op in ops:
        if op[0]=='Z':zif(op[1],op[2])
        elif op[0]=='NEG':
            zif(0,op[1]);fixed.append(('X',0));zif(0,op[1]);fixed.append(('X',0))
        elif op[0]=='CZ':fixed.append(('CZ_IF',*op[1:]))
        else:fixed.append(op)
    return fixed,{**info,'sources':{str(f):h for f,h in hashes.items()}}
if start=='m8':
    for k in (1,0):
        ops,meta=native8(q,k)
        tested=cg.proof(ops,*cg.ends(q,k))
        log('native M8',k,meta['ccx'],tested['ccx'],tested['Q'],tested['errors'])


def weighted_search():
    reopen()
    M=target()
    ref.pop('tei')
    co=np.load('work/aware.npy')
    for k in TARGETS:
        x,y=cg.ends(q,k)
        attempts=[]
        for seed,plant in [(403,5),(414,5),(419,4),(40,0)]:
            try:solver=cg.weighted16(x,y,co[:,sl(k)],seed,plant)
            except ValueError:continue
            break
        else:raise ValueError('no weighted basis')
        def price(prefix):
            for row in attempts:
                if row['prefix']==prefix:return max(row['e1_e2_packed_mHa'])<=20
            v,plan=solver(prefix)
            z=q.copy();z[:,sl(k)]=v
            met=packed_metric(z,M)
            stats=planinfo(plan)
            inc=cg.mat(v^y)
            info=dict(**stats,e1_e2_packed_mHa=met,sha=sha(z.tobytes()),changed_bits=int(inc.sum()),
                 m=cg.mixed_rank(cg.mat(x^v)),changed_words=int((v!=y).sum()),
                 largest_edited_priority=float(np.max(inc.reshape(A,5,6)*co[:,sl(k)])))
            attempts.append(info)
            np.save(f'work/weighted_{k}_{prefix}.npy',v)
            return max(met)<=20
        for p in (78,108,128,178,205,225):price(p)
        lo=78;hi=min(a['prefix'] for a in attempts if max(a['e1_e2_packed_mHa'])<=20)
        lo=max([a['prefix'] for a in attempts if a['prefix']<hi]+[0])
        while hi-lo>1:
            mid=(lo+hi)//2
            if price(mid):hi=mid
            else:lo=mid
        for p in range(max(1,hi-3),min(226,hi+3)):price(p)
        log('adaptive',k,seed,plant,[(t['ccx'],[round(z,3) for z in t['e1_e2_packed_mHa']]) for t in attempts])
        dump(f'work/weighted_{k}.json',attempts)
if start in ('all','weighted'):weighted_search()


def record(label,k,x,y,ops,plan,declared=None):
    """Persist gate stream, read it back, then prove the stored bytes."""
    path=Path(f'work/gate_{label}.json.gz')
    data=dict(id=label,k=k,A=A,format='logical_v1',x_uint8_hex=x.tobytes().hex(),y_uint8_hex=y.tobytes().hex(),ops=ops)
    payload=json.dumps(data,default=lambda v:v.item(),separators=(',',':')).encode()
    path.write_bytes(gzip.compress(payload+b'\n',compresslevel=2,mtime=0))
    with gzip.open(path,'rb') as f:raw=f.read()
    rebuilt=json.loads(raw)
    assert raw==payload+b'\n' and np.array_equal(np.frombuffer(bytes.fromhex(rebuilt['x_uint8_hex']),dtype='u1').reshape(A,5),x)
    assert np.array_equal(np.frombuffer(bytes.fromhex(rebuilt['y_uint8_hex']),dtype='u1').reshape(A,5),y)
    info=cg.proof(rebuilt['ops'],x,y)
    if declared is not None:assert info['ccx']==declared,(info['ccx'],declared)
    return dict(id=label,k=k,plan=plan,x_sha=sha(x.tobytes()),y_sha=sha(y.tobytes()),trace_line_sha=sha(raw),**info)
def direct32(x,y,k):
    d=cg.mat(x^y)
    if not k:d=np.c_[d,gauge(y)]
    plan=dict(kind='M32',hi=[int(t)<<46 for t in d[-1]],lo=[0]*d.shape[1],terms=cg.cprank_slices(d))
    assert np.array_equal(cg.reconstruct(plan),d)
    return plan
def explicit_circuit(label,z,k,plan):
    x,y=cg.ends(z,k)
    if plan=='M8':
        ops,meta=native8(z,k)
        return record(label,k,x,y,ops,dict(kind='M8',metadata=meta),meta['ccx'])
    ops=cg.emit(x,y,k,plan)
    return record(label,k,x,y,ops,planinfo(plan),costof(plan))
def rebuild(k,kind,info,co):
    x,y=cg.ends(q,k)
    family=info['kind']
    if kind=='weighted':
        v,p=cg.weighted16(x,y,co[:,sl(k)],info['seed'],info['plant'])(info['prefix'])
    else:
        f=mask_bank(k,kind,co)
        if family=='M16':
            v,p=cg.pair16(x,y,f,info['seed'],info['plant'])
        elif family=='M32':
            d,p=cg.factor32(cg.mat(x^y),f)
            v=cg.asword(x,d)
        else:
            d=cg.mat(x^y)
            t=cg.cluster(d,f)
            delta,p=cg.template32(d,f,t,info['K'])
            v=cg.asword(x,delta)
        assert not np.any(cg.mat(v^y)&~f)
    z=q.copy();z[:,sl(k)]=v
    assert info['sha']==sha(z.tobytes()) and costof(p)==info['ccx']
    return z,p
def chemistry_record(z,key,mode):
    file=Path('work/chem_'+key+'.json')
    if mode=='resume_wins' and file.exists():
        r=read(file)
        if r['word_sha256']==sha(z.tobytes()):return r
    r=measure(z)
    r['passes']={name:chemistry_pass(r[name]) for name in ('frozen','refit')}
    dump(file,r)
    return r
def winners():
    reopen()
    co=np.load('work/aware.npy')
    for k in TARGETS:
        path=Path('work/win_'+str(k)+'.json')
        if start=='resume_wins' and path.exists():continue
        trials=[(t['mask'],i) for t in read(f'work/search_{k}.json') for i in t['trials']]
        grid=read(f'work/weighted_{k}.json')
        front=[(kind,i) for kind,i in trials+[('weighted',t) for t in grid] if max(i['e1_e2_packed_mHa'])<=20.0]
        selected={}
        for family in ('M16','M32','templates'):
            choices=sorted([(a,r) for a,r in front if r['kind']==family],key=lambda t:(t[1]['ccx'],max(t[1]['e1_e2_packed_mHa'])))
            assert choices
            for kind,r in choices[:3]:
                z,p=rebuild(k,kind,r,co)
                key=f'B{k}_{family}_{kind}_{r["ccx"]}'
                met=chemistry_record(z,key,start)
                assert np.allclose(four(met)[:2],r['e1_e2_packed_mHa'],rtol=0,atol=.000001)
                if not any(met['passes'].values()):continue
                trace=explicit_circuit(key,z,k,p)
                selected[family]=dict(mask=kind,info=r,trace=trace,chemistry=met)
                log('winner',key,trace['ccx'],trace['Q'],four(met),met['passes'])
                break
            assert family in selected,(k,family)
        # One attempted 170-CCX circuit per target, even on chemical failures.
        # Also recheck all sub-220 mask solutions, if any.
        rejects=[('weighted',next(t for t in grid if t['prefix']==78))]
        rejects.extend((a,t) for a,t in trials if t['ccx']<220 and max(t['e1_e2_packed_mHa'])>20)
        controls=[]
        for kind,r in rejects:
            z,p=rebuild(k,kind,r,co)
            key=f'B{k}_probe_{kind}_{r["ccx"]}'
            met=chemistry_record(z,key,start)
            trace=explicit_circuit(key,z,k,p)
            log('probe',key,trace['ccx'],trace['Q'],four(met),met['passes'])
            controls.append(dict(mask=kind,info=r,trace=trace,chemistry=met))
        dump(path,dict(k=k,selected=selected,controls=controls,peak=peak()))
        gc.collect()
if start in ('all','wins','resume_wins'):winners()


def couple():
    reopen()
    co=np.load('work/aware.npy')
    M=target()
    ref.pop('tei')
    for k in TARGETS[:-1]:
        out=Path(f'work/couple_{k}.json')
        if out.exists() and start=='continue_chain':continue
        row=read(f'work/win_{k}.json')['selected']['M16']
        z,p=rebuild(k,row['mask'],row['info'],co)
        nxt=k+1
        stats={}
        for name,src,free in [('original',q,np.zeros((A,30),bool)),('fixed',z,np.zeros((A,30),bool)),('absorbed',z,mask_bank(nxt,'safe130',co))]:
            x,y=cg.ends(src,nxt)
            if name=='absorbed':v,p=best16(x,y,free)
            else:v,p=cg.pair16(x,y,free,40)
            assert not np.any(cg.mat(v^y)&~free)
            modified=src.copy()
            modified[:,sl(nxt)]=v
            proof=explicit_circuit(f'after{k}_{name}',modified,nxt,p)
            stats[name]=dict(trace=proof,edited_words=int(np.count_nonzero(v^y)),
                pair_packed_mHa=packed_metric(modified,M),following_delta_changes=bool(nxt<14 and np.any(v^y)))
        assert stats['fixed']['trace']['x_sha']==row['trace']['y_sha']==stats['absorbed']['trace']['x_sha']
        dump(out,dict(k=k,initial_cost=row['trace']['ccx'],successor=stats,peak=peak()))
        log('coupling',k,[i['trace']['ccx'] for i in stats.values()],stats['absorbed']['pair_packed_mHa'])
        gc.collect()
def chains():
    reopen()
    co=np.load('work/aware.npy')
    stem=None
    for name,beg in [('three',12),('full',0)]:
        path=Path(f'work/chain_{name}.json')
        if path.exists() and start=='continue_chain':continue
        z=q.copy()
        local=co.copy()
        local[:,:5*beg]=1e90
        free=hard_mask(local,'all',105).reshape(A,15,30)
        records=[]
        for k in range(15):
            x,y=cg.ends(z,k)
            if k==0:
                if not beg:
                    # Complete the low payload in the CP class and keep
                    # the observed offset gauge. B0 also has to load the gauge.
                    d=cg.mat(y)
                    altered,pre=cg.factor32(d,free[:,0])
                    z[:,sl(0)]=canon(cg.bits30(altered),gauge(y))
                plan='M8'
            else:
                v,plan=cg.pair16(x,y,free[:,k],40)
                z[:,sl(k)]=v
            assert not np.any(cg.mat(z[:,sl(k)]^q[:,sl(k)])&~free[:,k])
            try:proof=explicit_circuit(f'{name}_B{k}',z,k,plan)
            except ValueError:
                assert k==0
                proof=explicit_circuit(f'{name}_B{k}',z,k,direct32(*cg.ends(z,k),k))
            if k>0:assert records[-1]['y_sha']==proof['x_sha']
            if k==0 and not beg:proof['completion']=planinfo(pre)
            records.append(proof)
        assert np.array_equal(gauge(q),gauge(z))
        np.save('work/'+name+'_words.npy',z)
        met=chemistry_record(z,name,start)
        ccx=sum(t['ccx'] for t in records)
        delta=1000*met['frozen']['error_2']
        result=dict(name=name,start=beg,stars=int(free.sum()),active_bits=int(free[:,beg:].size),ccx=ccx,
            changed_per_batch=[int(np.count_nonzero(q[:,sl(j)]!=z[:,sl(j)])) for j in range(15)],
            changed_bits=int(cg.mat(q^z).sum()),subset_ccx=sum(t['ccx'] for t in records[beg:]),
            chemistry=met,traces=records,peak=peak())
        dump(path,result)
        log('chain',name,ccx,result['subset_ccx'],four(met),met['passes'],peak())
        gc.collect()
if start in ('all','chain','continue_chain'):chains()
if start in ('all','couple','continue_chain'):couple()


def joint_boundary():
    reopen()
    M=target()
    ref.pop('tei')
    cost=np.load('stiffness.npz')['cost']*weights()[:,None,None]
    zeta=(w@off[:,:,None]).reshape(-1)
    results={}
    for k in (1,6,11,13,14,'all'):
        order=mask_order(cost[:,sl(k)])
        seeds=[400000+(k if k!='all' else 15)*100+j for j in range(5)]
        def gen(p,seed):
            mask=np.zeros_like(q);mask[:,sl(k)]=shifts(mask_at(order,p))
            return fill(mask,k,seed)
        def fastone(z):
            v=dec(z)
            hp=ref['h1_thc']-.5*source.ELECTRONS*S+beta*np.eye(N)-(v[N:].T*zeta)@v[N:]
            e,U=np.linalg.eigh(hp)
            _,perm=linear_sum_assignment(-np.abs(v[:N]@U))
            return float(1000*np.linalg.norm((v[:N].T*e[perm])@v[:N]-hp))
        lo=0;hi=read(f'work/bracket_{k}.json')['frozen']+1
        while hi>lo+1:
            mid=(lo+hi)//2
            if all(fastone(gen(mid,s))<=20 for s in seeds):lo=mid
            else:hi=mid
        samples=[]
        for s in seeds:
            z=gen(lo,s)
            m=packed_metric(z,M)
            assert abs(fastone(z)-m[0])<1e-8 and m[0]<=20 and m[1]<=19.5
            samples.append(m)
        fail=[fastone(gen(hi,s)) for s in seeds]
        assert max(fail)>20
        results[str(k)]=dict(p=lo,frozen_5=samples,at_next_e1=fail)
        log('joint frozen',k,lo,max(j[0] for j in samples),max(j[1] for j in samples),max(fail))
    dump('work/joint.json',dict(data=results,peak=peak()))
if start in ('all','joint'):joint_boundary()


if start=='extras':
    single_checks()
    joint_boundary()
    chains()


def traces(receipt):
    for win in receipt['leaders']:
        for entry in list(win['selected'].values())+win['controls']:yield entry['trace']
    for pair in receipt['couplings']:
        for item in pair['successor'].values():yield item['trace']
    for seq in receipt['chains']:yield from seq['traces']
    for item in receipt.get('m8_controls',[]):yield item['trace']
    yield from receipt['reprice']['traces']
    yield from receipt.get('fixtures',[])
def write_archive(receipt):
    entries=list(traces(receipt))
    assert len(set(t['id'] for t in entries))==len(entries)
    with gzip.GzipFile('circuits.jsonl.gz','wb',compresslevel=5,mtime=0) as out:
        for i in entries:
            with gzip.open('work/gate_'+i['id']+'.json.gz','rb') as fd:line=fd.read()
            assert sha(line)==i['trace_line_sha']
            out.write(line)
    receipt['archive']=dict(sha256=digest('circuits.jsonl.gz'),circuits=len(entries),max_Q=max(z['Q'] for z in entries),
        directed_checks=sum(t['transitions'] for t in entries),faults_rejected=sum(len(t['mutants']) for t in entries),
        Z_POW=sum(t['Z_POW'] for t in entries),gate_count=sum(sum(t['counts'].values()) for t in entries))
    return receipt
def independently_replay(r,repeat_faults=False):
    assert digest('circuits.jsonl.gz')==r['archive']['sha256']
    count=0
    with gzip.open('circuits.jsonl.gz','rb') as f:
        for info,line in zip(traces(r),f,strict=True):
            assert sha(line)==info['trace_line_sha']
            d=json.loads(line)
            assert d['id']==info['id'] and d['k']==info['k'] and d['A']==A
            x,y=[np.frombuffer(bytes.fromhex(d[key+'_uint8_hex']),dtype='u1').reshape(A,5) for key in ('x','y')]
            assert info['x_sha']==sha(x.tobytes()) and info['y_sha']==sha(y.tobytes())
            assert np.max(x)<128 and np.max(y)<128
            if repeat_faults:
                proof=cg.proof(d['ops'],x,y)
                assert proof['counts']==info['counts'] and proof['ccx']==info['ccx']
                assert json.loads(json.dumps(proof['mutants']))==info['mutants']
            # Independent per-direction wire simulation of all outcome coefficients.
            for u,v in [(x,y),(y,x)]:
                now=cg.public(u)+[0]*82
                dest=cg.public(v)+[0]*82
                phase={}
                for opcode,*p in d['ops']:
                    if opcode=='X':now[p[0]]^=(1<<A)-1
                    elif opcode=='CX':now[p[1]]^=now[p[0]]
                    elif opcode=='CCX':now[p[2]]^=now[p[1]]&now[p[0]]
                    elif opcode=='HMR':
                        assert p[0]>=46 and p[1] not in phase
                        phase[p[1]]=now[p[0]]
                        now[p[0]]=0
                    elif opcode=='CZ_IF':phase[p[2]]^=now[p[1]]&now[p[0]]
                    else:raise ValueError(opcode)
                assert now==dest and not any(phase.values())
            count+=1
            del d,line
    assert count==r['archive']['circuits']
    log('replayed compressed gate archive',count,'peak',peak())
def assemble():
    import jsonschema
    from publication import report,discovery
    rec=dict(id='D-CHEM-0040',status_tag='VERIFIED',inputs=inputs,
        base=read('work/base.json'),sensitivity=read('work/sensitivity.json'),tick_checks=read('work/single_checks.json'),
        masks=read('work/masks.json'),draws=read('work/draws.json'),brackets=read('work/brackets.json'),
        exact_boundary=read('work/confirmed.json'),joint_frozen=read('work/joint.json'),
        joint_raw=read('work/joint_official.json'),reprice=read('work/repriced.json'),fixtures=read('work/fixtures.json'),
        compilers={str(k):read(f'work/search_{k}.json') for k in TARGETS},
        adaptive={str(k):read(f'work/weighted_{k}.json') for k in TARGETS},
        leaders=[read(f'work/win_{k}.json') for k in TARGETS],couplings=[read(f'work/couple_{k}.json') for k in TARGETS[:-1]],
        chains=[read(f'work/chain_{k}.json') for k in ['three','full']],
        code={f:digest(f) for f in ('check.py','logical.py','publication.py','guard.py','limit.py')},
        limits=dict(working_set_bytes=620000000,ceiling_bytes=650000000,cores=1,native_threads=1,CUDA_VISIBLE_DEVICES='-1'),
        environment=dict(python=sys.version,numpy=np.__version__,scipy=sys.modules['scipy'].__version__,thread_caps={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS')}))
    rec['m8_controls']=read('work/m8_controls.json')
    if Path('work/refresh.json').exists():rec['assignment_regression']=read('work/refresh.json')
    assert all(len(group)==5 for group in rec['draws'].values()) and len(rec['draws'])==15
    assert len(rec['exact_boundary']['data'])==6 and all(len(g)==12 for g in rec['exact_boundary']['data'].values())
    assert digest('stiffness.npz')==rec['masks']['digest']
    assert all(not any(t['errors'].values()) and t['Q']<=128 and len(t['mutants'])>=6 for t in traces(rec))
    rec['best']={str(row['k']):{key:v['trace']['ccx'] for key,v in row['selected'].items()} for row in rec['leaders']}
    assert all(any(e['chemistry']['passes'].values()) for row in rec['leaders'] for e in row['selected'].values())
    rec['go']=any(e['trace']['ccx']<=170 and any(e['chemistry']['passes'].values())
        for row in rec['leaders'] for e in list(row['selected'].values())+row['controls'])
    rec['best_including_M8']={str(a['k']):min(*rec['best'][str(a['k'])].values(),a['trace']['ccx']) for a in rec['m8_controls']}
    rec['verdict']='GO' if rec['go'] else 'NO-GO'
    write_archive(rec)
    independently_replay(rec)
    def peaks(v):
        if isinstance(v,dict):
            if 'peak' in v:yield int(v['peak'])
            for child in v.values():yield from peaks(child)
        if isinstance(v,list):
            for child in v:yield from peaks(child)
    rec['peak_RSS_bytes']=max(peak(),*peaks(rec))
    assert rec['peak_RSS_bytes']<650000000
    item=discovery(rec)
    schema=read(SCHEMA)
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(item)
    dump('discovery.json',item)
    jsonschema.Draft202012Validator(schema).validate(read('discovery.json'))
    rec['schema_check']=dict(valid=True,schema=digest(SCHEMA),discovery=digest('discovery.json'))
    dump('receipt.json',rec)
    Path('REPORT.md').write_text(report(rec),'utf8')
    log('summary',rec['best'],rec['archive'],rec['peak_RSS_bytes'],rec['verdict'])
if start=='assemble':assemble()
if start=='replay':independently_replay(read('receipt.json'),True)


def additional8():
    reopen()
    M=target()
    co=np.load('work/aware.npy')
    res=[]
    for k in TARGETS:
        path=Path(f'work/light_{k}.json')
        if start=='more8' and path.exists():
            res.append(read(path))
            continue
        lead=read(f'work/win_{k}.json')['selected']['M16']
        x,y=cg.ends(q,k)
        variant=cg.weighted8(x,y,co[:,sl(k)])
        scans=[]
        def sample(n):
            v,pl=variant(n)
            z=q.copy();z[:,sl(k)]=v
            metrics=packed_metric(z,M)
            scans.append(dict(prefix=n,W=len(pl[0]),metrics=metrics))
            return max(metrics)<=20
        lo,hi=79,96
        while hi-lo>1:
            mid=(lo+hi)//2
            if sample(mid):hi=mid
            else:lo=mid
        log('M8 masked',k,scans)
        info=None
        if hi<96:
            v,pl=variant(hi)
            z=q.copy();z[:,sl(k)]=v
            try:
                ops,meta=native8(z,k,pl)
                met=chemistry_record(z,f'm8_{k}',start)
                if any(met['passes'].values()):
                    trace=record(f'alt8_B{k}',k,x,v,ops,dict(kind='M8',metadata=meta),meta['ccx'])
                    info=dict(k=k,source='weighted8',prefix=hi,chemistry=met,trace=trace,scan=scans,peak=peak())
            except ValueError as ex:log('M8 plane scheduling miss',str(ex))
        if info is None:
            # Price exactly the already verified M16 completion under a
            # second, denser split. Chemistry is bit-identical by construction.
            z,p=rebuild(k,lead['mask'],lead['info'],co)
            assert sha(z.tobytes())==lead['chemistry']['word_sha256']
            trace=explicit_circuit(f'alt8_B{k}',z,k,'M8')
            info=dict(k=k,source='M16 re-encoded',chemistry=lead['chemistry'],trace=trace,scan=scans,peak=peak())
        dump(path,info)
        log('alternative M8',k,info['source'],info['trace']['ccx'],four(info['chemistry']))
        res.append(info)
        gc.collect()
    dump('work/m8_controls.json',res)
if start in ('m8plus','more8','all'):additional8()


if start=='finaltests':
    couple()
    additional8()

if start=='scale':
    joint_boundary()
    chains()

def joint_official():
    reopen()
    j=read('work/joint.json')['data']['all']
    with np.load('stiffness.npz') as data:order=data['order']
    rec=[]
    for p in (j['p'],j['p']+1):
        for i in range(5):
            seed=401500+i
            v=fill(shifts(mask_at(order,p)),'all',seed)
            got=exact(v)
            expected=j['frozen_5'][i][0] if p==j['p'] else j['at_next_e1'][i]
            assert abs(1000*got['error_1']-expected)<1e-8
            rec.append(dict(p=p,seed=seed,metrics=got,sha=sha(v.tobytes()),peak=peak()))
    dump('work/joint_official.json',rec)
    log('joint confirmed',j['p'],peak())
def reprice():
    seq=read('work/chain_full.json')
    z=np.load('work/full_words.npy')
    assert seq['chemistry']['word_sha256']==sha(z.tobytes())
    traces8=[];miss=[]
    for k in range(1,15):
        cached=Path(f'work/repriced_{k}.json')
        if start=='moreprice' and cached.exists():entry=read(cached)
        else:
            try:entry=explicit_circuit(f'dense8_B{k}',z,k,'M8')
            except ValueError:
                miss.append(k);continue
            dump(cached,entry)
        assert entry['x_sha']==seq['traces'][k]['x_sha'] and entry['y_sha']==seq['traces'][k]['y_sha']
        traces8.append(entry)
        log('full M8',k,entry['ccx'],peak())
    costs=[i['ccx'] for i in seq['traces']]
    for item in traces8:costs[item['k']]=min(item['ccx'],costs[item['k']])
    dump('work/repriced.json',dict(traces=traces8,miss=miss,ccx=sum(costs),per_batch=costs,peak=peak()))
    log('repriced identical full words',sum(costs),miss)
if start in ('price','moreprice','all'):
    joint_official()
    reprice()



def fixture_proofs():
    # Keep the initial compiler smoke tests in the same archive as the
    # chemistry finalists. They are logical controls only.
    co=np.load('work/aware.npy')
    fixtures=[explicit_circuit('control98_B1',q,1,'M8')]
    for k in (1,14):
        x,y=cg.ends(q,k)
        f=mask_bank(k,'45',co)
        d=cg.mat(x^y)
        v,p=cg.pair16(x,y,f,40,5)
        options=[(v,p)]
        z,p=cg.factor32(d,f)
        options.append((cg.asword(x,z),p))
        z,p=cg.template32(d,f,cg.cluster(d,f),256)
        options.append((cg.asword(x,z),p))
        for v,p in options:
            q1=q.copy();q1[:,sl(k)]=v
            name=f'check_B{k}_{p["kind"]}'
            t=explicit_circuit(name,q1,k,p)
            log(name,t['ccx'],t['Q'])
            fixtures.append(t)
    dump('work/fixtures.json',fixtures)
if start in ('all','fixtures'):fixture_proofs()
if start=='all':assemble()

