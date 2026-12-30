# SPDX-License-Identifier: Apache-2.0
r"""Council 1, track C. Native Windows. Run via python -I -B ..\guard.py check.py."""
import os, sys, json, hashlib, time, gc, math, itertools
from pathlib import Path
from collections import Counter
import psutil
assert sys.dont_write_bytecode and sys.flags.isolated and os.environ['CUDA_VISIBLE_DEVICES'] in ('','-1')
assert len(psutil.Process().cpu_affinity()) == 1
assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'))
# Keep even the file-backed working set below the guard's RSS ceiling.
import ctypes as C
from ctypes import wintypes as W
cap=C.WinDLL('kernel32',use_last_error=True).SetProcessWorkingSetSizeEx
cap.argtypes=[W.HANDLE,C.c_size_t,C.c_size_t,W.DWORD]
cap.restype=W.BOOL
if not cap(W.HANDLE(-1),1<<20,790_000_000,4):
    raise C.WinError(C.get_last_error())
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent
S=HERE.parents[2]
assert HERE.name=='astra_compiler' and HERE==Path.cwd() and S.name=='sota_strike'
V=S.parent/'data/official/verifiers'
sys.path.insert(0,str(V))
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref, costs_prepare as cp
A=1473
ADDR=np.arange(A)
cold=S/'chem_astra_v6apex_rtx5050_allgreen'
live=S/'chem_astra_v7apex_rtx5050_allgreen'
best=S/'chem_astra86_certify_f10_274m_allgreen/release'
omega=S/'chem_astra85_omega_coupled_cotrain'
cache=HERE.parent/'chair/femoco_ref_cache.npz'
paths={'78_42':cold/'submission_base_11_127_42.npz','78_37':cold/'submission_base_11_127_37.npz',
       '83':live/'submission_11_127_37_f08_sweep8.npz','83m20':live/'submission_11_127_37_f06_fitA.npz','86':best/'submission.npz',
       '85_149':omega/'tables/T_42_1_22_6.npz','85_183':omega/'tables/V9_42_2_16_12.npz'}
def sha(b):
    return hashlib.sha256(b).hexdigest()
def digest(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def indices(u):
    while u:
        l=u & -u
        yield l.bit_length()-1
        u ^= l

def add(D,x,v):
    while x:
        k=x.bit_length()-1
        if k not in D:
            D[k]=x,v
            return
        y,w=D[k]
        x ^= y
        v ^= w
    return v

def solve(D,x):
    val=0
    while x:
        t,v=D[x.bit_length()-1]
        x ^= t
        val ^= v
    return val

def basis(cols):
    D={}
    for i,c in enumerate(cols): add(D,int(c),1<<i)
    return D

def ker(cols):
    D={}
    for i,c in enumerate(cols):
        v=add(D,int(c),1<<i)
        if v is not None: yield v

def pack(x):
    return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')

def bits(X,n):
    return [pack((X>>i)&1) for i in range(n)]

def z30(W):
    return ((W&63)@(1<<np.arange(0,30,6))).astype(np.int64)

def mob(X):
    x=X.copy()
    i=1
    while i<x.shape[1]:
        t=x.reshape(len(x),-1,2*i)
        t[:,:,i:] ^= t[:,:,:i]
        i*=2
    return x

def expand(Y):
    F=list(basis(Y.ravel()).values())
    N=[t for t,_ in F]
    D=basis(N)
    return np.array([solve(D,int(x)) for x in Y.ravel()],np.int64).reshape(Y.shape), N


def combos(cols,mask):
    v=0
    for i in indices(int(mask)): v ^= int(cols[i])
    return v

def data(name):
    with np.load(paths[name],allow_pickle=False) as t:
        # Like verify.load_inputs, use the fixed reference shifts, never the
        # optimizer's fields. Record equality with the fields for provenance.
        rec.setdefault('stored_shift_equal',{})[name]={k:bool(np.array_equal(t[k],fixed[k])) for k in ('H1_I','Hsym_lower')}
        result=t['angle_words'].astype(np.int64),t['tree_edges'],t['W'].astype(float),t['H2_I'].astype(float)
    if name in ('83','83m20'):
        # The mutable v7 alias advanced during this council. Recreate the
        # exact originally observed physical words from the dated f08 table.
        pin='e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99'
        if name=='83m20':pin='dacf6aecf41cdf13676e157733e657d9ab17218a6395541269e4e2eabb8bbea3'
        q,e,w,I=result
        if sha(q.astype('u1').tobytes())!=pin:
            gs=json.loads(paths['83'].with_suffix('.widths.json').read_text())['G16']
            signs=np.zeros((A,76),np.int64)
            post=q.copy()
            for k in reversed(range(75)):
                i,j=e[k]
                gauge=np.array([(int(gs[k%5])>>(a//16))&1 for a in range(A)])
                v=np.where(signs[:,i]^signs[:,j],-q[:,k],q[:,k])&127
                top=(v>>6)^((v>>5)&1)^gauge
                post[:,k]=v^(top<<6)
                signs[:,i]^=top
            U=dm.reconstruct_u_vectors(q/64.,e)
            V=dm.reconstruct_u_vectors(post/64.,e)
            deviation=np.max(np.abs(U-(1-2*signs[:,0:1])*V))
            rec[name+'_sign_error']=float(deviation)
            assert deviation<1e-13
            q=post
        assert sha(q.astype('u1').tobytes())==pin
        rec[name+'_words_sha256']=pin
        result=q,e,w,I
    return result

def unpack_cache():
    with np.load(cache,allow_pickle=False) as t:
        assert str(t['fcidump_sha256'])==ref.FCIDUMP_SHA256
        for k in ('H1_I','Hsym_lower'): assert np.array_equal(t[k],fixed[k])
        i,j,g=t['tril_i'],t['tril_j'],t['w_pair']
        idx=np.empty((76,76),np.int64)
        idx[i,j]=idx[j,i]=np.arange(len(i))
        m=t['M_packed']
        for k in range(len(i)):
            m[k]/=g[k]*g
        import tempfile, mmap
        global _file,_mapped
        _file=tempfile.TemporaryFile(dir=HERE)
        for k in range(76):
            _file.write(m[idx[k,:,None,None],idx[None,:,:]].tobytes())
        _file.flush()
        _mapped=mmap.mmap(_file.fileno(),0,access=mmap.ACCESS_READ)
        eri=np.ndarray((76,76,76,76),float,buffer=_mapped)

        assert np.allclose(t['oei']-.5*np.einsum('prrq->pq',eri),t['h1_thc'],atol=2e-13,rtol=0)
        return dict(tei=eri,oei=t['oei'],ecore=float(t['ecore']),electrons=int(t['electrons']),orbitals=76),t['S'],float(t['beta_1']),float(t['energy_upper'])

def price(T):
    q,e,w,I=T
    assert q.shape==(A,75) and w.shape[:2]==(11,127)
    a=dm.evaluate_dfthc_angle_words(q,w,I-w.sum(1),SS,beta,raw,brot=7,tree_edges=e,energy_upper=upper)
    a['passed']=bool(max(a['error_1'],a['error_2'])<=.020 and a['Lambda']>49 and
                     3.914898<a['E_gap']<2*a['Lambda'] and a['gap_in_domain'] and np.isfinite(a['lambda_eff']))
    a['method']='evaluate_dfthc_angle_words'
    return a

def stiffness(T):
    q,e,w,I=T
    u=dm.reconstruct_u_vectors(q/64.,e)
    X=dm.reconstruct_x(u[76:].reshape(11,127,76),w)
    O=I-w.sum(1)
    h=dm.build_h1_prime(raw['oei']-.5*np.einsum('prrq->pq',raw['tei']),SS,beta,113,O,X)
    ev,V=np.linalg.eigh(h)
    _,p=linear_sum_assignment(-np.abs(u[:76]@V))
    weights=np.empty(A)
    weights[:76]=2*ev[p]**2
    for r in range(11):
        t=w[r]@X[r].reshape(len(X[r]),-1)
        weights[76+r*127:203+r*127]=4*(t*t).sum(1)+2*(w[r]@O[r])**2
    U=np.zeros_like(u)
    U[:,0]=1
    H=np.zeros_like(q,float)
    for k,(i,j) in enumerate(e):
        H[:,k]=U[:,i]**2*weights
        U[:,j]=U[:,i]*np.sin(q[:,k]*(np.pi/64))
        U[:,i]*=np.cos(q[:,k]*(np.pi/64))
    assert np.max(np.abs(U-u))<1e-13
    return H

def unpack30(v):
    x=v[...,None]>>np.arange(0,30,6)&63
    return x^((x&32)<<1)

def ranks(delta):
    C=mob(delta[:-1].reshape(-1,16))[:,1:]
    C ^= C[:1].copy()
    return len(basis(C.flat)),len(basis([pack(((v[:,None]>>np.arange(30))&1).ravel()) for v in C.T]))

def parity(x):
    for k in (32,16,8,4,2,1): x=x^(x>>k)
    return x&1


def compact(T):
    # Isometric packed Gram. Use only after checking against unmodified
    # evaluate_dfthc_angle_words on the reference and the lifted table.
    q,e,w,I=T
    assert q.shape==(A,75) and 0<=q.min() and q.max()<=127
    O=I-w.sum(1)
    u=dm.reconstruct_u_vectors(q/64.,e)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    X=dm.reconstruct_x(u[76:].reshape(11,127,76),w)
    X=np.tril(X)+np.swapaxes(np.tril(X,k=-1),-1,-2)
    i,j,g,h1,M=packed
    a=dm.h1_thc_reconstruction_error(u[:76],h1,SS,beta,113,O,X)
    val=np.linalg.eigvalsh(dm.build_h1_prime(h1,SS,beta,113,O,X))
    h=float(np.abs(val).sum())
    lam=h+dm.lambda_h2(w,O)
    es=float(raw['ecore']-113*beta-(h-val.sum())-.5*np.sum(O**2))
    gap=upper-es
    le=math.sqrt(max(0.,gap*(2*lam-gap)))
    F=X[:,:,i,j].reshape(-1,len(i))*g
    gram=F.T@F
    gram-=M
    b=float(np.linalg.norm(gram))
    return dict(error_1=a,error_2=b,Lambda=lam,E_SOS=es,E_gap=gap,lambda_eff=le,gap_in_domain=0<gap<2*lam,
                passed=bool(max(a,b)<=.02 and lam>49 and 3.914898<gap<2*lam),method='packed Gram and official dm kernels')

def matched(T,full,key):
    p=compact(T)
    delta={k:float(abs(p[k]-full[k])) for k in ('error_1','error_2','Lambda','E_gap','lambda_eff')}
    rec.setdefault('packed_crosscheck',{})[key]=delta
    assert max(delta.values())<2e-10 and full['passed']==p['passed']

def loadpacked():
    with np.load(cache,allow_pickle=False) as t:return tuple(t[k] for k in ('tril_i','tril_j','w_pair','h1_thc','M_shifted'))


def solve_rare(rows,forced,order):
    # duals select exactly one output coordinate in two independent bases
    D={}
    for c in forced: assert add(D,c,1) is None
    for i in order:
        add(D,rows[int(i)],0)
        if len(D)==45:break
    z=0
    for k in sorted(D):
        x,b=D[k]
        z|=(b^((x&z).bit_count()&1))<<k
    assert all((z&x).bit_count()&1 for x in forced)
    return z

def seventh(T,fixed13=False):
    q,e,w,I=T
    H=stiffness(T)[:,-10:].reshape(A,2,5)
    X=q[:,-10:].reshape(A,2,5)
    D=z30(X[:,0]^X[:,1])
    coeff=mob(D[:-1].reshape(-1,16))
    coords,N=expand(coeff[:,[1,2,3,4,8,12]])
    assert len(N)==22 and ranks(D)==(22,6)
    d=basis(N)
    cheap=[]
    for r in (1,2,3,4):
        for positions in itertools.combinations([j for j in range(30) if j%6<=3],r):
            n=sum(1<<j for j in positions)
            try: u=solve(d,n)
            except KeyError:continue
            cheap.append((n,u))
    assert cheap
    lows=np.arange(16)
    rng=np.random.default_rng(12871)
    records=[]
    for n,u in cheap:
        flip=unpack30(np.array(n))
        cost=4*np.sin((X-(X^flip))*(np.pi/128))**2*H
        bills=(cost[:,1] if fixed13 else cost.min(1)).sum(1)
        for i,j in itertools.product((0,1,2),(3,4,5)):
            # l_A,l_B may be any nonconstant affine binary selector per side.
            # The changed feature has complementary factor equal to that selector.
            for a,b in itertools.product([1,2,3],[4,8,12]):
                # i,j here index a, b, ab or their right-side counterparts;
                # a product with its own single literal is phase-correctable.
                if i<2 and a&(1<<i) or j<5 and b&(4<<(j-3)):continue
                controls=coords[:,i]^(coords[:,j]<<22)
                rows=[int(c)|(1<<44) for c in controls]
                for sa,sb in itertools.product([0,1],repeat=2):
                    pattern=(parity(lows&a)^sa)&(parity(lows&b)^sb)
                    bill=bills[:-1].reshape(-1,16)@pattern
                    for trial in range(3):
                        order=np.argsort(-(bill if not trial else bill*rng.uniform(.15,1.3,92)))
                        sol=solve_rare(rows,[u,u<<22],order)
                        f=parity(controls&(sol&((1<<44)-1)))^(sol>>44)
                        if not np.any(f) or np.all(f):continue
                        val=float(bill@f)
                        records.append((val,n,u,i,j,a,b,sa,sb,sol,pack(f),pack(pattern)))
    val,n,u,i,j,a,b,sa,sb,sol,f,pat=min(records)
    f=[(f>>k)&1 for k in range(92)]
    pat=[(pat>>k)&1 for k in range(16)]
    flip=unpack30(np.array(n))
    toggle=np.r_[np.outer(f,pat).ravel(),0]
    cost=4*np.sin((X-(X^flip))*(np.pi/128))**2*H
    take=np.ones((A,5),int) if fixed13 else cost.argmin(1)
    Z=X.copy()
    Z[ADDR[:,None],take,np.arange(5)] ^= toggle[:,None]*flip
    out=q.copy()
    out[:,-10:]=Z.reshape(A,10)
    assert ranks(z30(Z[:,0]^Z[:,1]))==(22,7)
    spec=dict(mask=n,v=u,left=i,right=j,selA=a,selB=b,invA=sa,invB=sb,dualA=sol&((1<<22)-1),
              dualB=(sol>>22)&((1<<22)-1),constant=sol>>44,high_support=sum(f),rows=int(toggle.sum()),
              hproxy=val,candidates=len(records),angles_changed=int((out!=q).sum()),cheap_masks=len(cheap))
    return (out,e,w,I),spec


# Each gate is an affine transvection (possibly a product of two forms)
# or an HMR followed by conditional phases. Bit 128 is the affine constant.
ONE=1<<128
PUBLIC=(1<<46)-1
WM=[1<<(11+7*j+b) for j in range(5) for b in range(7)]
P=[WM[7*j+b] for j in range(5) for b in range(6)]
G=[WM[7*j+6] for j in range(5)]
def wire(x): return 1<<int(x)

def public(x):
    return bits(ADDR,11)+[p for j in range(5) for p in bits(x[:,j],7)]

def replay(ops,x,y,Q):
    # All forward and reverse inputs at once. No HMR affects data or another
    # measurement. A phase polynomial has one independent coefficient per HMR.
    allbits=(1<<(2*A))-1
    def duo(a,b):return [i|(j<<A) for i,j in zip(public(a),public(b))]
    inbits=duo(x,y)
    expected=duo(y,x)
    q=inbits+[0]*(128-46)+[allbits]
    phi=[]
    def form(m):
        r=0
        while m:
            l=m&-m
            r^=q[l.bit_length()-1]
            m-=l
        return r
    def prod(ms):
        z=allbits
        for m in ms: z &= form(m)
        return z
    for op,t,ls in ops:
        if op=='H':
            j=t.bit_length()-1
            phi.append(q[j])
            q[j]=0
        elif op=='Z':
            phi[t]^=prod(ls)
        else:
            assert op=='T'
            z=prod(ls)
            while t:
                l=t&-t
                q[l.bit_length()-1]^=z
                t-=l
    return (any(phi),q[:11]!=inbits[:11],q[11:46]!=expected[11:],any(q[46:Q]))

class Circuit:
    def __init__(self):
        self.ops=[]
        self.free=list(range(127,45,-1))
        self.peak=46
        self.nh=0
        self.tag='basis'
        self.cost=Counter()
    def alloc(self):
        k=self.free.pop()
        self.peak=max(self.peak,k+1)
        return wire(k)
    def T(self,t,*p):
        if not t or 0 in p:return
        t=int(t)
        p=tuple(map(int,p))
        # Constants, square and complementary controls lower to X/CX or I.
        p=tuple(dict.fromkeys(v for v in p if v!=ONE))
        if len(p)==2 and p[0]^p[1]==ONE:return
        assert t<ONE and len(p)<=2 and all(v<2*ONE and (t&v).bit_count()%2==0 for v in p)
        if len(p)==2:self.cost[self.tag]+=1
        self.ops.append(('T',t,p))
    def put(self,a,b):
        t=self.alloc()
        self.T(t,a,b)
        return t
    def measure(self,t,*terms):
        assert t>=1<<46 and t.bit_count()==1
        self.ops.append(('H',t,()))
        for term in terms:
            if not term or 0 in term:continue
            assert len(term)<=3 and all(not (v&t) for v in term)
            if len(term)==3:
                assert len(basis([v&(ONE-1) for v in term]))==3
            self.ops.append(('Z',self.nh,tuple(map(int,term))))
        self.nh+=1
        self.free.append(t.bit_length()-1)
        self.free.sort(reverse=True)
    def gauge(self):
        for j,g in enumerate(G):self.T(g,P[6*j+5])
    def test(self,x,y):
        assert len(set(self.free))==len(self.free)==82 and self.peak<=128
        ops=self.ops
        assert not any(replay(ops,x,y,self.peak))
        ccx=sum(1 for o,t,p in ops if o=='T' and len(p)==2)
        assert ccx==sum(self.cost.values())
        cz3=sum(1 for o,t,p in ops if o=='Z' and len(p)==3)
        # Actual independent replays of each corruption. Include the last legal
        # address by using an explicit 11-bit conjunction as a simulator fault.
        faults={'word':(ops+[('T',WM[0],())],2),'selection':(ops+[('T',1,())],1),
                'scratch':(ops+[('T',1<<46,())],3),
                'tail':(ops+[('T',WM[-1],tuple((1<<j)^(0 if (A-1)>>j&1 else ONE) for j in range(11)))],2)}
        good=[]
        for name,(bad,k) in faults.items():
            assert replay(bad,x,y,self.peak)[k]
            good.append(name)
        for name,kind in [('lost_phase','Z'),('lost_CCX','T')]:
            for i,(o,t,p) in enumerate(ops):
                if o!=kind or (o=='T' and len(p)!=2):continue
                fail=replay(ops[:i]+ops[i+1:],x,y,self.peak)
                if (fail[0] if o=='Z' else any(fail)):
                    good.append(name)
                    break
            assert good[-1]==name
        return dict(Q=self.peak,ccx=ccx,ccz_if=cz3,mean=ccx+cz3/2,static=ccx+cz3,hmr=self.nh,
                    phase_coefficients_checked=2*A*self.nh,ops=len(ops),by_kind=dict(self.cost),
                    trace_sha256=sha(repr(ops).encode()),mutations_rejected=good,
                    directed_addresses=2*A,angle_pair_sha256=sha(np.hstack((x,y)).astype('u1').tobytes()),Z_POW=0)

def full(c,L,size,extras=(),kind='high'):
    # Build a triangular product extension on all or a prefix of public inputs.
    one=(1<<size)-1
    D={}
    B={0:(one,ONE)}
    gave=[]
    add(D,one,ONE)
    for i,m in enumerate(L):
        b=pack((np.arange(size)>>i)&1)
        add(D,b,m)
        B[1<<i]=(b,m)
    for b,m in extras: add(D,int(b)&one,m)
    c.tag=kind
    for mask in sorted(range(1,1<<len(L)),key=int.bit_count):
        if len(D)==size:break
        if mask.bit_count()<2:continue
        i=mask&-mask
        x,a=B[mask^i]
        y,b=B[i]
        z=x&y
        try: v=solve(D,z)
        except KeyError:
            v=c.put(a,b)
            gave.append((v,a,b))
            add(D,z,v)
        B[mask]=(z,v)
    assert len(D)==size
    return D,gave

def close(c,stack,early=False):
    if early:
        # Last product whose parent can be freed first. All subsequent
        # dependents are already gone at this point.
        for j in range(len(stack)-1,0,-1):
            t,a,b=stack[j]
            i=j-1
            p,d,e=stack[i]
            if p==a and len(basis([d,e,b]))==3:
                close(c,stack[j+1:])
                c.measure(p,(d,e))
                c.measure(t,(d,e,b))
                close(c,stack[:i])
                return
        raise AssertionError('no early eviction')
    for t,a,b in reversed(stack): c.measure(t,(a,b))


def tri(spec,coords,N,side):
    # Three planes span all six columns on two output directions, with no
    # product between the two low alphabets. Logical dimensions 3+3, not 4+2.
    off=3*side
    r=spec['dualB' if side else 'dualA']
    n=spec['v']
    i=spec['right' if side else 'left']-off
    b=spec['selB' if side else 'selA']>>(2*side)
    I=1<<i
    assert (r&n).bit_count()%2==1 and not (I&b)
    V=[n]+list(ker([r>>k&1 for k in range(22)]))
    assert len(basis(V))==22
    k=next(k for k in (1,2,4) if not k&I and not k&b or (b==3 and k==1))
    planes=[]
    for t,u in zip(V[::2],V[1::2]):
        planes.extend([(t,I,b),(u,I,k),(u^t,b,k)])
    def col(v,p):return combos([v,v<<22,v<<44],p)
    D=basis([col(v,p) for v,a,d in planes for p in (a,d)])
    assert len(D)==66
    C=[solve(D,int(x)|(int(y)<<22)|(int(z)<<44)) for x,y,z in coords[:,off:off+3]]
    # Coefficient in the changed slot is exactly the chosen dual.
    assert all((c&1)==((int(v)&r).bit_count()&1) for c,v in zip(C,coords[:,off+i]))
    out=[]
    for j,(v,a,d) in enumerate(planes):
        f=pack([(c>>(2*j))&1 for c in C])
        g=pack([(c>>(2*j+1))&1 for c in C])
        left=combos([1<<(m<<(2*side)) for m in [1,2,3]],a)
        right=combos([1<<(m<<(2*side)) for m in [1,2,3]],d)
        # 16 denotes the extra affine-product selector. A,B are applied
        # on different output bases but the affected direction is shared.
        if j==0 and spec['lift']: left ^=1<<16
        out.append((combos(N,v),left,right,f,g))
    return out

def planes5(U,N,group,seed,protect=0):
    # Find a codimension-10 extension of the real mixed row space. Intersect
    # its annihilator with the 155 low planes. Each usable fanout gives
    # two columns. Use the first three low directions early in the last group.
    rng=np.random.default_rng(seed)
    m=len(N)
    rows=[sum(int(x)<<(m*i) for i,x in enumerate(row)) for row in U[:,group]]
    annih=list(ker([pack([(x>>i)&1 for x in rows]) for i in range(5*m)]))
    deficit={20:8,22:10,24:10 if protect else 12,30:12 if protect else 14}[m]
    assert m in (20,22,24,30) and len(annih)>=deficit
    planes=[(i,j) for i in range(1,32) for j in range(i+1,32) if j<(i^j)]
    assert len(planes)==155
    for attempt in range(96):
        tests=[]
        while len(tests)<deficit:
            test=combos(annih,rng.integers(1<<len(annih)))
            if len(basis(tests+[test]))>len(tests): tests.append(test)
        checks=[[combos([(t>>(m*i))&((1<<m)-1) for i in range(5)],a) for t in tests] for a in range(32)]
        eligible=[]
        for a,b in planes:
            eq=checks[a]+checks[b]
            sols=list(ker([pack([(t>>i)&1 for t in eq]) for i in range(m)]))
            for s in range(1,min(1<<len(sols),64)):
                v=combos(sols,s)
                w=[v<<(m*i) for i in range(5)]
                eligible.append((a,b,v,combos(w,a),combos(w,b)))
        if protect and sum(b<8 for a,b,*_ in eligible)<protect:continue
        for trial in range(12):
            rng.shuffle(eligible)
            if protect:eligible.sort(key=lambda t:t[1]>=8)
            D={}
            sel=[]
            for a,b,v,x,y in eligible:
                D2=D.copy()
                l=2*len(sel)
                if add(D2,x,1<<l) is None and add(D2,y,2<<l) is None:
                    D=D2
                    sel.append((a,b,v))
                    if len(D)==5*m-deficit: break
            if len(D)!=5*m-deficit or (protect and sel[protect-1][1]>=8):continue
            encoding=[solve(D,r) for r in rows]
            masks=[1<<i for i in group]
            out=[]
            for j,(a,b,v) in enumerate(sel):
                f,g=(pack([(x>>(2*j+k))&1 for x in encoding]) for k in range(2))
                out.append((combos(N,v),combos(masks,a),combos(masks,b),f,g))
            return out
    raise AssertionError('no plane basis')


def mixed_high(c,g):
    # Split h inside the high workspace into 3+4 bits. On an eight-row
    # sign chart the public checks are u(h) + l3*v(h). Materialize the five
    # v by rank-one products first. Fill the basis modulo the five u.
    gs=g[::8]
    assert np.array_equal(g,gs[ADDR//8])
    u=gs[::2]
    v=np.zeros_like(u)
    v[:-1]=u[:-1]^gs[1::2]
    H={ONE:(1<<93)-1}
    H.update({wire(k+4):pack((np.arange(93)>>k)&1) for k in range(7)})
    U,S=full(c,[wire(i) for i in range(4,7)],8)
    V,T=full(c,[wire(i) for i in range(7,11)],12)
    ext=S+T
    for t,a,b in ext:H[t]=val(H,a)&val(H,b)
    mask=(1<<92)-1
    D={}
    for t,z in H.items():add(D,z&mask,t)
    def join(a,b):
        z=val(H,a)&val(H,b)
        try: solve(D,z&mask)
        except KeyError:
            t=c.put(a,b)
            add(D,z&mask,t)
            H[t]=z
            ext.append((t,a,b))
    # h=92 is the singleton with l3=0. The assignment there is free.
    for i in range(5):
        vt=np.pad(v[:,i],(0,3)).reshape(12,8)
        for k in range(1,8):
            join(solve(U,1<<k),solve(V,pack(vt[:,k]^vt[:,0])))
    masks=[solve(D,pack(v[:-1,i])) for i in range(5)]
    def switch(dropped=0):
        c.tag='gauge'
        for w,m in zip(G,masks):c.T(w,8,m&~dropped)
    switch()
    for i,w in enumerate(G):
        H[w]=pack(u[:,i])
        assert add(D,H[w]&mask,w) is None
    c.tag='high'
    for i in range(1,8):
        for j in range(1,12):
            join(solve(U,1<<i),solve(V,1<<j))
    assert len(D)==92 and len(ext)==79
    return H,D,ext,switch,masks


def val(H,m):
    r=0
    while m:
        p=m&-m
        r ^= H[p]
        m-=p
    return r

def putcols(c,targets,matrix,D):
    for i,t in enumerate(targets):
        v=pack((matrix>>i)&1)
        if v:c.T(t,solve(D,v))

def evict(c,H,stack,controls,mixed=False):
    # Every old high truth vector is quadratic in the protected prefix.
    # Rotate the remaining scratch modulo two omitted axes so every outstanding
    # control remains representable. HMR phases are paid with Z/CZ_IF only.
    core=[w for w in H if (w<(1<<(11 if mixed else 46)) or w==ONE)]
    quad={}
    Q=[]
    def extend(w):
        for v in Q+[w]:
            j=len(terms)
            terms.append((v,w) if v!=ONE and w!=v else (w,))
            add(quad,H[w]&H[v],1<<j)
        Q.append(w)
    terms=[]
    for w in core: extend(w)
    cut=0
    while len(quad)<93:
        extend(stack[cut][0])
        cut+=1
    live=[t for t,_,_ in stack[cut:]]
    annih=list(ker([pack([int(bool(w&m)) for m in controls]) for w in live]))
    assert len(annih)>=2,(cut,len(annih),len(controls))
    piv=[]
    for mask in annih[:2]:
        v=combos(live,mask)
        for w,old in piv:
            if v&w:v ^= old
        t=v&-v
        for i in indices(v^t):
            w=1<<i
            c.T(w,t)
            H[w]^=H[t]
        piv.append((t,v))
        c.measure(t,*(terms[i] for i in indices(solve(quad,H[t]))))
    dropped=piv[0][0]|piv[1][0]
    def finish():
        for w in live:
            if not w&dropped:
                c.measure(w,*(terms[i] for i in indices(solve(quad,H[w]))))
        close(c,stack[:cut])
    return dropped,finish,cut

def shear_spec(X,Y):
    d=z30(X^Y)
    m=mob(d[:-1].reshape(-1,16))
    m^=m[:1].copy()
    ts=list(basis(m[:,1:].ravel()).values())
    t=unpack30(np.array(ts[0][0]))
    t35=int(t@(1<<np.arange(0,35,7)))
    # Sum all 35 raw bits across overlapping controls, adjusting the two
    # parity checks on the target support. They cover every raw wire.
    assert t35.bit_count()>=2
    p=((1<<35)-1)
    if t35.bit_count()%2:p^=t35&-t35
    b=sum(1<<j for j in range(0,35,3))|(((1<<35)-1)^p)
    if (b&t35).bit_count()%2:b^=(p&t35)&-(p&t35)
    assert (b|p).bit_count()==35
    def run(x):
        z=x@(1<<np.arange(0,35,7))
        return x^(t*(parity(z&p)&parity(z&b))[:,None])
    return run(X),run(Y),(t35<<11,p<<11,b<<11)

def compressed(x,y,spec=None,nonlinear=False,seed=10,mixed=False):
    c=Circuit()
    X,Y=x,y
    if nonlinear:
        X,Y,gate=shear_spec(x,y)
        c.tag='nonlinear'
        c.T(*gate)
    g=(X>>6)^((X>>5)&1)
    assert np.array_equal(g,(Y>>6)^((Y>>5)&1)) and (mixed or np.array_equal(g,g[ADDR//16*16]))
    c.gauge()
    if mixed:
        H,D,stack,switch,keep=mixed_high(c,g)
    else:
        keep=[]
        H={ONE:(1<<93)-1}
        H.update({wire(k+4):pack((np.arange(93)>>k)&1) for k in range(7)})
        ext=[(pack(g[::16,i]),w) for i,w in enumerate(G)]
        H.update({w:z for z,w in ext})
        D,stack=full(c,[wire(i) for i in range(4,11)],92,ext)
        assert len(stack)==79
        for t,a,b in stack:H[t]=val(H,a)&val(H,b)
    # Low functions are represented in ANF monomial indices. The extra slot
    # gives a bank-independent affine rectangle inside 4 x 4.
    low=np.arange(16)
    F={i:((low&i)==i).astype(np.int64) for i in range(16)}
    L={0:ONE,1:1,2:2,4:4,8:8}
    target=z30(X^Y)
    table=target[:-1].reshape(-1,16)
    coeff=mob(table)
    if spec is not None:
        source=mob(spec['base'][:-1].reshape(-1,16)) if spec['lift'] else coeff
        coords,N=expand(source[:,[1,2,3,4,8,12]])
        assert len(N)==22
        groups=[tri(spec,coords,N,0)+tri(spec,coords,N,1)]
        plan=[(3,12,16) if spec['lift'] else (3,12)]
        F[16]=(parity(low&spec['selA'])^spec['invA'])*(parity(low&spec['selB'])^spec['invB'])
    else:
        coeff ^= coeff[:1].copy()
        coeff[:,0]=0
        U,N=expand(coeff)
        assert len(N) in ((24,) if mixed else (20,22,30))
        protect={20:15,22:13,24:25,30:38}[len(N)]
        plan=[(3,7,11),(12,13,14),(5,6,9,10,15)]
        groups=[planes5(U,N,inds,seed+7*i,protect if i==2 else 0)
                for i,inds in enumerate(([1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15]))]
    # Remove the exact contribution of all paired writes; their cross
    # products are paid by the separate low and high linear maps.
    residual=table.copy()
    tail=int(target[-1])
    todo=[]
    for ops in groups:
        batch=[]
        for n,a,b,f,h in ops:
            l,r=(np.bitwise_xor.reduce([F[i] for i in indices(v)],axis=0) for v in (a,b))
            hf,hg=solve(D,f),solve(D,h)
            z=val(H,hf)
            w=val(H,hg)
            rowf=np.array([(z>>k)&1 for k in range(92)])
            rowg=np.array([(w>>k)&1 for k in range(92)])
            residual ^= n*((rowf[:,None]^r)&(rowg[:,None]^l))
            if ((z>>92)^int(r[0])) & ((w>>92)^int(l[0])):tail^=n
            batch.append((combos(P,n),a,b,hf,hg))
        todo.append(batch)
    hi=np.r_[residual[:,0],tail]
    lo=residual[0]^residual[0,0]
    assert np.array_equal(residual,hi[:-1,None]^lo)
    corrections=mob(lo[None,:])[0]
    if spec is not None and spec['lift']:
        e=mob(F[16][None,:])[0]
        u=next(int(corrections[i]) for i in range(16) if i&3 and i&12 and e[i])
        corrections ^= u*e
        hi ^= corrections[0]
        corrections[0]=0
        corrections=np.r_[corrections,u]
    c.tag='tail'
    D93={}
    for t,z in H.items():add(D93,z,t)
    assert len(D93)==92
    phase=None
    for a,b in itertools.combinations(H,2):
        u=H[a]&H[b]
        if len(D93)==93:break
        try: solve(D93,u)
        except KeyError:
            t=c.put(a,b)
            add(D93,u,t)
            phase=(t,a,b)
    assert len(D93)==93
    putcols(c,P,hi,D93)
    close(c,[phase])
    def lowput(i):
        c.tag='low'
        if i==16:
            v,w=[combos([1,2,4,8],spec['sel'+label])^(ONE if spec['inv'+label] else 0)
                 for label in ('A','B')]
        else:
            k=next(k for k in L if k and k!=i and k&i==k and (i^k) in L)
            v,w=L[k],L[i^k]
        t=c.put(v,w)
        L[i]=t
        if corrections[i]:c.T(combos(P,corrections[i]),t)
        return t,v,w
    for i in (1,2,4,8):c.T(combos(P,corrections[i]),L[i])
    finish=lambda:close(c,stack)
    cut=None
    for mons,batch in zip(plan,todo):
        buf=[lowput(i) for i in mons[:3]]
        omitted=0
        for j,(n,a,b,f,h) in enumerate(batch):
            if len(mons)>3 and j==protect:
                omitted,finish,cut=evict(c,H,stack,[p for *_,r,s in batch[j:] for p in (r,s)]+keep,mixed)
                buf.extend(lowput(i) for i in mons[3:])
            c.tag='paired'
            c.T(n,(f&~omitted)^combos([L.get(i,0) for i in range(17)],b),
                (h&~omitted)^combos([L.get(i,0) for i in range(17)],a))
        close(c,buf)
        for m in mons:del L[m]
    if mixed:
        # Sign repair uses surviving v forms. The phase basis uses the axes alone.
        switch(omitted)
    finish()
    c.gauge()
    if nonlinear:
        c.tag='nonlinear'
        c.T(*gate)
    return c,dict(quadratic_prefix_products=cut,rank=ranks(z30(x^y)),internal_rank=ranks(target),
                  data_dependent_changed_delta_rows=int(np.any((X^Y)!=(x^y),axis=1).sum()))


def mux(c,low,hi,target,X,tag='write',temp=False):
    # X is an arbitrary H x M truth table of one bit. A paired product
    # (f+l2)(g+l1) supplies f*l1 + g*l2. Axis terms are affine on live bases.
    X=np.asarray(X,dtype=np.int64)
    M=X.shape[1]
    h=X[:,0].copy()
    l=np.zeros(M,dtype=np.int64)
    terms=[]
    c.tag=tag
    for i in range(1,M,2):
        j=i+1
        a=X[:,i]^X[:,0]
        b=(X[:,j]^X[:,0]) if j<M else np.zeros(len(X),np.int64)
        u=solve(hi,pack(a))
        v=solve(hi,pack(b))
        s=solve(low,1<<i)
        t=solve(low,1<<j) if j<M else 0
        if not (u or v):continue
        c.T(target,u^t,v^s)
        h^=a&b
        if temp:
            if u:terms.append((u,s))
            if v:terms.append((v,t))
    h0=solve(hi,pack(h))
    c.T(target,h0)
    if temp:
        terms.append((solve(hi,pack(X[:,0])),))
        return terms

def generic(c,x,y,early=False,gauge=True):
    # M=32 fallback for arbitrary input pairs. Can use 30 if the sign is invariant.
    if gauge:c.gauge()
    H,S=full(c,[wire(i) for i in range(5,11)],47)
    L,R=full(c,[wire(i) for i in range(5)],32,kind='low')
    z=z30(x^y) if gauge else (x^y)@(1<<np.arange(0,35,7))
    Z=np.pad(z,(0,47*32-A),mode='edge').reshape(47,32)
    for j,w in enumerate(P if gauge else WM):mux(c,L,H,w,(Z>>j)&1)
    if early:
        # Terminate one cubic leaf after releasing its quadratic parent.
        # The remaining DAG is undone in a topological order.
        used=set()
        found=False
        for j in range(len(R)-1,-1,-1):
            t,a,b=R[j]
            i=next((k for k in range(j) if R[k][0]==a),None)
            if i is not None:
                p,d,e=R[i]
                if all(t not in row[1:] for row in R[:j]) and len(basis([d,e,b]))==3 and d<16 and e<16:
                    # Other users of p get undone before p.
                    close(c,[v for k,v in enumerate(R) if k not in (i,j)])
                    c.measure(p,(d,e))
                    c.measure(t,(d,e,b))
                    found=True
                    break
        assert found
    else:close(c,R)
    close(c,S)
    if gauge:c.gauge()

def ripple(c,word,addend,tag):
    """word += addend (mod 128). One AND per non-final bit."""
    live=[]
    z=0
    c.tag=tag
    for i,(w,a) in enumerate(zip(word,addend)):
        if i!=6:
            # majority(a,w,z) = z ^ ((a ^ z) & (w ^ z)).
            # The output bit s = w ^ a ^ z implies w ^ z = s ^ a.
            t=c.put(a^z,w^z)
            c.T(t,z)
            live.append((t,z,a^z,w^a))
        c.T(w,a^z)
        if i!=6:z=t
    for t,z,p,q in reversed(live):
        c.measure(t,(z,),(p,q))

def arithmetic(x,y,base,res,b,M):
    # base is the *lower* endpoint of a width-2**b circular interval.
    # Signed centre = base + 2**(b-1). The hardware uses biased residuals.
    assert np.array_equal((x+y)&127,(base[ADDR//M]+res)&127)
    assert np.all((0<=res)&(res<1<<b))
    c=Circuit()
    H,S=full(c,[wire(i) for i in range(5,11)],47)
    L,R=full(c,[wire(i) for i in range(5)],32,kind='low')
    for j in range(5):
        word=WM[7*j:7*j+7]
        for w in word:c.T(w,ONE)
        # 2's complement without an increment circuit: ~z + (base+1) + r.
        v=(base[:,j]+1)&127
        if M==16:
            v=np.pad(v,(0,94-len(v)),mode='edge').reshape(47,2)
            aux=[]
            for i in range(7):
                t=c.alloc()
                f=solve(H,pack(((v[:,0]^v[:,1])>>i)&1))
                g=solve(H,pack((v[:,0]>>i)&1))
                c.tag='bank'
                c.T(t,g)
                c.T(t,16,f)
                aux.append((t,(g,),(16,f)))
            ripple(c,word,[z[0] for z in aux],'add_base')
            for z in aux:c.measure(*z)
        else:
            ripple(c,word,[solve(H,pack((v>>i)&1)) for i in range(7)],'add_base')
        v=np.pad(res[:,j],(0,47*32-A),mode='edge').reshape(47,32)
        aux=[]
        for i in range(b):
            t=c.alloc()
            repair=mux(c,L,H,t,(v>>i)&1,'residual',True)
            aux.append((t,repair))
        ripple(c,word,[t for t,_ in aux]+[0]*(7-b),'add_residual')
        for t,repair in aux:c.measure(t,*repair)
    close(c,R)
    close(c,S)
    return c

def sparse(x,y,active,M):
    # First active banks carry arbitrary data. All later banks carry the
    # same XOR. A global X mask makes those inactive. Shared prefix trie.
    c=Circuit()
    prefix_bits=M.bit_length()-1
    N=active*M
    assert np.all((x^y)[N:]==(x^y)[N])
    raw=(x^y)^(x^y)[N]
    assert np.all((raw>>6)==((raw>>5)&1))
    c.T(combos(WM,int((x^y)[N]@(1<<np.arange(0,35,7)))),ONE)
    c.gauge()
    S=[]
    cur=[ONE]
    c.tag='prefix'
    for k in reversed(range(prefix_bits,11)):
        after=[]
        for z in cur:
            if z==ONE:t=wire(k)
            else:
                t=c.put(z,wire(k))
                S.append((t,z,wire(k)))
            after.extend([z^t,t])
        cur=after[:math.ceil(N/(1<<k))]
    assert len(cur)==active
    H={i:(1<<i,w) for i,w in enumerate(cur)}
    L,R=full(c,[wire(i) for i in range(prefix_bits)],M,kind='low')
    grid=z30(raw)[:N].reshape(active,M)
    # The last three nonzero low indicators of each two-bit block share
    # one plane. All low indicators within a pair are mutually exclusive.
    c.tag='sparse_pairs'
    def pairwrite(w,i,j,a,b):
        if not (a.any() or b.any()):return
        c.T(w,solve(H,pack(a))^solve(L,1<<j),solve(H,pack(b))^solve(L,1<<i))
        c.T(w,solve(H,pack(a&b)))
    for k in range(0,30,2):
        X,Y=[(grid>>j)&1 for j in (k,k+1)]
        p,q=P[k:k+2]
        for w,B in ((p,X),(q,Y)):
            c.T(w,solve(H,pack(B[:,0])))
            B ^= B[:,:1].copy()
            for l in range(1,M-3,2):
                pairwrite(w,l,l+1,B[:,l],B[:,l+1])
        a,b,d=M-3,M-2,M-1
        pairwrite(p,a,b,X[:,a],X[:,b]^Y[:,b])
        pairwrite(q,a,d,Y[:,a],Y[:,d]^X[:,d])
        pairwrite(p^q,b,d,Y[:,b],X[:,d])
    close(c,R)
    close(c,S)
    c.gauge()
    assert len(S)==sum(math.ceil(active/(1<<i)) for i in range(1,11-prefix_bits))
    return c


def projected(T,H,M,b,first=False):
    q,e,w,I=T
    cols=slice(0,5) if first else slice(70,75)
    x=np.zeros((A,5),np.int64) if first else q[:,65:70]
    y=q[:,cols]
    s=(x+y)&127
    h=ADDR//M
    size=int(h[-1])+1
    # Residual clipped to [0,2**b) after choosing the best lower endpoint
    # on the cyclic grid. Per-lane cost uses the chord, not a Hamming proxy.
    d=(np.arange(128)[:,None]-np.arange(128)[None,:])&127
    vals=np.where(d<(1<<b),d,np.where((128-d)<(d-(1<<b)+1),0,(1<<b)-1))
    loss=4*np.sin((d-vals)*np.pi/128)**2
    W=H[:,cols]
    perm=ADDR.copy()
    cuts=[0]+[76+127*i for i in range(12)]
    segments=[slice(i,j) for i,j in zip(cuts,cuts[1:])]
    lower,by_group=must_edit(s,M,b,cuts)
    best=None
    for step in range(6):
        hist=np.bincount(((h[:,None]*5+np.arange(5))*128+s[perm]).ravel(),
                           W[perm].ravel(),minlength=size*5*128).reshape(size*5,128)
        fit=hist@loss
        B=fit.argmin(1).reshape(size,5)
        score=float(fit.min(1).sum())
        if best is None:initial=score
        if best is None or score<best[0]: best=score,B.copy(),perm.copy()
        for sl in segments:
            H0=h[sl]
            ids,local=np.unique(H0,return_inverse=True)
            L=(loss[s[sl,None,:],B[ids][None,:,:]]*W[sl,None,:]).sum(2)
            ii,jj=linear_sum_assignment(L[:,local])
            perm[sl][jj]=ADDR[sl][ii]
    val,B,perm=best
    assert np.array_equal(np.sort(perm),ADDR)
    r=vals[s[perm],B[h]]
    v=(B[h]+r)&127
    out=q[perm].copy()
    out[:,cols]=(v-x[perm])&127
    pp=(perm[76:]-76).reshape(11,127)
    assert np.all(pp//127==np.arange(11)[:,None]) and np.all(perm[:76]<76)
    neww=w[np.arange(11)[:,None],pp%127]
    delta=((v-s[perm]+64)&127)-64
    assert lower<=np.any(delta!=0,1).sum()
    info=dict(b=b,M=M,provable_min_changed_rows=lower,provable_min_by_group=by_group,hproxy_before=initial,hproxy_after=val,changed=int((delta!=0).sum()),
              slots_moved=int((perm!=ADDR).sum()),banks_changed=int((h!=h[perm]).sum()),
              rows_exact=int(np.all(delta==0,1).sum()),mean_abs_bin=float(np.abs(delta).mean()),
              base_sha256=sha(B.astype('u1').tobytes()),res_sha256=sha(r.astype('u1').tobytes()),
              permutation_sha256=sha(perm.astype('<i4').tobytes()))
    return (out,e,neww,I),x[perm],out[:,cols],B,r,info,(q[perm],e,neww,I)

def leader(x,y,base,res,b,M):
    # y = B+r, out ^= y. Carry 6 is used directly as the top bit:
    # five live carry wires and a sixth AND straight into out[6].
    assert not x.any() and np.array_equal(y,(base[ADDR//M]+res)&127)
    c=Circuit()
    H,S=full(c,[wire(i) for i in range(5,11)],47)
    L,R=full(c,[wire(i) for i in range(5)],32,kind='low')
    for j in range(5):
        word=WM[7*j:7*j+7]
        v=base[:,j]
        aux=[]
        if M==16:
            v=np.pad(v,(0,94-len(v)),mode='edge').reshape(47,2)
            for i in range(7):
                t=c.alloc()
                f=solve(H,pack(((v[:,0]^v[:,1])>>i)&1))
                g=solve(H,pack((v[:,0]>>i)&1))
                c.tag='bank'
                c.T(t,g)
                c.T(t,16,f)
                aux.append((t,(g,),(16,f)))
            u=[a[0] for a in aux]
        else:u=[solve(H,pack((v>>i)&1)) for i in range(7)]
        v=np.pad(res[:,j],(0,47*32-A),mode='edge').reshape(47,32)
        z=[]
        for i in range(b):
            t=c.alloc()
            repair=mux(c,L,H,t,(v>>i)&1,'residual',True)
            aux.append((t,*repair))
            z.append(t)
        z.extend([0]*(7-b))
        c.tag='sum'
        cy=0
        for i in range(6):
            a,p=u[i],z[i]
            c.T(word[i],a^p^cy)
            if i==5:
                c.T(word[6],u[6]^cy)
                c.T(word[6],a^cy,p^cy)
            else:
                t=c.put(a^cy,p^cy)
                c.T(t,cy)
                aux.append((t,(cy,),(a^cy,p^cy)))
                cy=t
        for item in reversed(aux):c.measure(*item)
    close(c,R)
    close(c,S)
    return c


def must_edit(s,M,b,cuts):
    # A subset encoded exactly in one cluster is a clique in this graph.
    # Its sum of inverse closed degrees is at most 1, even if some slots
    # are filled from another rho. Round in favour of exact rows with
    # integer arithmetic (fixed common denominator).
    lower=0
    limits=[]
    for a,z in zip(cuts,cuts[1:]):
        n=z-a
        d=np.abs(s[a:z,None,:]-s[None,a:z,:])
        deg=(np.minimum(d,128-d).max(2)<(1<<b)).sum(1)
        banks=(z-1)//M-a//M+1
        den=math.lcm(*map(int,np.unique(deg)))
        total=0
        count=0
        for D in sorted(deg,reverse=True):
            total+=den//int(D)
            if total>banks*den:break
            count+=1
        lower+=n-count
        limits.append(n-count)
    return int(lower),limits

def wraps():
    for b in (2,3,4):
        M=32
        B=np.tile([63,127,0,45,91],(47,1))
        z=np.tile((ADDR%(1<<b))[:,None],(1,5))
        s=(B[ADDR//M]+z)&127
        x=np.tile((ADDR%128)[:,None],(1,5))
        y=(s-x)&127
        assert np.array_equal(s[:2,:2],[[63,127],[64,0]])
        c=arithmetic(x,y,B,z,b,M)
        record('boundary_'+str(b),c,x,y,synthetic=True,cycle_edges=[[63,64],[127,0]])


def features(x,y):
    # Rank of all differences of degree <=2 on the actual 35 wires.
    a=public(x)[11:]
    b=public(y)[11:]
    d=[u^v for u,v in zip(a,b)]
    Q=[(a[i]&a[j])^(b[i]&b[j]) for i,j in itertools.combinations(range(35),2)]
    ranks1=len(basis(d))
    ranks2=len(basis(d+Q))
    upper=z30(x^y)
    unfold={}
    for M in (8,16,32):
        v=upper[:(A//M)*M].reshape(-1,M)
        mix=(v^v[:,:1])^(v[:1]^v[0,0])
        def highrank(rows):
            return len(basis([sum(int(z)<<(30*i) for i,z in enumerate(row)) for row in rows]))
        d0=highrank(mix)
        meta={'high_unfolding':d0,'paired_writes_floor':(d0+1)//2}
        if M==16:
            y0=mob(mix)
            meta['block_ranks']=[highrank(y0[:,ii]) for ii in ([1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15])]
            meta['floor_555']=sum((t+1)//2 for t in meta['block_ranks'])
        unfold[str(M)]=meta
    return dict(m_L=ranks(upper),high_ranks=unfold,linear_rank=ranks1,quadratic_rank=ranks2,
                quadratic_invariants=630-ranks2,beyond_signs=630-ranks2-15,
                zero_words=int((y==0).sum()),special_words=int(np.isin(y,[0,16,112,32,96]).sum()),
                zero_xor_banks=sum(int(not np.any(x[i:i+16]^y[i:i+16])) for i in range(0,A,16)))

def model(C):
    M=cp.SpinFreeData_V1(R=11,B=127,C=C,N=76,chi=10,beta=7)
    a,b=M.outer_state_prep_qubit_cost(),M.inner_state_prep_qubit_cost()
    return dict(Q=int(a['persistent']+b['persistent']+35+max(a['temporary'],b['temporary'],82)),
                Tnl=int(M.outer_state_prep()+M.inner_state_prep()+M.givens_rotations()))

def clean(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(str(type(v)))

def save():
    rec['process_peak_RSS_bytes']=psutil.Process().memory_info().peak_wset
    rec['peak_RSS_bytes']=max(rec['process_peak_RSS_bytes'],rec.get('resumed_cold',{}).get('peak_RSS_bytes',0),rec.get('resumed_other',{}).get('peak_RSS_bytes',0))
    rec['elapsed_sec']=round(time.monotonic()-start,3)
    (HERE/'receipt.json').write_text(json.dumps(rec,indent=2,default=clean,allow_nan=False)+'\n',encoding='utf8')
    assert rec['peak_RSS_bytes']<880_000_000

def record(label,c,x,y,T=None,**extra):
    r=c.test(x,y)
    if T is not None:
        r['table_sha256']=sha(T[0].astype('u1').tobytes())
        if label in ('lift7','lift7_only14','78_42_B14_16_4','78_37_B14_16_4'):
            r['chem']=price(T)
            matched(T,r['chem'],label)
        else:
            r['chem']=compact(T)
    r.update(extra)
    circuits[label]=r
    print(label,r['mean'],r['Q'],(r['chem']['error_1'],r['chem']['error_2']) if T else '',flush=True)
    save()

def compare():
    for nm in ['83','86']:
        T=data(nm)
        q=T[0].reshape(A,15,5)
        rec['features'][nm]=[features(q[:,k-1],q[:,k]) for k in range(1,15)]
        for k in [1,14]:
            x,y=q[:,k-1],q[:,k]
            if nm=='83' and k==14: continue
            c=Circuit()
            X,Y,gate=shear_spec(x,y)
            c.tag='nonlinear'
            c.T(*gate)
            generic(c,X,Y,early=True)
            c.tag='nonlinear'
            c.T(*gate)
            record(f'{nm}_B{k}_shear_M32_ccz',c,x,y,data_dependent_changed_delta_rows=int(np.any((X^Y)!=(x^y),1).sum()))
    save()

def pairtest():
    T=data('83')
    x,y=T[0][:,-10:-5],T[0][:,-5:]
    for nl in (False,True):
        c,meta=compressed(x,y,nonlinear=nl)
        record('83_14_'+('shear' if nl else 'linear'),c,x,y,**meta)

def more83():
    T=data('83')
    q=T[0].reshape(A,15,5)
    for k in (4,5,7,8,10,11,13):
        for nl in (False,True):
            x,y=q[:,k-1],q[:,k]
            c,meta=compressed(x,y,nonlinear=nl,seed=10+31*k)
            record(f'83_{k}_'+('shear' if nl else 'linear'),c,x,y,**meta)

def forecasts():
    costs=json.loads((live/'submission_11_127_37_f08_sweep8.emitted_ccx.json').read_text())
    assert costs['post_sha256']==sha(data('83')[0].astype('u1').tobytes())
    rec['PROJECTED']={}
    m=rec['models']['37']
    for mode in ('linear','shear'):
        nz=[]
        for k,r in enumerate(costs['loaders']):
            assert k==r['k']
            label='83_'+str(k)+'_'+mode
            nz.append(circuits[label]['mean'] if label in circuits else r['ccx'])
        rec['PROJECTED']['83_'+mode]=dict(costs=nz,per_pass=sum(nz),
            score=rec['base']['83']['lambda_eff']*m['Q']*(m['Tnl']+2*sum(nz)),
            scope='New 8 followers, 7 archived unchanged loader counts. No whole-family native simulation.')
    costs20=json.loads(paths['83m20'].with_suffix('.emitted_ccx.json').read_text())
    assert costs20['archive_sha256']==digest(paths['83m20']) and costs20['post_sha256']==rec['83m20_words_sha256']
    for mode in ('linear','shear'):
        nz=[circuits.get('83m20_'+str(k)+'_'+mode,r)['ccx'] for k,r in enumerate(costs20['loaders'])]
        rec['PROJECTED']['83m20_'+mode]=dict(costs=nz,per_pass=sum(nz),
            score=rec['base']['83m20']['lambda_eff']*m['Q']*(m['Tnl']+2*sum(nz)),
            scope='New 6 followers, 9 archived counts, same physical angles.')
    prior=json.loads((omega/'results/T_42_1_22_6_full.json').read_text())
    assert prior['archive_sha256']==digest(paths['85_149'])
    m=rec['models']['42']
    for label in ('lift7','lift7_only14','triangle6'):
        if label not in circuits:continue
        row=circuits[label]
        nz=[v['ccx'] for v in prior['rows']]
        nz[-1]=row['ccx']
        if label=='lift7':
            if 'lift7_entrance13' not in circuits:continue
            nz[-2]=circuits['lift7_entrance13']['ccx']
        chem=row.get('chem',rec['base']['85_149'])
        rec['PROJECTED'][label]=dict(costs=nz,per_pass=sum(nz),
            score=chem['lambda_eff']*m['Q']*(m['Tnl']+2*sum(nz)) if chem['passed'] else None,
            scope='Unchanged prefix costs from #85 full. New suffix, no native simulation.')
    rec['PROJECTED']['dense_residual_floors']={}
    for M in (16,32):
        H=math.ceil(A/M)
        for b in (2,3,4):
            high=H-1-(11-int(math.log2(M)))
            low=M-1-int(math.log2(M))
            writes=math.ceil((M-1)*5*b/2)
            rec['PROJECTED']['dense_residual_floors'][f'{M}_{b}']=dict(high=high,low=low,writes=writes,
                before_sum=high+low+writes,assumptions='complete truth bases, no gauges, fixed paired write columns spanning full low x residual space')

def pair86():
    T=data('86')
    x,y=T[0][:,-10:-5],T[0][:,-5:]
    for nl in (False,True):
        c,meta=compressed(x,y,nonlinear=nl,mixed=True)
        record('86_14_'+('shear' if nl else 'linear'),c,x,y,**meta)

def lift_test():
    T=data('85_149')
    a,info=seventh(T)
    print(info,flush=True)
    rec['lift']=info
    for lift in [False,True]:
        z=(a if lift else T)[0]
        x,y=z[:,-10:-5],z[:,-5:]
        C,res=compressed(x,y,dict(info,lift=lift,base=z30(T[0][:,-10:-5]^T[0][:,-5:])))
        record('lift7' if lift else 'triangle6',C,x,y,a if lift else None,**res)

    # Recompile the entrance to B13 since the endpoint changed.
    x,y=a[0][:,60:65],a[0][:,65:70]
    assert np.array_equal(a[0][:,:65],T[0][:,:65])
    rec['lift']['changed_B13']=int((a[0][:,65:70]!=T[0][:,65:70]).sum())
    rec['lift']['changed_B14']=int((a[0][:,70:]!=T[0][:,70:]).sum())
    c,res=compressed(x,y,seed=93)
    record('lift7_entrance13',c,x,y,**res)

def fixed_13():
    T=data('85_149')
    t,info=seventh(T,fixed13=True)
    rec['only14']=info
    assert np.array_equal(t[0][:,:70],T[0][:,:70])
    x,y=t[0][:,-10:-5],t[0][:,-5:]
    c,res=compressed(x,y,dict(info,lift=True,base=z30(T[0][:,-10:-5]^T[0][:,-5:])))
    record('lift7_only14',c,x,y,t,**res)

def m20():
    T=data('83m20')
    q=T[0].reshape(A,15,5)
    rec['features']['83m20']=[features(q[:,k-1],q[:,k]) for k in (4,6,8,10,12,14)]
    for k in (4,6,8,10,12,14):
        x,y=q[:,k-1],q[:,k]
        for nl in (False,True):
            c,meta=compressed(x,y,nonlinear=nl,seed=319+k)
            record(f'83m20_{k}_'+('shear' if nl else 'linear'),c,x,y,**meta)

def ar_tests(nm):
    T=data(nm)
    H=stiffness(T)
    for first in (False,True):
        for M in [16,32]:
            for b in [2,3,4]:
                z,x,y,B,r,meta,ctrl=projected(T,H,M,b,first)
                c=(leader if first else arithmetic)(x,y,B,r,b,M)
                key=nm+('_B0' if first else '_B14')+f'_{M}_{b}'
                if not first and b==4 and M==16:
                    rec['base'][nm+'_permuted']=compact(ctrl)
                record(key,c,x,y,z,**meta)

def sparse_tests(nm):
    T=data(nm)
    q,e,w,I=T
    for p,r,M in ((30,65,16),(50,46,16),(70,28,8)):
        for mode in ('zero','special','only_y'):
            z=q.copy()
            if mode=='zero':z[r*16:,-10:]=0
            elif mode=='special':
                z[r*16:,-10:-5]=[0,16,112,32,96]
                z[r*16:,-5:]=[16,112,96,32,0]
            else:z[r*16:,-5:]=0
            x,y=z[:,-10:-5],z[:,-5:]
            if mode=='only_y':
                c=Circuit()
                generic(c,x,y)
            else:c=sparse(x,y,r*16//M,M)
            record(f'{nm}_{mode}_{p}',c,x,y,(z,e,w,I),active16=r,zero_fraction_rows=(A-r*16)/A,
                   zero_fraction_banks=(93-r)/93,equal_rows=int(np.all(x==y,1).sum()),M=M if mode!='only_y' else 32)

def inputs():
    files=list(paths.values())+[cache,HERE.parent/'guard.py',HERE.parent/'limit.py',HERE.parent/'BRIEF.md',
           V/'dfthcsos/verify.py',V/'dfthcsos/scoreinfra/circuits.py',Path(dm.__file__),Path(cp.__file__),
           Path(ref.__file__),ref.PACKAGED_FIXED_SHIFTS,best/'manifest.json',best.parent/'verify_logs/summary.json',
           live/'submission_11_127_37_f08_sweep8.emitted_ccx.json',live/'submission_11_127_37_f08_sweep8.widths.json',
           paths['83m20'].with_suffix('.widths.json'),paths['83m20'].with_suffix('.emitted_ccx.json'),
           omega/'results/T_42_1_22_6_full.json',omega/'OMEGA_COTRAIN_REPORT.md']
    rec['inputs']={str(p):digest(p) for p in files}
    rec['cache_source_fcidump_sha256']=ref.FCIDUMP_SHA256
    assert digest(paths['86'])==json.loads((best/'manifest.json').read_text())['sha256']['submission.npz']
    assert digest(paths['83'])==json.loads((live/'submission_11_127_37_f08_sweep8.emitted_ccx.json').read_text())['archive_sha256']
    rec['models']={str(C):model(C) for C in (37,42)}
    rec['CERTIFIED_historical_86']=json.loads((best.parent/'verify_logs/summary.json').read_text())['score']
    rec['diagnostic']={'wrap_binary_bitflips_63_64':(63^64).bit_count(),'wrap_step_mod128':(64-63)&127}
    save()


def recover_verified():
    # Allow one exact, digest-checked resume of the already guarded studies.
    # No completed receipt matches this checkpoint. A repeat / clean run
    # computes all studies directly. The original m=22 series is always recompiled.
    path=HERE/'receipt.json'
    if not path.exists() or digest(path)!='537fbccc47ff252c9e6b258cf47892f840318f59da2faa7db773335312c80f44':return None
    d=json.loads(path.read_text(encoding='utf8'))
    assert d['script_sha256']=='f933542f3e607edc388bd89488b787afc76f01db526240d939eaa5f72dc988c9'
    assert d['peak_RSS_bytes']<880_000_000 and d['numpy']==np.__version__
    return d

def accept_verified(d):
    assert d['inputs']==rec['inputs']
    names=[k for k in d['circuits'] if not k.startswith('83_')]
    for k in names:
        z=d['circuits'][k]
        assert z['directed_addresses']==2946 and len(z['mutations_rejected'])==6 and z['Q']<=128
        circuits[k]=z
    for k in ('base','packed_crosscheck','stored_shift_equal','lift','only14','resumed_cold'):
        rec[k]=d[k]
    rec['features']['86']=d['features']['86']
    rec['features']['83m20']=d['features']['83m20']
    for k in ('83m20_words_sha256','83m20_sign_error'):
        if k in d:rec[k]=d[k]
    rec['resumed_other']=dict(script_sha256=d['script_sha256'],checkpoint_sha256='537fbccc47ff252c9e6b258cf47892f840318f59da2faa7db773335312c80f44',
        peak_RSS_bytes=d['peak_RSS_bytes'],elapsed_sec=d['elapsed_sec'],circuits=names,
        baseline_keys=list(d['base']),excluded_failures=list(d['failures']))
    print('Restored',len(names),'guarded studies with matching digests',flush=True)
    save()


start=time.monotonic()
fixed=ref.load_fixed_shifts()
circuits={}
rec=dict(script_sha256=digest(HERE/'check.py'),base={},circuits=circuits,features={},failures={},
         evidence='VERIFIED symbolic on the two directed endpoints, no simulator or salts',
         numpy=np.__version__,python=sys.version,threads=1,affinity=psutil.Process().cpu_affinity())
def check(name,task):
    try:
        task()
    except Exception:
        import traceback
        rec['failures'][name]=traceback.format_exc()
        print(rec['failures'][name],flush=True)
    save()
def baseline():
    for nm in paths:
        if nm in rec['base']:continue
        t=data(nm)
        rec['base'][nm]=price(t)
        matched(t,rec['base'][nm],nm)
        print(nm,rec['base'][nm],flush=True)
        save()
print('track C',rec['script_sha256'],flush=True)
checkpoint=recover_verified()
inputs()
if checkpoint is not None:accept_verified(checkpoint)
check('pair',pairtest)
check('other83',more83)
if checkpoint is None:check('m20',m20)
check('compare',compare)
if checkpoint is None:
    check('boundary',wraps)
    check('pair86',pair86)
    raw,SS,beta,upper=unpack_cache()
    packed=loadpacked()
    check('lift',lift_test)
    check('reference',baseline)
    for nm in ['78_42','78_37']:
        check(nm+'_residual',lambda:ar_tests(nm))
        check(nm+'_zero',lambda:sparse_tests(nm))
    check('fixed_13',fixed_13)
    del raw
    _mapped.close()
    _file.close()
check('projections',forecasts)
rec['summary']=dict(loaders=len(circuits),max_Q=max([0]+[v['Q'] for v in circuits.values()]),
                    directed_addresses=sum(v['directed_addresses'] for v in circuits.values()),
                    mutations_rejected=sum(len(v['mutations_rejected']) for v in circuits.values()),
                    phase_coefficients_checked=sum(v['phase_coefficients_checked'] for v in circuits.values()),
                    hmr=sum(v['hmr'] for v in circuits.values()))
print('totals',rec['summary'],rec['failures'].keys(),flush=True)
save()
assert not rec['failures'] and len(circuits)==82

