# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.
from pathlib import Path
import random, ctypes as ct, numpy as np, ctypes
HERE=Path(__file__).parent
lib=ct.CDLL(str(HERE/('hybrid77.dll' if __import__('os').name=='nt' else 'hybrid77.so')))
def _bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb
def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]): v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv: v ^= piv[b]
            else: piv[b] = v; break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1): piv[b2] ^= vb
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1: ns[idx, pb] = 1
    return ns
def _gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray:
    R, N = A_mat.shape
    _, K = B_mat.shape
    piv = {}
    for ci in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, ci]): v |= 1 << int(r)
        c = 1 << ci
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]; v ^= pv; c ^= pc
            else:
                piv[b] = (v, c); break
    X = np.zeros((N, K), dtype=np.uint8)
    for k in range(K):
        v = 0
        for r in np.flatnonzero(B_mat[:, k]): v |= 1 << int(r)
        c = 0
        while v:
            b = (v & -v).bit_length() - 1
            assert b in piv, f"GF(2) system unsolvable at col {k}, bit {b}!"
            pv, pc = piv[b]; v ^= pv; c ^= pc
        for ci in _bits(c): X[ci, k] = 1
    return X
lib.solve_pairs_beam_l8_gen.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l8_gen.restype = ctypes.c_int
def _solve_global_L_47(M_sub: np.ndarray, m: int, L: int, dt_list: list[int], seed: int, beam_w: int = 192, n_restarts: int = 8, n_threads: int = 1):
    """Run global FWHT paired-plane beam solver for L in {7, 8} on (91, L, m) tensor."""
    M_flat = M_sub.reshape(-1, L * m)
    phi0 = _gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi0=phi0[:128 if L==8 else 96]
    d_phi=len(phi0)
    phi_L = np.zeros((d_phi, L), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(L):
        phi_L[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)
    phi_c = np.ascontiguousarray(phi_L, dtype=np.uint64)

    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    out_qlo = np.zeros(32, dtype=np.uint64)
    out_qhi = np.zeros(32, dtype=np.uint64)
    npairs = ctypes.c_int(0)

    import leader
    fn = leader.lib.solve_pairs_beam_l7_gen if L == 7 else lib.solve_pairs_beam_l8_gen
    chosen = None
    for dt in dt_list:
        if dt > d_phi or (L * m - dt) % 2 != 0:
            continue
        ok = fn(
            m, d_phi, dt, beam_w,
            phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            seed + 1000 * dt, n_restarts, n_threads,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(npairs),
        )
        if ok:
            npv = int(npairs.value)
            chosen = (dt, npv, out_s[:npv].copy(), out_y[:npv].copy(), out_z[:npv].copy())
            break
    assert chosen is not None, f"Global L={L} beam solver failed for dt_list={dt_list}!"
    dt, npv, s_arr, y_arr, z_arr = chosen

    B_mat = np.zeros((L * m, 2 * npv), dtype=np.uint8)
    for i in range(npv):
        sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
        sb = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
        for l in range(L):
            if (yv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i] = sb
            if (zv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i + 1] = sb
    H_act = _gf2_solve_mat(B_mat, M_flat.T)
    assert np.array_equal((B_mat @ H_act) & 1, M_flat.T)

    pairs = []
    for i in range(npv):
        f_int = sum((1 << (int(r) + 1)) for r in np.flatnonzero(H_act[2 * i]))
        g_int = sum((1 << (int(r) + 1)) for r in np.flatnonzero(H_act[2 * i + 1]))
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), f_int, g_int))
    return pairs, dt
def bits(x):
    while x:
        k=x&-x;yield k.bit_length()-1;x^=k
def xor(cols,sel):
    y=0
    for i in bits(sel):y^=cols[i]
    return y
def add(b,x,m=0):
    while x:
        j=x.bit_length()-1
        if j not in b:b[j]=(x,m);return True
        a,i=b[j];x^=a;m^=i
    return False
def solve(b,x):
    r=0
    while x:
        j=x.bit_length()-1
        if j not in b:return None
        a,i=b[j];x^=a;r^=i
    return r
def basis(v):
    b={}
    for i,x in enumerate(v):add(b,x,1<<i)
    return b
def packed(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def unpacked(x,n):
    return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
def high_label(n,J,seed=6174):
    rng=np.random.default_rng(seed)
    v=np.r_[0,rng.integers(1,1<<J,n-1)]
    return ((v[:,None]>>np.arange(J))&1).astype('u1')
def plant(q,e,g):
    # Reverse propagation of #61. Input may also contain arbitrary dead angles.
    w=q.astype('i8').copy(); s=np.zeros((len(w),76),'i8')
    for k in range(74,-1,-1):
        p,c=e[k]
        t=w[:,k]*(1-2*(s[:,p]^s[:,c]))%128
        flip=(t>>6)^((t>>5)&1)^g[:,k%g.shape[1]]
        w[:,k]=t^(flip<<6)
        s[:,p]^=flip
    assert np.array_equal((w>>6)^((w>>5)&1),g[:,np.arange(75)%g.shape[1]])
    assert np.max(abs(decode(w,e)-(1-2*s[:,:1])*decode(q,e)))<1.e-13
    return w.astype('u1')
def dead(q,e):
    live=np.zeros((len(q),76),bool);live[:,0]=1;de=np.empty_like(q,dtype=bool)
    for k,(a,b) in enumerate(e):
        de[:,k]=~live[:,a]
        live[:,b]=live[:,a]&(q[:,k]%64!=0)
        live[:,a]&=q[:,k]%64!=32
    return de
def payload(q):
    return (((q.astype(np.uint64)&63)<<(6*np.arange(q.shape[1],dtype=np.uint64))).sum(1)).astype(np.uint64)
def words(x,J,g):
    v=((x[:,None]>>(6*np.arange(J,dtype=np.uint64)))&63).astype('u1')
    return v|(((v>>5)^g)<<6)
def split(delta,M,J):
    A=len(delta);H=(A+M-1)//M
    low=delta[:M];high=delta[::M]^delta[0]
    mix=np.zeros((H,M),np.uint64)
    mix.ravel()[:A]=delta^np.tile(low,H)[:A]^np.repeat(high,M)[:A]
    x={};idx=[];fan=[]
    for j in range(6*J):
        val=packed((mix>>j)&1)
        m=solve(x,val)
        if m is None:
            m=1<<len(idx);add(x,val,m);idx.append(j);fan.append(0)
        for k in bits(m):fan[k]|=1<<j
    compact=np.zeros((H,M),np.uint64)
    for j,b in enumerate(idx):compact|=((mix>>b)&1)<<j
    return low,high,compact,idx,fan
def rank(delta,M=16,J=5):
    return len(split(delta,M,J)[3])
def call_planes(mix,holes,m,seed=79,tries=24):
    lib=ct.CDLL(str(HERE/('planes.dll' if __import__('os').name=='nt' else 'planes.so')))
    f=lib.planes;f.argtypes=[ct.c_int]*5+[ct.c_void_p]*4;f.restype=ct.c_int
    H,M=mix.shape
    x=np.ascontiguousarray(mix,dtype='u4');free=np.ascontiguousarray(holes,dtype='u4')
    edits=np.zeros_like(x);out=np.zeros((1024,7),'u8')
    n=f(H,M-1,m,seed,tries,x.ctypes.data,free.ctypes.data,edits.ctypes.data,out.ctypes.data)
    assert 0<=n<=1024,n
    pairs=[]
    for v in out[:n]:
        mask,y,z,f0,f1,g0,g1=map(int,v)
        pairs.append((mask,y<<1,z<<1,f0|(f1<<64),g0|(g1<<64)))
    return pairs,edits
def bilinear(low,high,pairs,J):
    M=len(low);H=len(high)
    lo=[packed((low>>j)&1) for j in range(6*J)]
    hi=[packed((high>>j)&1) for j in range(6*J)]
    for s,y,z,f,g in pairs:
        for j in bits(s):
            lo[j]^=y&z
            hi[j]^=f&g
    return lo,hi
def linear_index(v):
    b={}
    for i,x in v.items():add(b,x,1<<i)
    return b
def prod_basis(v,N):
    b={}; terms=[]
    for i,x in v.items():
        for j,y in v.items():
            if j>i:continue
            t=x&y
            if add(b,t,1<<len(terms)):terms.append((i,j))
            if len(b)==N:return b,terms
    return b,terms
class Builder:
    def __init__(self,n,J,M,G,seed,toggle=()):
        self.ops=[];self.n=n;self.J=J;self.M=M;self.H=len(G)
        self.rng=random.Random(seed);self.hm=0;self.ev=0;self.cc=0
        self.l=M.bit_length()-1;self.pub=11+7*J;self.next=self.pub
        self.out=[11+j*7+b for j in range(J) for b in range(6)]
        self.gw=[17+j*7 for j in range(J)]
        self.gauge()
        self.lows={i:packed((np.arange(M)>>i)&1) for i in range(self.l)}
        self.highs={i:packed((np.arange(self.H)>>(i-self.l))&1) for i in range(self.l,11)}
        self.highs.update({q:packed(G[:,i]) for i,q in enumerate(self.gw) if i not in toggle})
        self.out.extend(self.gw[i] for i in toggle)
        self.anchors=set(self.highs)
        assert len(linear_index(self.highs))==len(self.highs)
        self.Lrec=[];self.Hrec=[];self.historical=[]
        self.high_cost=0
    def gauge(self):
        for q in self.gw:self.ops.append(('CX',q-1,q))
    def cx(self,m,q):
        assert not(m>>q&1)
        for j in bits(m):self.ops.append(('CX',j,q))
    def multiply(self,a,b,t,op='CCX'):
        # bitmask of linear wires; zero or identical controls are simplified.
        assert a and b and a!=b
        if not (a&~b): a,b=b,a
        u=next(bits(a&~b));v=next(bits(b))
        self.cx(a^(1<<u),u);self.cx(b^(1<<v),v)
        self.ops.append((op,u,v,t))
        if op=='CCX':self.cc+=1
        self.cx(b^(1<<v),v);self.cx(a^(1<<u),u)
    def alloc(self):
        q=self.next;self.next+=1
        assert q<128
        return q
    def low_setup(self):
        M=self.M
        mp={1<<i:i for i in range(self.l)}
        for e in range(1,M):
            if e in mp:continue
            k=e&-e;a,b=mp[e^k],mp[k];q=self.alloc();mp[e]=q
            self.multiply(1<<a,1<<b,q)
            self.lows[q]=self.lows[a]&self.lows[b]
            self.Lrec.append((q,a,b))
        self.lb=linear_index(self.lows)
        self.low_cost=self.cc
        self.cap=128-self.next+len(self.highs)
    def remember(self,q,x):
        self.highs[q]=x; self.historical.append((len(self.ops),q,x))
    def put(self,a,b,z,q=None):
        if q is None:q=self.alloc()
        self.multiply(a,b,q)
        self.remember(q,z)
        self.high_cost+=1
        self.Hrec.append((q,a,b))
        return q
    def random_product(self,sub=None):
        live=list(self.highs.values());keys=list(self.highs)
        l=linear_index(self.highs)
        for _ in range(1000):
            a=self.rng.getrandbits(len(live));f=xor(live,a)
            if not f:continue
            if sub is None:b=self.rng.getrandbits(len(live))
            else:
                rem=sub.copy();null=[]
                for i,y in enumerate(live):
                    val=solve(rem,f&y)
                    if val is not None:null.append(val^(1<<i))
                    else:add(rem,f&y,1<<i)
                b=xor(null,self.rng.getrandbits(len(null)))
            p=f&xor(live,b)
            if solve(l,p) is None:
                return sum(1<<keys[i] for i in bits(a)),sum(1<<keys[i] for i in bits(b)),p
        raise RuntimeError('No product')
    def start_high(self,wanted):
        D=self.H-1
        self.historical.extend((len(self.ops),q,x) for q,x in self.highs.items())
        if self.cap>=D:
            # Truly permanent basis, reverse recipes need no dynamic steering.
            while len(self.highs)<D:self.put(*self.random_product())
            self.static=True;self.hb=linear_index(self.highs);return
        self.static=False
        while True:
            self.quad,self.qt=prod_basis(self.highs,D)
            if len(self.quad)==D:break
            q=self.put(*self.random_product());self.anchors.add(q)
        self.block=(self.cap-len(self.anchors))//2
        # Bias initial live span toward the first write block. To keep
        # product generation well-conditioned, grow to codimension+6 first.
        while len(self.highs)<max(D-self.cap+6,len(self.anchors)):
            self.put(*self.random_product())
        sub=basis(self.highs.values())
        for x in wanted:
            if len(sub)==self.cap:break
            add(sub,x)
        while len(sub)<self.cap:add(sub,self.rng.getrandbits(D)<<1)
        # discard coefficient tags, keeping only membership equations.
        sub={k:(x,0) for k,(x,_) in sub.items()}
        while len(self.highs)<self.cap:
            try: self.put(*self.random_product(sub))
            except RuntimeError:self.put(*self.random_product())
        self.hb=linear_index(self.highs)
    def evict(self,protect):
        # Pick an annihilator of the currently required subspace. Move its
        # quotient coordinate onto a single scratch wire before measuring.
        p=basis([self.highs[q] for q in self.anchors]+protect)
        for v in self.highs.values():
            if solve(p,v) is None:break
        else: raise RuntimeError('All protected')
        # Functional on full high domain, via echelon completion.
        p={k:(x,0) for k,(x,_) in p.items()}; add(p,v,1)
        for j in range(1,self.H):add(p,1<<j,0)
        hits=[q for q,x in self.highs.items() if solve(p,x)]
        t=hits[0];assert min(hits)>=self.pub
        for q in hits[1:]:
            self.ops.append(('CX',t,q));self.highs[q]^=self.highs[t]
        self.measure(t)
        self.ev+=1;return t
    def measure(self,q):
        v=self.highs.pop(q)
        self.ops.append(('HMR',q,self.hm))
        for j in bits(solve(self.quad,v)):
            a,b=self.qt[j]
            if a==b:self.ops.append(('Z',a,self.hm))
            else:self.ops.append(('CZ',a,b,self.hm))
        self.hm+=1
    def steer(self,v,q):
        live=list(self.highs.values());keys=list(self.highs)
        b0=linear_index(self.highs)
        a0=solve(b0,v)
        if a0 is not None:
            # Removing a direction already made v expressible; refill freely.
            self.put(*self.random_product(),q=q);return
        for _ in range(1600):
            sel=self.rng.getrandbits(len(live));f=xor(live,sel)
            b={k:(x,0) for k,(x,_) in b0.items()}
            for i,y in enumerate(live):
                add(b,f&y,1<<i)
            t=solve(b,v)
            if t:
                a=sum(1<<keys[i] for i in bits(sel));g=xor(live,t)
                c=sum(1<<keys[i] for i in bits(t))
                self.put(a,c,f&g,q=q);return
        raise RuntimeError('steering failed')
    def write(self,s,y,z,f,g):
        # (f XOR z)(g XOR y) writes fy XOR gz plus fg XOR yz.
        a=solve(self.hb,f)^solve(self.lb,z);b=solve(self.hb,g)^solve(self.lb,y)
        t,*extra=[self.out[i] for i in bits(s)]
        assert not any(((a|b)>>j)&1 for j in [t]+extra)
        for x in extra:self.ops.append(('CX',t,x))
        self.multiply(a,b,t)
        for x in extra:self.ops.append(('CX',t,x))
    def emit(self,pairs):
        self.start_high([v for p in pairs for v in p[3:]])
        if self.static:
            for p in pairs:self.write(*p)
            return
        i=0
        while i<len(pairs):
            want=[];b=basis(self.highs[q] for q in self.anchors)
            j=i
            while j<len(pairs):
                trial=b.copy()
                for x in pairs[j][3:]:add(trial,x)
                if len(trial)>self.cap:break
                b=trial;want.extend(pairs[j][3:]);j+=1
            assert j>i
            # Keep all combinations common to the cache and the requested span.
            while True:
                dest=[self.highs[q] for q in self.anchors]+want
                work={k:(x,0) for k,(x,_) in self.hb.items()};protect=[];missing=[]
                for x in dest:
                    tag=solve(work,x)
                    if tag is not None:protect.append(x^xor(missing,tag))
                    else:add(work,x,1<<len(missing));missing.append(x)
                if not missing:break
                q=self.evict(protect);self.steer(missing[0],q)
                self.hb=linear_index(self.highs)
            for p in pairs[i:j]:self.write(*p)
            i=j
    def finish(self,lo,hi):
        # Correct arbitrary pure high components at gate positions where
        # the historical spanning set was actually live.
        b=basis(x for pos,q,x in self.historical);ins={}
        for i,v in enumerate(hi):
            mask=solve(b,v);assert mask is not None
            for k in bits(mask):
                pos,q,x=self.historical[k]
                ins.setdefault(pos,[]).append(('CX',q,self.out[i]))
        for pos,x in sorted(ins.items(),reverse=True):self.ops[pos:pos]=x
        for i,v in enumerate(lo):
            if v&1:self.ops.append(('X',self.out[i]));v^=(1<<self.M)-1
            self.cx(solve(self.lb,v),self.out[i])
        if self.static:
            for q,a,b in reversed(self.Hrec):
                self.ops.append(('HMR',q,self.hm));self.multiply(a,b,self.hm,'CZ');self.hm+=1
        else:
            for q in list(self.highs):
                if q not in self.anchors:self.measure(q)
            for q,a,b in reversed(self.Hrec):
                if q in self.anchors:
                    self.ops.append(('HMR',q,self.hm));self.multiply(a,b,self.hm,'CZ');self.hm+=1
        for q,a,b in reversed(self.Lrec):
            self.ops.extend([('HMR',q,self.hm),('CZ',a,b,self.hm)]);self.hm+=1
        self.gauge()
def decompose(delta,K,j):
    # Input is rectangular in virtual high and low coordinates. Compute the mixed unfoldings.
    lo,hi,X,idx,fan=split(delta.ravel(),K,j)
    L=len(basis([packed((X[:,l,None]>>np.arange(len(idx),dtype='u8'))&1) for l in range(1,K)]))
    return lo,hi,X,idx,fan,L

def planes80(X,fan,seed,beam):
    H,K=X.shape;m=len(fan)
    if not m:return [],'zero'
    if m>30:
        # J=6 has 36 payload columns. Solve independent output blocks, preserving all fanout.
        pa,ma=planes80(X&((1<<24)-1),fan[:24],seed,beam)
        pb,mb=planes80(X>>24,fan[24:],seed+31,beam)
        return pa+pb,ma+'/'+mb
    assert m<=30 and H<=127
    base,_=call_planes(X,np.zeros_like(X),m,seed,10)
    method='planes79'
    if beam and K in (8,9) and m>=10 and (K-1)*m>H+1:
        L=K-1
        a=((X[1:,1:,None]>>np.arange(m,dtype='u8'))&1).astype('u1')
        dt0=min(18,m//2+(4 if L==8 else 3),m*L-H+1)
        if (L*m-dt0)%2:dt0-=1
        goals=[d for d in range(dt0,max(0,dt0-7),-2) if 0<(L*m-d)//2<len(base)]
        if goals:
            try:
                ans,d=_solve_global_L_47(a,m,L,goals,seed=seed,beam_w=beam,n_restarts=1,n_threads=1)
                base=[(s,y<<1,z<<1,f,g) for s,y,z,f,g in ans]
                method='beam77-d'+str(d)
            except AssertionError as ex:
                if 'beam solver failed' not in str(ex):raise
    return [(xor(fan,s),y,z,f,g) for s,y,z,f,g in base],method

def two_blocks(X,fan,seed,beam):
    # First half consists of seven nonzero low values and the split bit.
    # After removing those eight columns the second half has the l3*g(l0,l1,l2) form.
    assert X.shape[1]==16
    A=X[:,:9];B=np.zeros_like(X[:,:8])
    B[:,1:]=X[:,9:]^X[:,1:8]^X[:,8:9]
    def lift(x):
        return (x&254)|(((x&254)^(255 if x&256 else 0))<<8)
    pa,ma=planes80(A,fan,seed,beam)
    pb,mb=planes80(B,fan,seed+7,beam)
    return [[(s,lift(y),lift(z),f,g) for s,y,z,f,g in pa],
            [(s,y<<8,z<<8,f,g) for s,y,z,f,g in pb]],ma+'+'+mb

def relabel(prev,post,t,p,exempt,use_gauge):
    # New high coordinate contains h and, only in the first E banks, the low t bits.
    # Missing cells are completed additively. A partial boundary bank retains exact data.
    n,j=prev.shape;F=1<<t;K=1<<p;M=F*K
    H=(n+M-1)//M;E=(76+M-1)//M if exempt and t else 0
    a=np.arange(n);h=a//M;fine=a%F;coarse=a//F%K
    vh=np.where((h<E)&(fine!=0),H+(fine-1)*E+h,h)
    phys=np.r_[np.arange(H),np.tile(np.arange(E),F-1)]
    delta=payload(prev)^payload(post)
    G=(prev>>6)^((prev>>5)&1)
    assert np.array_equal(G,(post>>6)^((post>>5)&1))
    if use_gauge:assert np.array_equal(G,G[::M][h])
    D=np.zeros((len(phys),K),'u8');alive=np.zeros_like(D,bool)
    D[vh,coarse]=delta;alive[vh,coarse]=1
    assert np.array_equal(D[vh,coarse],delta),'Tie violated on a legal two-body row'
    assert alive[:,0].all()
    D=np.where(alive,D,D[:,:1]^D[:1]^D[0,0])
    return D,phys,G[::M][phys],E

class BankBuilder(Builder):
    def __init__(self,n,j,K,G,phys,t,E,seed,use_gauge):
        # Rebuild the public basis with physical high bits and optional repeated gauge.
        self.ops=[];self.n=n;self.J=j;self.M=K;self.H=len(phys)
        self.rng=random.Random(seed);self.hm=0;self.ev=0;self.cc=0
        self.l=K.bit_length()-1;self.pub=11+7*j;self.next=self.pub
        self.out=[11+k*7+b for k in range(j) for b in range(6)]
        self.gw=[17+k*7 for k in range(j)]
        self.gauge()
        self.t=t;self.highs={i:packed((phys>>(i-t-self.l))&1) for i in range(t+self.l,11)}
        if use_gauge:self.highs.update({q:packed(G[:,i]) for i,q in enumerate(self.gw)})
        self.lows={};self.historical=[];self.Lrec=[];self.Hrec=[];self.special=[]
        self.high_cost=0;self.low_cost=0;self.started=False
        if E:
            # F=[h>=E] built by the exact binary threshold recurrence from LSB up.
            # Scratch coordinates are normalized to vanish on the reference bank.
            assert E%2
            start=self.l+t;flag=1<<start
            for i in range(start+1,11):
                x=1<<i
                prod=self.put(flag,x,xor([self.highs.get(k,0) for k in range(128)],flag)&self.highs[i])
                flag=(1<<prod) if E>>(i-start)&1 else flag^x^(1<<prod)
            H0=phys.max()+1
            assert xor([self.highs.get(k,0) for k in range(128)],flag)==packed(phys>=E)
            for i in range(t):
                q=self.alloc();self.multiply(flag,1<<i,q)
                self.ops.append(('CX',i,q));self.high_cost+=1
                val=packed(np.where(np.arange(len(phys))<H0,0,1+(np.arange(len(phys))-H0)//E)>>i&1)
                self.highs[q]=val
                self.special.append((q,flag,i))
        self.anchors=set(self.highs)
        assert len(linear_index(self.highs))==len(self.highs),'dependent high'
        self.base=len(self.highs)
        self.limit=128-self.pub+(11-self.l-t)+(j if use_gauge else 0)
    def alloc(self):
        for q in range(self.pub,128):
            if q not in self.highs and q not in self.lows:
                self.next=max(self.next,q+1);return q
        raise AssertionError('no scratch')
    def start_high(self,wanted):
        if self.started:return
        self.started=True
        cap=self.cap
        # The second phase may need more low products.
        if self.H-1<=cap and self.H-1>self.min_cap:
            self.cap=self.min_cap
        super().start_high(wanted)
        self.cap=cap
        if not self.static:
            while len(self.highs)<min(cap,self.H-1):self.put(*self.random_product())
            self.hb=linear_index(self.highs)
    def open_low(self,mons,vec,lo_anf):
        self.lows={self.t+i:packed((np.arange(self.M)>>i)&1) for i in range(self.l)}
        wires={1<<i:self.t+i for i in range(self.l)}
        for e in mons:
            if e not in wires:
                k=e&-e
                a,b=wires[k],wires[e^k]
                q=self.alloc();self.multiply(1<<a,1<<b,q)
                self.lows[q]=self.lows[a]&self.lows[b];wires[e]=q
                self.Lrec.append((q,a,b));self.low_cost+=1
            for i,x in enumerate(lo_anf):
                if (x>>e)&1:self.ops.append(('CX',wires[e],self.out[i]))
        self.lb=linear_index(self.lows)
    def close_low(self):
        for q,a,b in reversed(self.Lrec):
            self.ops.extend([('HMR',q,self.hm),('CZ',a,b,self.hm)]);self.hm+=1
        self.lows={};self.Lrec=[]
    def transition(self,ps,cap):
        if self.static:return
        need=basis([self.highs[q] for q in self.anchors])
        for item in ps:
            trial=need.copy()
            for v in item[3:]:add(trial,v)
            if len(trial)>cap:break
            need=trial
        want=[v for v,_ in need.values()]
        while len(self.highs)>cap:
            work={k:(x,0) for k,(x,_) in self.hb.items()};protect=[];miss=[]
            for x in want:
                m=solve(work,x)
                if m is None:add(work,x,1<<len(miss));miss.append(x)
                else:protect.append(x^xor(miss,m))
            self.evict(protect);self.hb=linear_index(self.highs)
    def compile(self,groups,lo,hi):
        M=self.M
        maps=[list(range(1,M))] if len(groups)==1 else [list(range(1,9)),list(range(9,16))]
        anf=basis([packed((np.arange(M)&k)==k) for k in range(M)])
        z=[solve(anf,v) for v in lo]
        for j,x in enumerate(z):
            if x&1:self.ops.append(('X',self.out[j]))
        caps=[self.limit-sum(k.bit_count()>=2 for k in m) for m in maps]
        self.min_cap=min(caps)
        for stage,(mons,ps,cap) in enumerate(zip(maps,groups,caps)):
            self.cap=cap
            if stage:self.transition(ps,cap)
            self.open_low(mons,ps,z)
            self.emit(ps)
            self.close_low()
        b=basis(x for pos,q,x in self.historical);ins={}
        for i,v in enumerate(hi):
            mask=solve(b,v)
            assert mask is not None,('high history',len(b),self.H)
            for k in bits(mask):
                pos,q,x=self.historical[k];ins.setdefault(pos,[]).append(('CX',q,self.out[i]))
        for pos,x in sorted(ins.items(),reverse=True):self.ops[pos:pos]=x
        if not self.static:
            for q in list(self.highs):
                if q not in self.anchors:self.measure(q)
        for q,a,b in reversed(self.Hrec):
            if not self.static and q not in self.anchors:continue
            if self.special and q<self.special[0][0]:self.dispose_special()
            self.ops.append(('HMR',q,self.hm));self.multiply(a,b,self.hm,'CZ');self.hm+=1
        self.dispose_special()
        self.gauge()
    def dispose_special(self):
        for q,flag,i in self.special:
            self.ops.append(('HMR',q,self.hm));self.multiply(flag,1<<i,self.hm,'CZ')
            self.ops.append(('Z',i,self.hm));self.hm+=1
        self.special=[]

def compile80(prev,post,t=0,p=4,exempt=False,use_gauge=True,beam=0,seed=80,two=True):
    n,j=prev.shape;D,phys,G,E=relabel(prev,post,t,p,exempt,use_gauge)
    K=1<<p;lo,hi,X,idx,fan,L=decompose(D,K,j)
    if two and p==4:
        groups,method=two_blocks(X,fan,seed,beam)
    else:
        pairs,method=planes80(X,fan,seed,beam);groups=[pairs]
    pairs=sum(groups,[])
    lo,hi=bilinear(lo,hi,pairs,j)
    cb=BankBuilder(n,j,K,G,phys,t,E,seed,use_gauge)
    cb.compile(groups,lo,hi)
    return cb.ops,dict(A=n,J=j,m=len(idx),L=L,H=len(phys),low=cb.low_cost,high=cb.high_cost,
        writes=len(pairs),ccx=cb.cc,solver=method,phase_writes='+'.join(str(len(s)) for s in groups),
        virtual_low=K,exempt_banks=E,evictions=cb.ev,gauge_controls=j if use_gauge else 0,seed=seed)
def state(q):
    addr=np.arange(len(q))
    return ([packed((addr>>i)&1) for i in range(11)] +
        [packed((v>>j)&1) for v in q.T for j in range(7)]+[0]*(117-7*q.shape[1]))

def replay(ops,x,y,mask,pub):
    w=x.copy();phase=[]
    for op in ops:
        name=op[0];a=op[1]
        if name=='CX':w[op[2]]^=w[a]
        elif name=='CCX':w[op[3]]^=w[a]&w[op[2]]
        elif name=='X':w[a]^=mask
        elif name=='HMR':
            if a<pub or op[2]!=len(phase):return False
            phase.append(w[a]);w[a]=0
        elif name=='CZ':phase[op[3]]^=w[a]&w[op[2]]
        elif name=='Z':phase[op[2]]^=w[a]
        elif name=='NEG':phase[a]^=mask
        else:raise ValueError(name)
    return w==y and not any(phase)
def verify_trace(ops,prev,post):
    n,j=prev.shape;pub=11+7*j;mask=(1<<n)-1
    x,y=state(prev),state(post)
    nq=pub
    for op in ops:
        wires=op[1:-1] if op[0] in ('NEG','HMR','Z','CZ') else op[1:]
        if not wires:continue
        assert min(wires)>=0 and max(wires)<128 and len(set(wires))==len(wires)
        nq=max(nq,max(wires)+1)
    assert replay(ops,x,y,mask,pub) and replay(ops,y,x,mask,pub)
    # Independent negative controls and actual gate deletions. The first low product and
    # its phase repair have nonempty support even on short final banks.
    errors=0
    for op,left,right in [(('X',11),x,y),(('X',0),y,x),(('X',nq-1),x,y),(('Z',0,0),y,x)]:
        assert not replay(ops+[op],left,right,mask,pub)
        errors+=1
    for name,left,right in [('CCX',x,y),('CZ',y,x)]:
        k=next(i for i,v in enumerate(ops) if v[0]==name and v[1]<11 and v[2]<11)
        assert not replay(ops[:k]+ops[k+1:],left,right,mask,pub)
        errors+=1
    return dict(nq=nq,ccx=sum(g[0]=='CCX' for g in ops),hmr=sum(g[0]=='HMR' for g in ops),
        gates=len(ops),checked=2*n,mutations=errors,killed=errors)
