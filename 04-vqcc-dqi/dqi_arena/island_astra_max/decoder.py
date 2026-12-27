"""Reversible moment recurrence, residue phase, and native kickmix export."""
from contextlib import contextmanager
from pathlib import Path
from field import Field, bits, basis, lin, xor
from gates import Gates, linear_network


class Decoder(Gates):
    def __init__(self, m, t, emit, names=('s','c'), repair=True):
        super().__init__(Field(m), emit, m*((1<<m)-1))
        self.t = t
        self.names = names
        self.repair = repair

    def begin(self):
        self.emit(f'REGISTER r0 "{self.names[0]}"\n')
        h = [self.alloc() for _ in range(2*self.t)]
        for row in h:
            for x in row:
                self.emit(f'APPEND_TO_REGISTER q{x} r0\n')
        self.emit(f'REGISTER r1 "{self.names[1]}"\n')
        for x in range(self.bits):
            self.emit(f'APPEND_TO_REGISTER b{x} r1\n')
        for i,a in enumerate(h):
            h[i], net = linear_network(self.F.to_internal, a)
            self.network(net)
        return h

    def finish(self, h):
        self.tag('restore')
        for i,a in enumerate(h):
            h[i], net = linear_network(self.F.to_public, a)
            self.network(net)
        wires = sum(h,[])
        assert len(set(wires)) == self.peak - len(self.free) == 2*self.m*self.t
        pos = {k:i for i,k in enumerate(wires)}
        for i,k in enumerate(wires):
            if k != i:
                self.swap(k,i)
                if i in pos:
                    wires[pos[i]] = k
                    pos[k] = pos[i]
                else:
                    del pos[k]
                pos[i] = i
                wires[i] = i

    @contextmanager
    def moment(self, u, h, start):
        a = self.alloc()
        for i,v in enumerate(u):
            self.product(v,h[start+i],a)
        yield a
        mask = self.measure(a)
        for i,v in enumerate(u):
            self.product_phase(v,h[start+i],mask)

    def toggle_top(self, u, z, delta, top, erase=False):
        with self.reciprocal(delta) as r:
            self.x(z)
            self.gate_word(z,r,top,erase)
            self.x(z)

    def toggle_second(self, u,h,j,z,delta,top,second,erase=False):
        self.gate_word(z,delta,second,erase)
        with self.moment(u,h,j+1) as f:
            if erase:
                self.product_phase(top,f,second,left=self.F.sq(self.m))
            else:
                self.product(top,f,second,left=self.F.sq(self.m))

    def divide_step(self, u,v,top,second):
        """Mutate only the low coefficients of V. XOR makes this its own inverse."""
        j = len(v)
        if j == 0:
            return
        with self.reciprocal(u[j]) as g:
            p = self.alloc()
            self.product(top,g,p)
            a = self.alloc()
            self.product(p,u[j-1],a)
            self.add(second,a)
            q = self.alloc()
            self.product(a,g,q)
            for i,b in enumerate(v):
                if i:
                    self.product(p,u[i-1],b)
                self.product(q,u[i],b)
            self.product_phase(a,g,self.measure(q))
            ma = self.measure(a)
            self.product_phase(p,u[j-1],ma)
            self.zvec(second,ma)
            self.product_phase(top,g,self.measure(p))

    def orient(self, u,v,top):
        """After a vanished pivot keep the valid locator and pad both rows."""
        with self.zero(top) as z:
            for a,b in zip(u,v,strict=True):
                for x,y in zip(a,b,strict=True):
                    self.cswap(z,x,y)

    def completed_delta(self, u,z,h0,dst,erase=False):
        # If both ends vanish on a stopped, abnormal sequence, carry the
        # missing symbol in the second-highest slot of the inactive row.
        if self.repair and len(u)>1:
            with self.zero(u[0]) as low, self.conjunction([z,low]) as flag:
                self.gate_word(flag,h0,dst,erase)

    def advance(self, j,u,v,h):
        self.tag('new coefficients')
        with self.zero(u[j]) as z:
            delta = self.alloc()
            for i,a in enumerate(u):
                self.product(a,h[j+i],delta)
            self.completed_delta(u,z,h[j],delta)
            top = self.alloc()
            self.toggle_top(u,z,delta,top)
            second = self.alloc()
            self.toggle_second(u,h,j,z,delta,top,second)
            mask = self.measure(delta)
            self.completed_delta(u,z,h[j],mask,True)
            for i,a in enumerate(u):
                self.product_phase(a,h[j+i],mask)
        # Its phase correction will be applied when we reconstruct h[j].
        delayed = self.measure(h[j])
        h[j] = None
        self.tag('forward recurrence')
        self.divide_step(u,v,top,second)
        self.orient(u,v+[second],top)
        return v+[second,top], u, delayed

    def solve_symbol(self, j,u,h,delta):
        """Given T with nonzero constant term and its j-th moment, solve for h[j]."""
        with self.moment(u[1:],h,j+1) as tail:
            self.add(tail,delta)
            h[j] = self.alloc()
            with self.reciprocal(u[0]) as inv:
                self.product(delta,inv,h[j])
            self.add(tail,delta)

    def restore_symbol(self, j,u,v,h,z,delta):
        if not self.repair or not j:
            self.solve_symbol(j,u,h,delta)
            return
        # When U(0)=0, switch to T=U+V. Consecutive continuants are
        # coprime. Its moment is delta + [x^(j-1)]U / [x^j]U^2.
        with self.zero(u[0]) as low:
            self.x(z)
            with self.conjunction([low,z]) as other:
                self.x(z)
                with self.conjunction([low,z]) as stopped:
                    with self.reciprocal(u[j]) as g:
                        corr = self.alloc()
                        self.product(g,u[j-1],corr,left=self.F.sq(self.m))
                        self.gate_word(other,corr,delta)
                        self.product_phase(g,u[j-1],self.measure(corr),left=self.F.sq(self.m))
                    for a,b in zip(u,v):
                        self.gate_word(other,b,a)
                    self.cx(stopped,u[0][0])
                    self.solve_symbol(j,u,h,delta)
                    self.cx(stopped,u[0][0])
                    for a,b in zip(u,v):
                        self.gate_word(other,b,a)
                    # delta is consumed below via its original defining equation.
                    with self.reciprocal(u[j]) as g:
                        corr = self.alloc()
                        self.product(g,u[j-1],corr,left=self.F.sq(self.m))
                        self.gate_word(other,corr,delta)
                        self.product_phase(g,u[j-1],self.measure(corr),left=self.F.sq(self.m))
                self.x(z)
            self.x(z)

    def retreat(self,j,new,old,h,delayed):
        self.tag('backward recurrence')
        u,v = old,new[:-2]
        second,top = new[-2:]
        self.orient(u,v+[second],top)
        self.divide_step(u,v,top,second)
        self.tag('reconstruction')
        with self.zero(u[j]) as z:
            delta = self.alloc()
            with self.reciprocal(top) as inv:
                self.add(inv,delta)
            self.gate_word(z,second,delta)
            self.restore_symbol(j,u,v,h,z,delta)
            self.zvec(h[j],delayed)
            self.toggle_second(u,h,j,z,delta,top,self.measure(second),True)
            self.toggle_top(u,z,delta,self.measure(top),True)
            mask = self.measure(delta)
            for i,a in enumerate(u):
                self.product_phase(a,h[j+i],mask)
            self.completed_delta(u,z,h[j],mask,True)
        return u,v

    def phase_point(self, even, odd, prev, j):
        # No HMR result produced at a point is live past that point.
        bit_checkpoint=self.bits
        self.tag('Chien root test')
        self.add(odd,even)
        with self.zero(even) as root:
            self.tag('residue denominator')
            tmp = self.alloc()
            self.product(odd,prev,tmp)
            self.tag('residue phase')
            self.residue_sign(tmp,root,list(range(j*self.m,(j+1)*self.m)))
            self.product_phase(odd,prev,self.measure(tmp))
        self.add(odd,even)
        if getattr(self,'reuse_point_bits',True):
            self.bits=bit_checkpoint

    def slow_search(self,u,v):
        for j in range(self.F.n):
            s = [self.alloc() for _ in range(3)]
            contributions = []
            for poly,k in [(u,0),(v,2)]:
                for i,a in enumerate(poly):
                    b = s[i%2 if k==0 else k]
                    c = lin(self.F.to_internal,self.F.exp[(i*j)%self.F.n])
                    cols = [self.F.mul(c,x) for x in basis(self.m)]
                    self.linear(a,b,cols)
                    contributions.append((a,b,cols))
            self.phase_point(*s,j)
            for a,b,cols in contributions:
                self.linear(a,b,cols)
            for a in s:
                self.release(a)

    def run(self, fast=True):
        h = self.begin()
        u = [self.alloc()]
        self.x(u[0][0])
        v = []
        masks = []
        for j in range(self.t):
            u,v,b = self.advance(j,u,v,h)
            masks.append(b)
        if fast and self.m==12 and self.t>=18:
            self.fast_search(u,v)
        else:
            self.slow_search(u,v)
        for j in reversed(range(self.t)):
            u,v = self.retreat(j,u,v,h,masks[j])
        self.x(u[0][0])
        self.release(u[0])
        self.finish(h)


    def fft3(self, a,b,c):
        # omega = 8 in the GF(4) subfield (u^2+u+1=0).
        self.add(c,b)
        self.add(a,c)
        self.linear(b,c,[self.F.mul(8,x) for x in basis(self.m)])
        self.add(b,a)
        self.add(c,b)
        return a,c,b

    def ifft3(self, y,z,w):
        self.add(z,w)
        self.add(w,y)
        self.linear(w,z,[self.F.mul(8,x) for x in basis(self.m)])
        self.add(y,z)
        self.add(z,w)

    @contextmanager
    def dft9(self, row, eta):
        """Fold powers modulo nine. The first nine words double as DFT space."""
        a=[None]*9
        for i,q in row:
            if a[i%9] is None:
                a[i%9]=q
            else:
                self.add(q,a[i%9])
        assert all(q is not None for q in a)
        for k in range(3):
            a[k::3] = self.fft3(*a[k::3])
        nets=[]
        for i in [4,5,7,8]:
            power=(i//3)*(i%3)
            z=lin(self.F.to_internal,self.F.exp[power*eta])
            a[i],edges=linear_network([self.F.mul(z,x) for x in basis(self.m)],a[i])
            self.network(edges)
            nets.append((i,edges))
        out = [None]*9
        for k in range(3):
            out[k::3] = self.fft3(*a[3*k:3*k+3])
        yield out
        for k in range(3):
            self.ifft3(*out[k::3])
        for _,edges in reversed(nets):
            self.network(edges,rev=True)
        # Reconstruct the wire permutation at the output of the first fft3.
        orig=[None]*9
        for i,q in row:
            if orig[i%9] is None:
                orig[i%9]=q
        for k in range(3):
            self.ifft3(orig[k],orig[k+6],orig[k+3])
        for i,q in reversed(row):
            if q != orig[i%9]:
                self.add(q,orig[i%9])

    def fast_search(self,u,v):
        eta=self.F.n//9
        assert lin(self.F.to_internal,self.F.exp[eta*3])==8
        scale={}
        for stride in (1,1-eta):
            for i in range(1,len(u)):
                z=lin(self.F.to_internal,self.F.exp[(stride*i)%self.F.n])
                scale[stride,i]=[self.F.mul(z,x) for x in basis(self.m)]
        for j in range(eta):
            with (self.dft9(list(enumerate(u))[::2],eta) as even,
                  self.dft9(list(enumerate(u))[1::2],eta) as odd,
                  self.dft9(list(enumerate(v)),eta) as prev):
                for i in range(9):
                    self.phase_point(even[i],odd[i],prev[i],j+i*eta)
            stride=1 if j<eta-1 else 1-eta
            for poly in (u,v):
                for i in range(1,len(poly)):
                    poly[i],net=linear_network(scale[stride,i],poly[i])
                    self.network(net)


def build(m,t,path,**options):
    import hashlib
    import kickmix as km
    import time
    p=Path(path)
    start=time.perf_counter()
    from lookahead import Lookahead
    from optimized import Packed
    cls=Packed if options.pop('packed',True) else (Lookahead if options.pop('lookahead',True) else Decoder)
    options.pop('lookahead',None)
    if cls is Packed and options.pop('slim',True):
        from slim import Slim
        cls=Slim
    options.pop('slim',None)
    with p.with_suffix('.kmx').open('w',encoding='ascii',buffering=8<<20) as f:
        d=cls(m,t,f.write,**options)
        d.late_mask=cls in (Decoder,Lookahead)
        d.reuse_point_bits=cls not in (Decoder,Lookahead,Packed)
        d.run()
    print('Emitted',p,round(time.perf_counter()-start,2),d.peak,d.bits,d.cost,d.peak_log,flush=True)
    c=km.Circuit(p.with_suffix('.kmx').read_text(encoding="ascii"))
    stat=c.operation_statistics()
    assert c.num_qubits==d.peak and stat.num_toffoli_like==sum(d.cost.values())
    assert stat.num_t_like==stat.num_z_pow()==0
    kmb=p.with_suffix('.kmb')
    c.to_file(kmb,format='kmb')
    assert km.Circuit.from_file(kmb)==c
    with kmb.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    result=dict(m=m,t=t,Q_peak=c.num_qubits,N_Toffoli=stat.num_toffoli_like,N_T=stat.num_t_like,
                instructions=len(c),bits=c.num_bits,sha256=digest,by_stage=d.cost,
                peak_by_stage=d.peak_log,bytes_kmb=kmb.stat().st_size,
                bytes_kmx=p.with_suffix('.kmx').stat().st_size)
    print(result,round(time.perf_counter()-start,2),flush=True)
    return result


if __name__=='__main__':
    import argparse,json
    ap=argparse.ArgumentParser()
    ap.add_argument('--m',type=int,default=12)
    ap.add_argument('--t',type=int,default=35)
    ap.add_argument('--out',default='dqi_astra')
    ap.add_argument('--prune-repair',action='store_true')
    ap.add_argument('--linear-only',action='store_true')
    ap.add_argument('--unfused',action='store_true')
    ap.add_argument('--pair-recovery',action='store_true')
    args=ap.parse_args()
    res=build(args.m,args.t,args.out,repair=not args.prune_repair,lookahead=not args.linear_only,packed=not(args.linear_only or args.unfused),slim=not args.pair_recovery)
    Path(args.out+'.build.json').write_text(json.dumps(res,indent=2)+'\n')

