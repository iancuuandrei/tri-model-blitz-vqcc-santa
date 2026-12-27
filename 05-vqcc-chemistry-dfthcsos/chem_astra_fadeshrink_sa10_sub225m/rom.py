# SPDX-License-Identifier: Apache-2.0
"""Exact 4|6 and 4|7 variable-precision full-XOR ROM. See METHOD.md."""
from rank import *
import kickmix as km
import hashlib,json
from collections import defaultdict

def ones(x):
    while x:
        k=(x&-x).bit_length()-1
        yield k
        x^=1<<k
def mob(v,bits):
    v=list(v)
    for bit in range(bits):
        s=1<<bit
        for j in range(len(v)):
            if j&s:v[j]^=v[j^s]
    return v
def highpoly(x,H):
    return sum(t<<j for j,t in enumerate(mob([(x>>h)&1 for h in range(H)],(H-1).bit_length())))
def mixed(d,b):
    # For each output write its polynomial in the low address, with
    # coefficients in the algebra of truth tables on the valid banks.
    A=len(d);H=(A+15)//16;allh=(1<<H)-1
    data=cols(d,b)
    tab=[]
    for val in data:
        tmp=[sum(((val>>(h*16+l))&1)<<h for h in range(H)) for l in range(16)]
        tab.append(mob(tmp,4))
    hi=[r[0] for r in tab]
    lo=[[int(x&1) if j else 0 for j,x in enumerate(r)] for r in tab]
    mix=[[x^(allh if x&1 else 0) if j else 0 for j,x in enumerate(r)] for r in tab]
    basis,fans=reduce_basis([sum(x<<(H*j) for j,x in enumerate(row)) for row in mix])
    pending=defaultdict(list)
    def mark(i,j,X,Y,fan):
        if not (X or Y):return
        if not X or not Y:
            if not X:i,j,X,Y=j,i,Y,0
            j=0
        pending[(i,j)].append((X,Y,fan))
        for z in fan:
            hi[z]^=X&Y
            if j:lo[z][i|j]^=1
    # For every two basis outputs, use three products for their first
    # three low directions. The shared product cancels its cross terms.
    for z in range(0,len(basis)-1,2):
        v,m=basis[z:z+2]
        f,g=fans[z:z+2]
        a,c=mix[v],mix[m]
        mark(1,2,a[1],c[2],sorted(set(f)^set(g)))
        mark(2,3,a[2]^c[2],a[3],f)
        mark(1,3,c[1]^a[1],c[3],g)
    if len(basis)%2:
        a=mix[basis[-1]]
        mark(1,2,a[1],a[2],fans[-1])
        mark(3,0,a[3],0,fans[-1])
    for i,j in [(4,15),(8,7),(5,13),(6,14),(9,11),(10,12)]:
        for v,f in zip(basis,fans):mark(i,j,mix[v][i],mix[v][j],f)
    return H,hi,lo,pending,len(basis)

class ROM:
    def __init__(self,b,A):
        self.b=b
        self.addr=(A-1).bit_length()
        assert self.addr in (10,11)
        self.first=self.addr+5*b
        self.H=(A+15)//16
        self.limit=min(128,self.first+(self.H-1-(self.addr-4))+12)
        self.spare=list(range(self.limit-1,self.first-1,-1))
        self.temp=self.spare.pop()
        self.parents={}
        self.mid=self.ccx=0
        self.L={1<<i:i for i in range(4)}
        self.G={1<<i:i+4 for i in range(self.addr-4)}
        self.lines=[]
    def op(self,g,*qs):
        self.lines.append(g+''.join(f' q{q}' for q in qs))
        self.ccx+=int(g=='CCX')
    def unand(self,q,x,y):
        self.lines.extend((f'HMR q{q} b{self.mid}',f'CZ q{x} q{y} if b{self.mid}'))
        self.mid+=1
    def add(self,tab,k,l=None):
        if k in tab:return
        if l is None:l=1<<(k.bit_length()-1)
        x,y=tab[l],tab[k^l]
        q=self.spare.pop()
        self.op('CCX',x,y,q)
        self.parents[q]=(x,y)
        tab[k]=q
    def erase(self,tab,k):
        if k.bit_count()==1:return
        q=tab.pop(k)
        self.unand(q,*self.parents.pop(q))
        self.spare.append(q)
    def with_low(self,i,j):
        # Stream at most two nonlinear low wires. 15 uses a 3-stage
        # product. Restore its evicted ancestor before erasing the middle.
        if (i,j)==(4,15) or (i,j)==(15,0):
            self.add(self.L,3)
            self.add(self.L,7)
            if len(self.spare)==0:self.erase(self.L,3)
            self.add(self.L,15)
            return
        if (i,j)==(9,11):
            self.add(self.L,9)
            self.add(self.L,11,2)
            return
        def need(k):
            if k and k not in self.L:
                need(k^(1<<(k.bit_length()-1)))
                self.add(self.L,k)
        need(i);need(j)
    def clean_low(self):
        if 15 in self.L:
            self.erase(self.L,15)
            if 3 not in self.L:self.add(self.L,3)
            self.erase(self.L,7)
        for k in sorted(list(self.L),reverse=True):self.erase(self.L,k)
    def prod(self,i,j,A,B,fan):
        x=self.L[i]
        p=list(ones(highpoly(A,self.H)))
        q=list(ones(highpoly(B,self.H)))
        assert 0 not in p and 0 not in q
        if j:y=self.L[j]
        else:y=self.G[p.pop(0)]
        for k in q:self.op('CX',self.G[k],x)
        for k in p:self.op('CX',self.G[k],y)
        if len(fan)==1:self.op('CCX',x,y,self.addr+fan[0])
        else:
            self.op('CCX',x,y,self.temp)
            for k in fan:self.op('CX',self.temp,self.addr+k)
            self.unand(self.temp,x,y)
        for k in reversed(p):self.op('CX',self.G[k],y)
        for k in reversed(q):self.op('CX',self.G[k],x)
    def build(self,d):
        H,hi,lo,work,rank=mixed(d,self.b)
        assert H==self.H
        for k in range(1,H):self.add(self.G,k)
        if len(self.spare)<2:raise ValueError('geometry needs smaller cache')
        for z,t in enumerate(hi):
            for k in ones(highpoly(t,H)):
                if k:self.op('CX',self.G[k],self.addr+z)
                else:self.op('X',self.addr+z)
        seen=set()
        def visit():
            for k in self.L:
                if k not in seen:
                    for z,row in enumerate(lo):
                        if row[k]:self.op('CX',self.L[k],self.addr+z)
                    seen.add(k)
        visit()
        for (i,j),terms in work.items():
            self.with_low(i,j)
            visit()
            for A,B,fan in terms:self.prod(i,j,A,B,fan)
            self.clean_low()
        for i in range(1,16):
            if i not in seen:
                self.with_low(i,0);visit();self.clean_low()
        for k in reversed(range(1,H)):self.erase(self.G,k)
        assert not self.parents and len(seen)==15
        cb=km.CircuitBuilder()
        cb.create_quantum_register(self.addr,'selection')
        for j in range(5):cb.create_quantum_register(self.b,f'word_{j}')
        width=1+max(int(z[1:]) for line in self.lines for z in line.split() if z.startswith('q'))
        width=max(self.first,width)
        cb.alloc_qubits(width-self.first)
        return km.Circuit(str(cb.finish_circuit()).strip()+'\n'+'\n'.join(self.lines)),rank
def compile_all(folder):
    folder=Path(folder)
    data=np.load(folder/'submission.npz')
    b=int(data['brot'])
    out=[]
    for k,d in enumerate(deltas(data['angle_words'])):
        from grouped import Grouped
        builder=Grouped(b,len(d))
        cir,rank=builder.build(d)
        file=folder/f'angle_k_{k}.kmb'
        cir.to_file(file,format='kmb')
        row=dict(k=k,ccx=builder.ccx,rank=rank,qubits=cir.num_qubits,ops=len(cir),
                 sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        out.append(row)
        print(row,flush=True)
    stats=dict(ccx=sum(q['ccx'] for q in out),rank=sum(q['rank'] for q in out),loaders=out)
    print('CCX and mixed rank',stats['ccx'],stats['rank'],flush=True)
    Path(str(folder)+'.compile.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':compile_all(sys.argv[1])
