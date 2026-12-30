# SPDX-License-Identifier: Apache-2.0
"""Full XOR ROM. Two mixed terms per Toffoli with ANF side corrections.

Circuit building, clean fan-out and the proof protocol adapt the Astra
strict source. All mixed controls are synthesized anew from our angle words.
"""
from pathlib import Path
import numpy as np
from rank import cols,reduce_basis,deltas
import kickmix as km
import hashlib,json,sys
def ones(x):
    while x:
        k=(x&-x).bit_length()-1
        yield k
        x^=1<<k
def mobius(v,k):
    for j in range(k):
        for a in range(len(v)):
            if (a>>j)&1:v[a]^=v[a^(1<<j)]
    return v
def anf(x,extended=False):
    # Mobius transform of 64 truth values in parallel
    if extended:
        # The fifth 16-entry sector has only the extra indicator as its
        # nonconstant sector label. Its coefficients subtract sector zero.
        return anf(x&((1<<64)-1))+[64+j for j in anf((x>>64)^(x&65535)) if j<16]
    for j,m in enumerate([0x5555555555555555,0x3333333333333333,0x0f0f0f0f0f0f0f0f,
                          0x00ff00ff00ff00ff,0x0000ffff0000ffff,0x00000000ffffffff]):
        x^=(x&m)<<(1<<j)
    return list(ones(x))
class Emit:
    def __init__(self,b):
        self.b=b
        self.first=11+5*b
        builder=km.CircuitBuilder()
        builder.create_quantum_register(11,'selection')
        for q in range(5):builder.create_quantum_register(b,f'word_{q}')
        builder.alloc_qubits(128-self.first)
        self.lines=[str(builder.finish_circuit()).strip()]
        self.spare=list(range(127,self.first-1,-1))
        self.temp=self.spare.pop()
        self.parents={}
        self.mid=0
        self.count=0
        self.H={1<<k:k for k in range(6)}
        self.L={1<<k:k+6 for k in range(5)}
    def gate(self,op,*qs):
        self.lines.append(op+''.join(f' q{q}' for q in qs))
        if op=='CCX':self.count+=1
    def clear(self,q,x,y):
        self.lines.extend((f'HMR q{q} b{self.mid}',f'CZ q{x} q{y} if b{self.mid}'))
        self.mid+=1
    def build(self,table,k):
        if k not in table:
            bit=1<<(k.bit_length()-1)
            l,r=table[bit],table[k-bit]
            t=self.spare.pop()
            self.gate('CCX',l,r,t)
            self.parents[t]=(l,r)
            table[k]=t
    def erase(self,table,k):
        if k.bit_count()==1:return
        t=table.pop(k)
        self.clear(t,*self.parents.pop(t))
        self.spare.append(t)
    def product(self,i,j,A,B,fan):
        if not (A or B):return
        x=self.L[i]
        y=self.L[j]
        left=anf(B,64 in self.H)
        right=anf(A,64 in self.H)
        for k in left:self.gate('CX',self.H[k],x)
        for k in right:self.gate('CX',self.H[k],y)
        if len(fan)==1:self.gate('CCX',x,y,11+fan[0])
        else:
            self.gate('CCX',x,y,self.temp)
            for k in fan:self.gate('CX',self.temp,11+k)
            self.clear(self.temp,x,y)
        for k in reversed(right):self.gate('CX',self.H[k],y)
        for k in reversed(left):self.gate('CX',self.H[k],x)
    def unpaired(self,i,A,fan):
        # A nonzero high form with one fixed low control.
        if not A:return
        h=anf(A)
        x=self.L[i]
        y=self.H[h[0]]
        for k in h[1:]:self.gate('CX',self.H[k],y)
        if len(fan)==1:self.gate('CCX',x,y,11+fan[0])
        else:
            self.gate('CCX',x,y,self.temp)
            for k in fan:self.gate('CX',self.temp,11+k)
            self.clear(self.temp,x,y)
        for k in reversed(h[1:]):self.gate('CX',self.H[k],y)
    def solve(self,d):
        assert len(d)>1024 and len(d)<=2048
        K=(len(d)+63)//64
        mask=(1<<64)-1
        allcols=cols(d,self.b)
        H=[];L=[];mix=[]
        for truth in allcols:
            co=mobius([(truth>>(64*j))&mask for j in range(K)],5)
            H.append(co[0])
            L.append([int(x&1) if j else 0 for j,x in enumerate(co)])
            mix.append([int(x^(mask if x&1 else 0)) if j else 0 for j,x in enumerate(co)])
        basis,fans=reduce_basis([sum(x<<(64*j) for j,x in enumerate(row)) for row in mix])
        products=[]
        def record(i,j,X,Y,fan):
            if not (X or Y):return
            products.append((i,j,X,Y,fan))
            for z in fan:
                H[z]^=X&Y
                if j and (i|j)<K:L[z][i|j]^=1
        # Reserve one common low direction for a joint product across
        # two odd-length rows, then split the two even-length remainders.
        start=1
        if K%2==0:
            start=4
            for z in range(0,len(basis)-1,2):
                v,m=basis[z:z+2]
                f,g=fans[z:z+2]
                a,c=mix[v],mix[m]
                both=sorted(set(f)^set(g))
                record(1,2,a[1],c[2],both)
                record(2,3,a[2]^c[2],a[3],f)
                record(1,3,c[1]^a[1],c[3],g)
            if len(basis)%2:
                m=basis[-1]
                record(1,2,mix[m][1],mix[m][2],fans[-1])
                record(3,0,mix[m][3],0,fans[-1])
        for i in range(start,K,2):
            for m,fan in zip(basis,fans):
                record(i,i+1,mix[m][i],mix[m][i+1],fan)
        for k in range(1,64):self.build(self.H,k)
        for k in range(1,16):self.build(self.L,k)
        for z,h in enumerate(H):
            for k in anf(h):
                if k:self.gate('CX',self.H[k],11+z)
                else:self.gate('X',11+z)
        def low(k):
            for col,s in enumerate(L):
                if s[k]:self.gate('CX',self.L[k],11+col)
        for k in range(1,16):low(k)
        # Products are grouped by their low pair. Keep the four-bit
        # algebra resident and recycle all the x4 times low monomials.
        current=set()
        seen=set()
        for i,j,X,Y,f in products:
            needed={z for z in (i,j) if z>=16}
            for k in sorted(current-needed):self.erase(self.L,k)
            for k in sorted(needed-current):
                self.build(self.L,k)
                if k not in seen:low(k);seen.add(k)
            current=needed
            if j:self.product(i,j,X,Y,f)
            else:self.unpaired(i,X,f)
        for k in sorted(current):self.erase(self.L,k)
        for k in range(16,K):
            if k not in seen:self.build(self.L,k);low(k);self.erase(self.L,k)
        for k in reversed(range(1,16)):self.erase(self.L,k)
        for k in reversed(range(1,64)):self.erase(self.H,k)
        assert not self.parents
        return km.Circuit('\n'.join(self.lines)),len(basis)
def compile_all(folder,layout='auto'):
    assert layout in ('auto','plain')
    folder=Path(folder)
    data=np.load(folder/'submission.npz')
    b=int(data['brot'])
    out=[]
    for k,d in enumerate(deltas(data['angle_words'])):
        if len(d)==1666 and b==8 and layout=='auto':
            from pack80 import Pack80
            builder=Pack80(b)
        else:
            builder=Emit(b)
        cir,rank=builder.solve(d)
        file=folder/f'angle_k_{k}.kmb'
        cir.to_file(file,format='kmb')
        row=dict(k=k,ccx=builder.count,rank=rank,qubits=cir.num_qubits,ops=len(cir),
                 sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        out.append(row)
        print(row,flush=True)
    stats=dict(ccx=sum(q['ccx'] for q in out),rank=sum(q['rank'] for q in out),loaders=out)
    print('CCX and mixed rank',stats['ccx'],stats['rank'],flush=True)
    Path(str(folder)+'.compile.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':compile_all(*sys.argv[1:])
