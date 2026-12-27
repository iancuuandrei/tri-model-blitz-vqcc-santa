# SPDX-License-Identifier: Apache-2.0
"""Fully materialized alternative for a 32 x 39 high/low rectangle.
Only the first three cells of row 38 constrain its completion."""
from linear import *
from support38 import fmt
from archive import dump
from emit import emit,prove
from kmb import Circuit
def split(w,k,dest):
    data=targets(w,k)
    def low(y):return (y*sum(1<<(32*h)for h in range(39)))&ALL
    def high(x):return sum(0xffffffff<<(32*h)for h in bits(x))&ALL
    R=data.copy()
    addr=[pack((np.arange(A)>>i)&1) for i in range(11)]
    q={128:ALL,**dict(enumerate(addr))}
    gates=[]
    for base,num in ((0,32),(5,39)):
        loc={1<<j:base+j for j in range(5 if base==0 else 6)}
        for m in sorted(range(1,num),key=int.bit_count):
            if m in loc:continue
            u,v=loc[m&-m],loc[m&(m-1)]
            i=46+len(gates);loc[m]=i;q[i]=q[u]&q[v]
            gates.append(fmt(1<<u,1<<v,i))
    B={}
    for i,x in q.items():assert add(B,x,1<<i) is None
    cols=[];labels=[];sp={}
    for j,x in enumerate(data):
        ref=x&0xffffffff
        def row(i):
            v=((x>>(32*i))&0xffffffff)^ref
            return v^(-(v&1)&0xffffffff)
        u=sum(row(i)<<(32*(i-1))for i in range(1,38))|((row(38)&6)<<(32*37))
        z=add(sp,u,1<<len(cols))
        if z is None:labels.append(1<<j);cols.append(u)
        else:
            for i in bits(z^(1<<len(cols))):labels[i]|=1<<j
    ops=['plan 1','sel 11','words 5 7','scratch '+str(len(gates)),*gates]
    ranks=[]
    for col,f in zip(cols,labels):
        rows=[(col>>(32*j))&0xffffffff for j in range(38)]
        m=solve(span([x&6 for x in rows[:-1]]),rows[-1])
        if m is not None:rows[-1]=mul(m,rows[:-1])
        basis=[];S={}
        for y in rows:
            if add(S,y,1<<len(basis)) is None:basis.append(y)
        masks=[solve(S,y)for y in rows];ranks.append(len(basis))
        G=[sum(((m>>i)&1)<<(j+1) for j,m in enumerate(masks))for i in range(len(basis))]
        if len(basis)%2:basis.append(0);G.append(0)
        for i in range(0,len(basis),2):
            x=low(basis[i])^high(G[i+1]); y=low(basis[i+1])^high(G[i])
            first=next(bits(f))
            ops.append(fmt(solve(B,x),solve(B,y),11+first,(f^(1<<first))<<11))
            for v in bits(f):R[v]^=x&y
    for j,x in enumerate(R):
        m=solve(B,x);assert m is not None
        if m:ops.append(f'l {11+j} '+('~ 'if m>>128 else '')+'= '+' '.join(str(i)for i in bits(m&((1<<128)-1))))
    ops.extend('e '+str(i)for i in range(45+len(gates),45,-1))
    path=dest/f'split{k}.plan';path.write_text('\n'.join(ops)+'\n')
    obj=path.with_suffix('.kmb');obj.write_bytes(emit(path))
    delta=w[:,k*5:k*5+5]^(w[:,k*5-5:k*5] if k else 0)
    r=prove(Circuit.from_file(obj),delta)
    assert r['ccx']==len(gates)+sum((v+1)//2 for v in ranks)
    return dict(k=k,cache=len(gates),ranks=ranks,**r)
def run(source,name):
    dest=Path(name);dest.mkdir(exist_ok=True)
    w=np.load(source)['angle_words'];out=[]
    for k in range(15):
        r=split(w,k,dest);out.append(r);print(k,r['ccx'],r['qubits'],flush=True)
    dump(dest/'results.json',dict(rows=out,ccx_pass=sum(x['ccx'] for x in out)))
if __name__=='__main__':run(*sys.argv[1:])