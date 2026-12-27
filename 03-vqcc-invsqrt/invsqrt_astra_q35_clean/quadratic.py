# SPDX-License-Identifier: Apache-2.0
"""Minimize XORs of products on reachable carry signatures at qhdl windows."""
import json,sys,os,itertools
from pathlib import Path
import numpy as np
from rotation_lp import ROOT,B
def affine_space(columns,y):
    base={}
    null=[]
    for j,x in enumerate(columns):
        rep=1<<j
        while x:
            k=x.bit_length()-1
            if k not in base:
                base[k]=(x,rep)
                break
            v,g=base[k]; x^=v; rep^=g
        if not x:null.append(rep)
    a=0
    while y:
        k=y.bit_length()-1
        if k not in base:return None,null
        v,g=base[k]; y^=v;a^=g
    return a,null
def bits(v):
    while v:
        t=v&-v;yield t.bit_length()-1
        v^=t
def rank_decomp(g,n,pairs):
    # Polar elimination over F_2. Track diagonal terms as a linear remainder.
    row=[0]*n
    for i in bits(g>>(n+1)):
        a,b=pairs[i];row[a]|=1<<b;row[b]|=1<<a
    terms=[]
    lin=(g>>1)&((1<<n)-1)
    for i in range(n):
        if not row[i]:continue
        j=(row[i]&-row[i]).bit_length()-1
        u,v=row[i],row[j]
        terms.append((u,v))
        lin^=u&v
        for a in bits(u):row[a]^=v
        for a in bits(v):row[a]^=u
    return terms,lin,g&1
def fit_quad(X,y,nterms,max_space=17):
    n=len(X)
    pairs=list(itertools.combinations(range(n),2))
    basis=[(1<<len(y))-1]+[int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little') for v in X]
    basis.extend([basis[i+1]&basis[j+1] for i,j in pairs])
    target=int.from_bytes(np.packbits(y,bitorder='little').tobytes(),'little')
    a,ns=affine_space(basis,target)
    if a is None:return [],len(ns),None
    best=nterms
    ans=None
    for t in range(1<<min(max_space,len(ns))):
        if t:a^=ns[(t&-t).bit_length()-1]
        decomp=rank_decomp(a,n,pairs)
        if len(decomp[0])<best:
            ans=decomp;best=len(decomp[0])
            if best<2:break
    return ans,len(ns),best

WINS=[(6983,6997),(9888,9916),(13582,13610),(14280,14297),(9990,10001)]
def controls(ops,lo,hi):
    iCC=[i for i in range(lo,hi) if ops[i].code==B.C_CCX]
    if len(iCC)<2:return None
    t=ops[iCC[0]].q[2]
    if any(ops[i].q[2]!=t for i in iCC):return None
    if any(o.code not in (B.C_X,B.C_CX,B.C_CCX) or o.cond>=0 or t in o.q[:-1] for o in ops[lo:hi]):return None
    return t,sorted({w for o in ops[lo:hi] for w in o.q if w!=t}),len(iCC)
def scan(path,go=True):
    ops,hdr,xq=B.parse_kmx(path)
    n=max(max(o.q,default=0) for o in ops)+1
    wins=list(WINS) if 'narrow' in str(path) else []
    # Maximal runs of independent updates to the same target, transparent to affine frames.
    gates=[i for i,o in enumerate(ops) if o.code==B.C_CCX and o.cond<0]
    for i,j in enumerate(gates):
        for k in gates[i+1:i+4]:
            if k-j>115 or controls(ops,j,k+1) is None:break
            if (j,k+1) not in wins:wins.append((j,k+1))
    sim=B.BitSim(ops,num_qubits=n,x_qubits=xq,rows=None if go else np.r_[np.arange(1,16385),np.random.default_rng(42).integers(1,B.MAX_X+1,100000)])
    best=[]
    for i,j in sorted(set(wins)):
        dec=controls(ops,i,j)
        if dec is None or i<sim.pos:continue
        t,src,count=dec
        if len(src)>15:continue
        sim.run(stop=i)
        # Commuting affine frames leave the target outside the cone of their controls.
        X=np.array([B.unpack_bits(sim.q[q],sim.n) for q in src],dtype=np.uint8)
        before=sim.q[t].copy()
        sav=sim.q.copy()
        sim.run(stop=j)
        y=B.unpack_bits(sim.q[t]^before,sim.n)
        sim.q[:]=sav
        sim.pos=i
        key=np.zeros(sim.n,dtype=np.uint32)
        for v in X:
            key*=2;key+=v
        key*=2;key+=y
        ks=np.flatnonzero(np.bincount(key))
        XX=np.array([(ks>>(len(src)-w))&1 for w in range(len(src))],np.uint8)
        yy=(ks&1).astype(np.uint8)
        result,nullity,r=fit_quad(XX,yy,count)
        print(i,j,t,src,'patterns',len(ks),'nullity',nullity,'rank',r,'decomp',result,flush=True)
        if result is not None and r is not None and r<count:
            prods,lin,c=result
            vec=np.full(len(ks),c,dtype=np.uint8)
            for k in bits(lin):vec^=XX[k]
            for a,b in prods:vec^=np.bitwise_xor.reduce(XX[list(bits(a))],axis=0)&np.bitwise_xor.reduce(XX[list(bits(b))],axis=0)
            assert np.array_equal(vec,yy)
            best.append(dict(lo=i,hi=j,target=t,src=src,products=prods,linear=lin,constant=c,delta=count-r,patterns=len(ks)))
    print('hits',best,flush=True)
    (ROOT/'analysis'/('quad_'+path.stem+('' if go else '_sample')+'.json')).write_text(json.dumps(best,indent=2))
if __name__=='__main__': scan(Path(sys.argv[1]),'--sample' not in sys.argv)
