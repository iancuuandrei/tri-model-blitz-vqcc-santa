# SPDX-License-Identifier: Apache-2.0
"""Search for deferred Clifford phase repairs across a sequence of carry cuts.
Builds on the R91 two-cut idea in the Apache-2.0 generator. Uses qhdl BitSim.
"""
from rotation_lp import *
from collections import defaultdict
from itertools import combinations
def debts(ops):
    owner={}
    hs={}
    depth=0
    depmap={}
    touched=defaultdict(list)
    stack=[]
    for i,o in enumerate(ops):
        depmap[i]=len(stack)
        if o.code==B.C_HMR and o.cond<0 and not stack:hs[o.bit]=i
        if o.code==B.C_PUSH:stack.append(o.cond)
        if o.code==B.C_POP:stack.pop()
        if o.cond>=0:touched[o.cond].append(i)
        if o.bit>=0 and o.code!=B.C_HMR:touched[o.bit].append(i)
        if o.code in B.TOFFOLI_LIKE:
            if o.cond>=0:owner.setdefault(o.cond,[]).append(i)
            elif stack:owner.setdefault(stack[0],[]).append(i)
    for k,I in owner.items():
        if k not in hs: continue
        if any(ops[i].code in (B.C_BINV,B.C_BST0,B.C_BST1) for i in touched[k]):continue
        if any(i<=hs[k] for i in touched[k]):continue
        yield k,hs[k],I,max(touched[k])
def cuts(ops):
    depth=0
    for i,o in enumerate(ops):
        if o.code==B.C_PUSH: depth+=1
        if o.code==B.C_POP:depth-=1
        if depth==0 and o.cond<0 and o.code in (B.C_CCX,B.C_CSWAP):yield i+1
def scan(path,limit=35):
    ops,hdr,xq=B.parse_kmx(path)
    candidates=list(debts(ops))
    print('candidates',len(candidates),[(k,h,len(t)) for k,h,t,l in candidates],flush=True)
    rr=np.unique(np.r_[np.arange(1,513),np.random.default_rng(77).integers(1,B.MAX_X+1,6656)])
    nq=max(max(op.q,default=0) for op in ops)+1
    s=B.BitSim(ops,num_qubits=nq,x_qubits=xq,rows=rr)
    r=B.BitSim(ops,num_qubits=nq,x_qubits=xq,rows=rr,outcome=912)
    snap={}
    cc=list(cuts(ops))
    want=set()
    for b,h,ts,last in candidates:
        want.update((h,h+1))
        want.update([x for x in cc if x>h+1][:limit])
    for i in sorted(want):
        s.run(stop=i)
        r.run(stop=i)
        snap[i]=[int.from_bytes(x.tobytes(),'little') if np.array_equal(x,y) else None for x,y in zip(s.q,r.q)]
    mask=(1<<len(rr))-1
    hits=[]
    for b,h,ts,last in sorted(candidates,key=lambda d:abs(d[0]-312)):
        v=snap[h][ops[h].q[0]]
        if not v: continue
        cols={}
        piv={}
        def add(f,i,t):
            if not f or f in cols: return
            rep=1<<len(cols)
            cols[f]=(i,t)
            while f:
                k=f.bit_length()
                if k not in piv:
                    piv[k]=(f,rep)
                    return
                p,r=piv[k];f^=p;rep^=r
        def repof(f):
            r=0
            while f:
                k=f.bit_length()
                if k not in piv:return None
                v,u=piv[k];f^=v;r^=u
            return r
        add(mask,h+1,[])
        cands=[h+1]+[x for x in cc if x>h+1][:limit]
        for j,i in enumerate(cands):
            q=snap[i]
            allowed=[k for k,vv in enumerate(q) if vv]
            news=allowed if not j else [ops[i-1].q[-1]]
            for k in news:
                if not q[k]: continue
                add(q[k],i,[k])
                for l in allowed:
                    if l!=k:add(q[k]&q[l],i,sorted([k,l]))
            ans=repof(v)
            if ans is not None:
                terms=[term for k,term in enumerate(cols.values()) if ans>>k&1]
                row=dict(bit=b,hmr=h,last=last,charges=ts,cuts=j,terms=terms,rank=len(piv))
                print('possible',b,h,len(ts),j,len(terms),len(piv),terms[:4],flush=True)
                hits.append(row)
                break
    print('hits',len(hits),flush=True)
    (ROOT/'analysis'/('temporal_'+path.stem+'.json')).write_text(json.dumps(hits,indent=2))
if __name__=='__main__':scan(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 35)
