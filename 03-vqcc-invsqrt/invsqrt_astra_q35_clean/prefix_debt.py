# SPDX-License-Identifier: Apache-2.0
from temporal import *
def try_prefix(path):
    ops,hdr,xq=B.parse_kmx(path)
    candidates=[d for d in debts(ops) if len(d[2])>=2]
    rr=np.unique(np.r_[np.arange(1,1025),np.random.default_rng(77).integers(1,B.MAX_X+1,6144)])
    nq=max(max(op.q,default=0) for op in ops)+1
    s=B.BitSim(ops,num_qubits=nq,x_qubits=xq,rows=rr)
    r=B.BitSim(ops,num_qubits=nq,x_qubits=xq,rows=rr,outcome=912)
    snap={}
    cc=list(cuts(ops))
    want=set()
    for b,h,ts,last in candidates:
        want.update((h,h+1))
        want.update([x for x in cc if x>last][:28])
    for i in sorted(want):
        s.run(stop=i);r.run(stop=i)
        snap[i]=[int.from_bytes(x.tobytes(),'little') if np.array_equal(x,y) else None for x,y in zip(s.q,r.q)]
    mask=(1<<len(rr))-1
    hits=[]
    for b,h,ts,last in candidates:
        v=snap[h][ops[h].q[0]]
        if not v: continue
        t=B.BitSim(ops,num_qubits=nq,x_qubits=xq,rows=rr)
        for k,w in enumerate(snap[h+1]):
            t.q[k]=np.frombuffer((w or 0).to_bytes(8*t.W,'little'),np.uint64)
        t.pos=h+1;t.bits[b]=t.valid.copy()
        p=ts[-1]
        t.run(stop=p)
        products=[ops[j].q[-1] for j in ts[:-1] if ops[j].code==B.C_CCX]
        if not products:continue
        cols={};piv={}
        def add(f,i,t):
            if not f or f in cols:return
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
        cands=[h+1,p]+[x for x in cc if x>last][:28]
        for j,i in enumerate(cands):
            q=snap[i] if j!=1 else [int.from_bytes(x.tobytes(),'little') for x in t.q]
            allowed=[k for k,vv in enumerate(q) if vv]
            news=allowed if j<3 else [ops[i-1].q[-1]]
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
    (ROOT/'analysis'/('prefix_'+path.stem+'.json')).write_text(json.dumps(hits,indent=2))
if __name__=='__main__':try_prefix(Path(sys.argv[1]))
