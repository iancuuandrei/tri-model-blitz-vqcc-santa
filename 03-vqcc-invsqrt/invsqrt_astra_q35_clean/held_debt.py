# SPDX-License-Identifier: Apache-2.0
from temporal import *
def hold(path):
    ops,hdr,xq=B.parse_kmx(path)
    h=next(i for i,o in enumerate(ops) if o.bit==270 and o.code==B.C_HMR)
    other=next(i for i,o in enumerate(ops) if o.bit==271 and o.code==B.C_HMR)
    next38=next(i for i in range(h+1,len(ops)) if 38 in ops[i].q)
    print('held interval',h,other,next38,flush=True)
    rr=np.unique(np.r_[np.arange(1,1025),np.random.default_rng(108).integers(1,B.MAX_X+1,6144)])
    s=B.BitSim(ops,num_qubits=39,x_qubits=xq,rows=rr)
    s.run(stop=h)
    s.pos=h+1
    s.run(stop=other)
    v=int.from_bytes(s.q[36].tobytes(),'little')
    s.run(stop=other+1)
    orig=s.q.copy()
    body=[i for i in range(other+1,next38) if ops[i].code==B.C_CCX and ops[i].cond==271]
    print('repair',body,flush=True)
    future=[i for i in cuts(ops) if other<i<=next38]
    print('future',future[:10],len(future),flush=True)
    for count in range(len(body)):
        pos=(body[count] if count else other+1)
        s.q[:]=orig;s.pos=other+1;s.bits[271]=s.valid.copy()
        s.run(stop=pos)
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
        add((1<<len(rr))-1,other+1,[])
        for j,i in enumerate([pos]+future[:32]):
            if j:
                if j==1:
                    s.q[:]=orig;s.pos=other+1;s.bits[271]=np.zeros(s.W,np.uint64)
                s.run(stop=i)
            q=[int.from_bytes(w.tobytes(),'little') for w in s.q]
            news=range(39) if j<=1 else [ops[i-1].q[-1]]
            for k in news:
                add(q[k],i,[k])
                for l in range(39):
                    if l!=k:add(q[k]&q[l],i,sorted([k,l]))
            ans=repof(v)
            if ans is not None:
                terms=[term for k,term in enumerate(cols.values()) if ans>>k&1]
                row=dict(bit=271,hmr=other,cost=count,cuts=j,terms=terms,rank=len(piv))
                print('possible',row,flush=True)
                (ROOT/'analysis'/('held'+str(count)+'.json')).write_text(json.dumps(row,indent=2))
                break
        print('finished',count,flush=True)
if __name__=='__main__':hold(Path(sys.argv[1]))
