# SPDX-License-Identifier: Apache-2.0
"""Steer an independent prefix and evict only after writing it.
No alignment to an interpolated bank code is required. Reverse purification
uses products of a growing sequence of surviving XOR combinations."""
from codesign import *

def quadratic(S):
    basis=Lin();terms=[]
    for q,x in S.items():
        for r,y in S.items():
            if r>q:continue
            t=tuple(s for s in sorted({q,r}) if s!=128)
            if basis.add(x&y,1<<len(terms)):terms.append(t)
    return basis,terms

def combo(e,live):
    B={q:v for q,v in live.items() if q<11 or q==128}
    rest={q:v for q,v in live.items() if 46<=q<128}
    made=[];hist=[]
    while rest:
        S,terms=quadratic(B);step=1<<len(terms)
        for q,x in rest.items():
            v,m=S.reduce(x,(1<<q)*step)
            if v:S.add(v,m);continue
            ctrl=m//step
            assert ctrl>>q&1
            rest.pop(q)
            for i in each(ctrl^(1<<q)):
                e.ops.append(('CX',i,q));x^=rest[i]
            B[q]=x;hist.append(ctrl.bit_count())
            made.append((q,[terms[j] for j in each(m%step)]))
            break
        else:raise ArithmeticError('no quadratic release combination')
    for q,terms in reversed(made):e.measure(q,terms)
    return hist

class Window(Banks):
    def __init__(self,e,H,seed):
        self.H=H;self.e=e;self.rng=random.Random(seed)
        self.live={128:(1<<H)-1};self.pure=Lin();self.birth=[];self.prot={0:128}
        self.misses=0;self.steering_calls=0;self.moves=0
        self.log=[];self.extra=0;self.first=[]
        for k in range(7):
            self.live[k+4]=mon(1<<k,H);self.prot[1<<k]=k+4
        for q,x in self.live.items():self.record(q,x)
        self.fixed=8;self.refresh()
    def repair(self,t,x):
        S,terms=quadratic(dict(list(self.live.items())[:25]))
        self.e.measure(t,[terms[j] for j in each(S.solve(x))])
    def prime(self,size,wants):
        span=Lin((x,0) for x in self.live.values())
        chosen=[]
        for x in wants:
            if len(span)>=size:break
            if span.add(x):chosen.append(x)
        while len(self.live)<size:
            pair=self.seek(more=chosen,trials=2400 if len(self.live)<16 else 300)
            if pair is None:
                # A starter direction can sit outside the requested span.
                # This is explicitly counted and consumes a live slot.
                u,v=self.rng.sample(list(self.live)[1:],2)
                pair=1<<u,1<<v,self.live[u]&self.live[v]
                if not self.S.reduce(pair[2])[0]:continue
                self.extra+=1
            self.create(pair,'window_start')
        self.first=[bool(self.S.reduce(x)[0]) for x in wants]
    def finish(self,high):
        for x in high:
            if self.pure.reduce(x)[0]:
                if not self.e.free:self.evict([])
                pair=self.seek(goal=x)
                assert pair
                self.create(pair,'pure')
        additions={}
        for i,x in enumerate(high):
            for j in each(self.pure.solve(x)):
                additions[j]=additions.get(j,0)^(1<<i)
        while True:
            start=len(self.e.ops)
            try:
                self.hist=combo(self.e,self.live)
                break
            except ArithmeticError:
                del self.e.ops[start:]
                if not self.e.free:raise
                # A fresh quadratic breaks a stalled reverse schedule.
                pair=None
                for i in range(7):
                    for j in range(i):
                        x=self.live[i+4]&self.live[j+4]
                        if self.S.reduce(x)[0]:
                            pair=1<<(i+4),1<<(j+4),x
                            break
                    if pair:break
                if not pair:raise
                self.create(pair,"repair_bridge")
        for j in sorted(additions,reverse=True):
            i,q=self.birth[j]
            self.e.ops[i:i]=broadcast(1<<q,additions[j])
        assert len(self.e.free)==82

def window_compile(t,coords,seed=108):
    e=Emit();b=Window(e,max(x.bit_length() for r in t for x in r),seed)
    g=factor(t);high=[r[0] for r in t]
    assert len(coords)%2==0 and set(coords).issuperset(i for r,o in g for i,x in enumerate(r) if i and x)
    w,stack=wires(e,by_degree(i for i in coords if i.bit_count()>1))
    # Keep product spill local by pairing monomials within the allowed set.
    def matching(a):
        if not a:return []
        for j in a[1:]:
            if a[0]|j not in w:continue
            rest=matching([x for x in a[1:] if x!=j])
            if rest!=None:return [(a[0],j)]+rest
    matched=matching(coords);assert matched
    plan=[(r[a],r[c],a,c,o) for r,o in g for a,c in matched]
    wants=[h for x,y,*_ in plan for h in (x,y)]
    b.prime(len(b.live)+len(e.free),wants)
    start_dim=len(b.live)
    for i,(x,y,a,c,out) in enumerate(plan):
        u,v=b.demand([x,y],wants[2*i+2:])
        e.gate(u^w[c],v^w[a],out<<11,'writes')
        accumulate(high,x&y,out);e.lin(w[a|c],out)
    close(e,stack);b.finish(high)
    return e,dict(active=len(g),low=coords,cache_dimension=start_dim,starter_junk=b.extra,
       refills=b.misses,steer_trials=b.steering_calls,eviction_cx=b.moves,combo_sizes=b.hist,
       missing_initial=b.first.index(True) if any(b.first) else len(b.first))

def projected(A,k,coords):
    p,n=source(A,k);t=tensor(p^n)
    for row in t:
        for i in range(1,16):
            if i not in coords:row[i]=0
    return t,p,p^decode(t,len(p)//16+1)[:A]
def try_window(t,c,seed=108,tries=3):
    best=10000
    for i in range(tries):
        try:e,m=window_compile(t,c,seed+i)
        except ArithmeticError:continue
        count=sum(e.stats.values())
        if count<best:
            best=count;winner=(e,m|dict(seed=seed+i))
        if count<=max(x.bit_length() for r in t for x in r)-8+len(c)-4+len(c)*m['active']//2:break
    if best==10000:raise RuntimeError("no valid window")
    return winner

def windows():
    log='window.jsonl'
    done={json.loads(x)['name'] for x in Path(log).read_text().splitlines()} if Path(log).exists() else set()
    for c in (M10,M12):
        for A in [1501,1588,1473]:
            for k in ([10,12,14] if c==M10 else [10]):
                name=f'window_{A}_B{k}_L{len(c)}'
                if name in done:continue
                t,p,n=projected(A,k,c)
                e,m=try_window(t,c)
                a,ref=source(A,k)
                m.update(unchanged_original_rows=int((~(n[:1473]^ref[:1473]).any(axis=1)).sum()),
                  unchanged_original_words=int(np.sum(ref[:1473]==n[:1473])),bits_changed=sum(int(x).bit_count() for x in (ref^n).flat))
                np.savez('circuits/'+name+'.npz',prev=p,nxt=n)
                def adaptive(_):return e,m
                run(name,adaptive,p,n,'N1final B'+str(k)+(' unmodified' if A==1473 and c==M12 else ' extended/projected'),log)
if __name__=='__main__':windows()


