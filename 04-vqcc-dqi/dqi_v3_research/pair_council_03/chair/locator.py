# SPDX-License-Identifier: Apache-2.0
"""Explicit 17-stage cofactor chain. Only H and F_r and inverses have classical value implementations."""
import json,sys,time,ctypes as C,psutil
from collections import Counter
from functools import lru_cache
from dual import sha,base,old,inputs,directed,np
from interval import unpack,pack,call,Online16,markers16,read,norm,count,prior
from quad import step
from complement import module,Circuit
mul=module["fmul"]
def powers(x,m):
    v=[1]
    for _ in range(m):v.append(mul(v[-1],x))
    return v
@lru_cache(maxsize=None)
def plan(m):
    # Finite evaluations plus the leading coefficient. The infinity term is written first.
    alpha=[i for i in range(4096) if module["frob"](i,6)==i][:m]
    E=module["p_from_roots"](alpha)
    pairs=lambda v:[(i,a) for i,a in enumerate(v) if a]
    actions=[([(m-1,1)],pairs(E),[(m+1,1)])]
    for x in alpha:
        q,rem=module['p_divmod'](E,[x,1])
        assert rem==[0] or not any(rem)
        d=module['finv'](module['p_eval'](q,x))
        row=[mul(d,v) for v in q]
        actions.append((pairs(powers(x,m-1)),pairs(row),[(m,1)]+([(m+1,x)] if x else [])))
    # Check every F-basis tensor coefficient for both contractions, and triangular read/write order.
    tensors=np.zeros((2,m,m+1),np.uint16)
    for k,(A,B,Z) in enumerate(actions):
        assert not {j for j,v in Z}&{j for _,inputs,_ in actions[k:] for j,v in inputs}
        for i,u in A:
            for j,v in B:
                for t,w in Z:tensors[t-m,i,j]^=mul(w,mul(u,v))
    for j in (0,1):assert np.array_equal(tensors[j],np.eye(m,m+1,j,dtype=np.uint16))
    return actions
class Work(Circuit):
    def __init__(self,data,n,m):
        self.m=m
        # Positions r+2..36 and 37+m..69 are inactive placeholders for the already packed output.
        r=m+2
        super().__init__(data[:r+2]+[[0]*12 for i in range(37-r-2)]+data[r+2:]+[[0]*12 for i in range(33-m)],n,max_spare=36,hash_events=False)
        for i in [*range(r+2,37),*range(37+m,70)]:self.words[i]=None
    def output(self):
        m=self.m
        assert self.pending is None and self.spare==set(range(840,876))
        assert not any(self.v[840:])
        return [[self.v[j] for j in w] for w in self.words if w is not None]
    def unscale(self,back):
        m=self.m
        b,v,a,u=self.words[m:m+4];d=self.words[37:37+m]
        if m==1:
            for x,g in [(a,u),(b,v)]:
                self.add(x,d[0]);self.scale(d[0],[g],divide=not back);self.add(x,d[0])
            return
        self.add(a,d[-1])
        for j in range(m-2,-1,-1):self.product(a,0,d[j+1],0,target=d[j])
        self.scale(d[0],[u],divide=not back)
        self.add(b,d[-1])
        for j in range(m-2,0,-1):self.product(b,0,d[j+1],0,target=d[j])
        def toggle():
            self.add(b,a);self.product(a,0,d[1],0,target=d[0]);self.add(b,a)
        toggle();self.scale(d[0],[v],divide=not back);toggle()
        for j in range(1,m-1):self.product(b,0,d[j+1],0,target=d[j])
        self.add(b,d[-1])
        for j in range(m-1):self.product(a,0,d[j+1],0,target=d[j])
        self.add(a,d[-1])
    def update(self,x,g):
        if self.m==33:return self.run_moment_update_33(x,g)
        self.add(g,self.words[0])
        def visit(j,w,lo):
            for e in range(lo,5):
                k=j+(1<<e)
                if k>=self.m:break
                if k+(2<<e)<self.m:
                    z=self.product(x,e,w,0)
                    self.add(z,self.words[k]);visit(k,z,e+1)
                    self.product(x,e,w,0,erase=z)
                else:self.product(x,e,w,0,target=self.words[k])
        visit(0,g,0)
    def bulk(self,back):
        b,v,a,u=self.words[self.m:self.m+4]
        if back:self.update(b,v);self.update(a,u)
        self.unscale(back)
        if not back:self.update(a,u);self.update(b,v)
def gates(Q,n,m,back):
    # Local active array [S..., s,p, C...] <-> [S'..., b,v,a,u, C...].
    bills=[]
    def machine(data,bulk):
        t=Work(data,n,m)
        if bulk:t.bulk(back)
        else:t.run_tellegen_lagrange(plan(m),reverse=back)
        t.stage("nonlinear updates" if bulk else "joint contractions")
        bills.append(t.summary())
        return t.output()
    Q=machine(Q,back)
    packet=Q[m:m+4]
    out,b=step(packet if back else packet[2:]+packet[:2],n,back)
    bills.append(b)
    Q[m:m+4]=out[2:]+out[:2] if back else out
    Q=machine(Q,not back)
    total=sum((Counter(p['ops']) for p in bills),Counter())
    update=2328 if m==33 else 84*(m-1)
    expected=42*(m+1)+168*(m-1)+234+update+288+int(back)
    assert count(total)==expected and max(b['Q'] for b in bills)==876
    return Q,total
def main():
    fast="--fast" in sys.argv
    begin=time.monotonic()
    lib=C.CDLL(str(base/"tmp"/"locator.dll"));I,P=C.c_int,C.c_void_p
    lib.startS.argtypes=[I,P,P];lib.startD.argtypes=[I,P,P]
    lib.finishS.argtypes=[I,P,P,P];lib.splitD.argtypes=[I,I,P,P,P];lib.mergeD.argtypes=[I,I,P,P]
    x=directed() if fast else inputs()[:102440].copy()
    n=len(x);init=np.empty_like(x);D=np.empty((n,35),np.uint16)
    call(lib.startS,n,x,init);call(lib.startD,n,init,D)
    X,G=pack(x[:,:35]),pack(x[:,35:])
    if not fast:assert sha(x)==read(old/'RESULTS.json')['pair_sha256']
    active=pack(init[:,:35])+pack(D)
    pos=lambda i:68-2*i
    c=Online16(n);low=np.zeros(n,dtype=np.uint16)
    levels=[];cuts={};ops=Counter()
    for back in (False,True):
        if back:
            c.pop(active[0]);active[0],active[1]=active[1],active[0]
        for i in (reversed(range(0,34,2)) if back else range(0,34,2)):
            r=35-i;m=r-2
            group=range(0 if i==4 else i,i+2) if i>=4 else range(0)
            if back:
                for t in reversed(group):c.pop(active[pos(t)])
            assert c.live==sum(map(len,active))+len(c.marker)==(840 if i<6 else 855-3*i)
            if not back:
                oldD=unpack(active[r:2*r],n);q=np.empty_like(oldD)
                call(lib.splitD,n,r,oldD,low,q)
                cuts[r]=(sha(oldD),sha(q));active[r:2*r]=pack(q)
            else:
                chunk=active[:m]+active[2*m:2*m+4]+active[m:2*m]
                active[:2*r]=chunk
            a,o=gates(active[:2*r],n,m,back)
            ops.update(o)
            levels.append(dict(r=r,reverse=back,T=count(o),HMR=o["HMR"],Q=c.live+36,ops=dict(o)))
            if back:
                q=unpack(a[r:],n);oldD=np.empty_like(q)
                assert sha(q)==cuts[r][1]
                call(lib.mergeD,n,r,q,oldD);assert sha(oldD)==cuts[r][0]
                active[:2*r]=a[:r]+pack(oldD)
            else:
                assert a[m:m+4]==[X[i+1],G[i+1],X[i],G[i]]
                low=unpack([a[m]],n).ravel()
                active[:2*r]=a[:m]+a[m+4:]+a[m:m+4]
                for t in group:c.push(active[pos(t)])
            print("VERIFIED",r,"back" if back else "forward",count(o),o["HMR"],c.live,round(time.monotonic()-begin,1),flush=True)
        if not back:
            assert active[0]==G[34] and active[1]==X[34]
            active[0],active[1]=active[1],active[0]
            c.push(active[0])
            assert c.live==750 and c.marker==markers16(X,n)
            for i in range(35):assert active[pos(i):pos(i)+2]==[X[i][:8],G[i]]
            phase=read(old/"receipts"/"phase16.json")
            assert phase["cohorts"]==prior["cohorts"]
            assert phase["phase_errors"]==phase["restoration_errors"]==phase["unpaid_HMR"]==0
            assert phase["ledger"]["boundary_Q"]==750 and phase["ledger"]["peak_Q"]==876
            packops=norm(c.ops);c.ops.clear()
    assert c.live==840 and c.peak==867 and packops==norm(c.ops)
    assert active==pack(init[:,:35])+pack(D)
    end=np.empty_like(x);call(lib.finishS,n,unpack(active[35:],n),unpack(active[:35],n),end)
    assert np.array_equal(end,init)
    ops.update(packops);ops.update(packops)
    oldphase=norm(phase["ledger"]["ops"])
    assert count(oldphase)==19215 and count(packops)==861
    f=sum(l["T"] for l in levels if not l["reverse"]);b=sum(l["T"] for l in levels if l["reverse"])
    total=count(ops)+count(oldphase)
    assert (f,b,total)==(89910,89927,200774)
    print("VERIFIED",n,f,b,total,"HMR per replay",ops["HMR"],flush=True)
    if fast:return
    q=876
    rec=dict(VERIFIED=dict(scope="Classical H for converting moments and F_r for factoring only the locator. All 17 cofactor blocks and packing priced in both directions. Identical previously verified mask boundary reused.",
           shared_weighted=102400,directed=40,pair_sha256=sha(x),initial_sha256=sha(init),locator_sha256=sha(D),
           prices_per_half=[f,b],known_T=total,partial_peak_Q=876,peak_pack_Q=c.peak,phase_boundary_Q=750,
           cost_per_stage=levels,pack_T_each=861,previous_phase_T=count(oldphase),ops_replayed=dict(ops),
           weighted_HMR_coefficients_replayed=ops["HMR"]*102400,old_phase_HMR_per_input=oldphase['HMR'],
           HMR_errors=0,restoration_errors=0,cut_hashes=cuts,peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
           PROJECTED=dict(missing="H and F35,F33,...,F3 for the locator only and their inverses",
           remaining_T_exclusive={q:290e9/1.1912604648115832/q**2-total for q in (876,877,889)},
           global_Q=None,global_T=None,score=None,build=False))
    (base/"receipts"/"locator.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
