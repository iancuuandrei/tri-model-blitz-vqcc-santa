# SPDX-License-Identifier: Apache-2.0
"""Link E2, the updates, E1, EF packing and return on the same fixtures.
The price explicitly excludes E3..E35. The diagonal phase has its own replay receipt.
"""
import json,sys,time,runpy,hashlib
from collections import Counter
import psutil
from boolean import Circuit
from retain import Retain,verify
from tree import check_physical,fixture,Update
from check import root,old,terms,prior

class Radix(Update):
    def __init__(self,n):
        super().__init__()
        self.n=n
    def run(self,R,x,g,r):
        m=2*r-2
        if m<32:
            super().run(R,x,g,r)
            return
        before=self.ops.copy()
        # One retained X^3, independently paid as an aliased bilinear computation.
        z=Circuit([x,g,[0]*12,[0]*12],self.n,terms)
        src=z.words[0]
        temp=z.product(src,0,src,1)
        x3=[z.v[k] for k in temp]
        self.depth+=1
        visits=[]
        def walk(mask,parent,lo):
            for t in range(lo,4):
                step=1<<(2*t)
                if mask+step>=m:break
                for c in (1,2,3):
                    j=mask+step*c
                    if j>=m:break
                    factor=x3 if c==3 else x
                    power=2*t+int(c==2)
                    visits.append(j)
                    if j+step*4<m:
                        self.depth+=1
                        self.peak=max(self.peak,840+12*self.depth)
                        assert self.depth<=3
                        v=[0]*12
                        self.add_product(factor,power,parent,v,"radix4_internal")
                        for k in range(12):R[j][k]^=v[k]
                        self.ops['CX']+=12
                        walk(j,v,t+1)
                        self.drop(v,factor,power,parent)
                    else:self.add_product(factor,power,parent,R[j],"radix4_leaf")
        for k in range(12):R[0][k]^=g[k]
        self.ops['CX']+=12
        walk(0,g,0)
        assert sorted(visits)==list(range(1,m)) and self.depth==1
        z.product(src,0,src,1,erase=temp)
        z.stage("cube")
        op=z.result()
        self.ops.update(op['ops'])
        self.depth-=1
        self.st["cube"]+=1
        delta=self.ops-before
        assert delta['CCX']==42*(m-1)+op['T']
        self.log.append(dict(r=r,m=m,ops=dict(delta),cube_T=op['T']))

def block(R,n,reverse):
    machine=Retain(R[:4],n,terms)
    pair,stats=machine.solve(reverse)
    R[:4]=pair
    return stats
def last(R,n,reverse):
    m=Retain(R[:4],n,terms)
    g,y,_,_=m.words
    if reverse:m.swap(g,y)
    m.scale(g,[y],not reverse)
    if not reverse:m.swap(g,y)
    m.stage('last')
    for i,w in enumerate(m.words):R[i]=[m.v[j] for j in w]
    return m.result()
def markers(X,n):
    M=[0]*66;ones=(1<<n)-1
    for i,x in enumerate(X):
        for j in range(32):
            v=ones
            for b in range(5):v&=x[7+b] if (j>>b)&1 else ones^x[7+b]
            assert not M[i+j]&v
            M[i+j]^=v
    return M

def checks(quick=False):
    begin=time.monotonic()
    verify()
    check_physical()
    n,X,G,S,truth,sha=fixture(quick)
    if not quick:
        assert sha==json.loads((root/'receipts'/'tree.json').read_text(encoding="utf-8"))["VERIFIED"]["pair_sha256"]
    print("VERIFIED cohort",n,sha,flush=True)
    R=[w[:] for w in S]
    f=Radix(n);b=Radix(n)
    for i in range(35):
        j=2*(34-i)
        assert R[j:j+2]==truth[j:j+2]
        if i==33:ef=block(R,n,False)
        elif i==34:lf=last(R,n,False)
        else:R[j:j+2]=[X[i][:],G[i][:]] # 33 explicitly unpriced exchanges
        assert R[j:j+2]==[X[i],G[i]]
        f.run(R,R[j],R[j+1],35-i)
    assert all(R[2*i:2*i+2]==[X[34-i],G[34-i]] for i in range(35))
    print("VERIFIED forward to all pairs",f.ops,flush=True)
    require=markers(X,n)
    Packer=runpy.run_path(str(old.parent/'chair'/'pack.py'))["Packer"]
    pack=Packer(n,[R[2*(34-i)][7:] for i in range(35)])
    pack.forward()
    assert pack.marker==require and pack.live==731
    pf=dict(pack.ops);pack.ops.clear()
    # The diagonal phase schedule is checked by the separate immutable field scan.
    scan=prior
    assert scan["random_n"]==102400 and scan["phase_errors"]==scan["HMR_coefficient_errors"]==0
    pack.reverse()
    assert pack.raw==[x[7:] for x in X] and pf==dict(pack.ops) and pack.peak==877
    for i in reversed(range(35)):
        j=2*(34-i)
        b.run(R,R[j],R[j+1],35-i)
        assert R[j:j+2]==[X[i],G[i]]
        if i==34:lr=last(R,n,True)
        elif i==33:er=block(R,n,True)
        else:R[j:j+2]=[v[:] for v in truth[j:j+2]]
        assert R[j:j+2]==truth[j:j+2]
    assert R==S and b.ops==f.ops and b.st==f.st and b.log==list(reversed(f.log))
    assert lf['T']==lr['T']==117 and lf['Q']==lr['Q']==876
    assert f.peak==b.peak==876
    assert ef['T']==er['T']==1112 and ef['Q']==er['Q']==877
    assert f.st["cube"]==19 and f.ops["CCX"]==1175*42
    if not quick:
        history=json.loads((root/'receipts'/'e2.json').read_text(encoding="utf-8"))["VERIFIED"]
        assert history["forward"]==ef and history["inverse"]==er
    parts={"prefix_update_forward":dict(f.ops),"E2":ef["ops"],"E1":lf["ops"],"pack":pf,
           "field_phase_reused":scan["ledger"]["by_op"],"unpack":dict(pack.ops),
           "E1_inverse":lr["ops"],"E2_inverse":er["ops"],"prefix_update_reverse":dict(b.ops)}
    total=Counter()
    for ops in parts.values():total.update(ops)
    T=sum(total[k] for k in ("CCX","CCZ","CSWAP"))
    assert T==126571
    R0=json.loads((old/"obstructions.json").read_text(encoding='utf-8'))["VERIFIED"]["R0"]
    projected={q:290e9/R0/q**2-T for q in (877,880,889)}
    v={"scope":"33 forward and 33 reverse E3..E35 supplied by external truth data. Diagonal mask phase tested separately on identical inputs.",
       "previous_conditional_T":220377,"conditional_T":T,"partial_peak_Q":877,"classical_bits_peak_known":49153,
       "subtotals_T":{key:sum(value.get(op,0) for op in ("CCX","CCZ","CSWAP")) for key,value in parts.items()},
       "ops":dict(total),"weighted_n":102400 if not quick else 0,"directed_n":40 if not quick else 0,"pair_sha256":sha,
       "HMR_per_shot":total["HMR"],"HMR_coefficients_weighted":0 if quick else total["HMR"]*102400,
       "value_or_restoration_errors":0,"HMR_coefficient_errors":0,"profile_per_direction":dict(f.st),
       "RSS_peak_bytes":psutil.Process().memory_info().peak_wset,"seconds":round(time.monotonic()-begin,3)}
    report={"VERIFIED":v,"PROJECTED":{"combined_remaining_T_exclusive":projected,
            "T_per_direction_average_remaining":{k:x/66 for k,x in projected.items()},"net_vs_certified":None,"total_score":None,"global_Q":None,"build":False},
            "ops_by_module":parts,"levels":f.log,"E1":[lf,lr],"E2":[ef,er]}
    print(json.dumps({k:report[k] for k in ("VERIFIED","PROJECTED")},indent=2))
    if not quick:(root/"receipts"/"linked.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":checks('--quick' in sys.argv)
