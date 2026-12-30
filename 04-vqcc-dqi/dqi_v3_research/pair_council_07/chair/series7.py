# SPDX-License-Identifier: Apache-2.0
"""Shared projective interpolation of unequal residue-class lengths in the series part of Astra H."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/'astra_h'))
from program import *
@memo(None)
def parts(n,d,m):
    return [(tuple(range(r,m,d)),tuple(l for l in range(m,n) if l%d==r)) for r in range(min(m,d))]
@memo(None)
def best(n,d,offset=0):
    if n<=d:return (0,0,False)
    R=(n-1)//d
    value=None
    for m in range(max(1,R+1-offset),n):
        cost=R+sum(len(a)+len(b)-1 for a,b in parts(n,d,m) if a and b)
        direct=R+sum(max(0,min(m,n-d*j)-max(0,m-d*j)) for j in range(1,R+1))
        z=best(m,d,offset)[0]+best(n-m,d,offset+m)[0]+min(cost,direct),m,cost<direct
        if value is None or value>z:value=z
    return value

import hashlib,json,psutil,time,runpy
from collections import Counter
@memo(None)
def projective(r):
    # Evaluate at r-1 finite labels and one leading coefficient.
    if r==1:return ((None,(1,)),)
    lead=[1]
    for v in range(r-1):
        lead=[prod(u,v)^w for u,w in zip(lead+[0],[0]+lead)]
    rows=[(a,tuple(row)+(0,)) for a,row in enumerate(lagrange(r-1))]
    rows.append((None,tuple(lead)))
    for i in range(r):
        for j in range(r):
            t=0
            for x,row in rows:t^=prod(int(i==r-1) if x is None else power(x,i),row[j])
            assert t==int(i==j)
    return tuple(rows)
def schedule(n,d,o=0):
    if n<=d:return []
    _,m,itp=best(n,d,o)
    left=schedule(m,d,o);right=schedule(n-m,d,o+m)
    mid=[];r=(n-1)//d
    if not itp:
        for j in range(1,r+1):
            pairs=[(((o+l,1),),((o+l+j*d,1),)) for l in range(max(0,m-j*d),min(m,n-j*d))]
            assert pairs
            mid.append((((j,1),),pairs))
    else:
        for a,L in projective(r):
            js=tuple((j,w) for j,w in enumerate(L,1) if w)
            pairs=[]
            for x,y in parts(n,d,m):
                if not x or not y:continue
                if a is None:
                    if len(x)+len(y)-1!=r:continue
                    src=((o+x[0],1),);dst=((o+y[-1],1),)
                else:
                    src=tuple((o+t,power(a,p)) for p,t in enumerate(reversed(x)) if a or p==0)
                    dst=tuple((o+t,power(a,p)) for p,t in enumerate(y) if a or p==0)
                pairs.append((src,dst))
            assert pairs
            mid.append((js,pairs))
    # Exact three-index tensor comparison in the field for this block, including short lanes.
    c={}
    for js,pairs in mid:
        for j,v in js:
            assert j<o+m
            for a,b in pairs:
                for i,x in a:
                    for l,y in b:
                        idx=(l,j,i)
                        c[idx]=c.get(idx,0)^prod(v,prod(x,y))
    assert {k:v for k,v in c.items() if v}=={(o+i+d*j,j,o+i):1 for i in range(m)
         for j in range(1,r+1) if m<=i+d*j<n}
    return right+mid+left

def sources(task):
    return {i for i,c in task[0]}|{i for x,y in task[1] for i,c in x}
def targets(task):
    return {i for x,y in task[1] for i,c in y}
def commute(a,b):
    return not (sources(a)&targets(b) or sources(b)&targets(a))
def charge(t):return sum(1+len(u) for j,u in t)
@memo(None)
def optimize(n,d):
    code=schedule(n,d)
    assert charge(code)==best(n,d)[0]
    # Proportional multiplier controls. Absorb the scalar into all destinations.
    groups=[]
    for js,pairs in code:
        u=js[0][1]
        js=tuple((j,power(prod(inv(u),v),4096//d)) for j,v in js)
        task=(js,[(x,tuple((i,prod(u,y)) for i,y in z)) for x,z in pairs])
        groups.append(task)
    # Hoist or sink a computation across commuting additions only. Common controls stay live.
    changed=True
    while changed:
        changed=False
        for i in range(len(groups)):
            for j in range(i+1,min(i+22,len(groups))):
                if groups[i][0]!=groups[j][0]:continue
                pi,pj=groups[i],groups[j]
                assert targets(pi).isdisjoint(x for x,c in pi[0])
                if all(commute(pj,q) for q in groups[i+1:j]):
                    pi[1].extend(pj[1]);groups.pop(j)
                elif all(commute(pi,q) for q in groups[i+1:j]):
                    pj[1][:0]=pi[1];groups.pop(i)
                else:continue
                changed=True;break
            if changed:break
    for js,pairs in groups:
        for a,b in pairs:assert not ({i for i,v in b}&{i for i,v in js+a})
    return groups

class Faster(Circuit):
    def mc(self,controls,out,negative=()):
        if len(controls)<=2:return super().mc(controls,out,negative)
        assert len(set(controls+(out,)))==len(controls)+1
        assert self.live.issuperset(controls+(out,)) and set(negative)<=set(controls)
        for i in negative:self.v[i]^=self.one
        tmp=self.alloc(len(controls)-2)
        a=(controls[0],)+tmp
        for i,z in enumerate(tmp):self.ccx(a[i],controls[1+i],z)
        self.ccx(a[-1],controls[-1],out)
        for i in reversed(range(len(tmp))):
            self.settle(self.measure((tmp[i],)),(self.v[a[i]]&self.v[controls[i+1]],))
        for i in negative:self.v[i]^=self.one
    def part(self,x,n,d,lam):
        first,base=x
        for js,pairs in optimize(n,d):
            r=self.alloc(12)
            a=cf(self.form(base,js),1,d)
            b=cf(self.get(lam),1,d)
            self.add(r,mul12(a,b))
            self.count('CCX',42)
            for src,dst in pairs:
                assert set(first[i] for i,c in dst).isdisjoint(base[i] for i,c in js)
                z=mul12(self.get(r),self.form(first,src))
                self.count('CCX',42)
                for i,c in dst:self.add(first[i],cf(z,c))
            rec=self.measure(r)
            self.settle(rec,mul12(cf(self.form(base,js),1,d),cf(self.get(lam),1,d)))

def info():
    return [dict(stride=d,old=sum(plan(n,d)[0] for n in range(1,70,2)),
            projective=sum(best(n,d)[0] for n in range(1,70,2)),
            shared=sum(charge(optimize(n,d)) for n in range(1,70,2))) for d in (2,4,16)]
def datahash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def run():
    fast='--fast' in sys.argv
    price=info();print('VERIFIED tensors',price,flush=True)
    if '--count' in sys.argv:return
    src=runpy.run_path(str(HOME/'astra_h'/'check.py'))
    h0=json.loads((HOME/'astra_h'/'receipt.json').read_text(encoding="utf-8-sig"))["VERIFIED"]
    x=src["extra"]() if fast else np.vstack([inputs()[:102440],src["extra"]()])
    n=len(x);s=np.empty_like(x);nd=np.empty_like(x)
    for i in range(0,n,4096):s[i:i+4096],nd[i:i+4096]=src['reference'](x[i:i+4096])
    start=time.monotonic()
    def report(s):print("VERIFIED",s,n,round(time.monotonic()-start,1),flush=True)
    c=Faster(s);c.series();aa=c.values()
    a_hash=datahash(aa[:102440]);del aa
    c.bridge()
    def meet_hash(q):
        return hashlib.sha256(b''.join(v.to_bytes((n+7)//8,'little') for v in q.meet())).hexdigest()
    b_hash=meet_hash(c);report('series')
    c.mirror(True)
    assert np.array_equal(c.values(),nd)
    down=src["summarize"](c)
    print("VERIFIED H down T",down['T'],down['peak_Q'],down['ops'],flush=True)
    del c
    h=Faster(nd);h.mirror();assert meet_hash(h)==b_hash
    h.bridge(True);assert datahash(h.values()[:102440])==a_hash
    h.series(True)
    assert np.array_equal(h.values(),s)
    up=src["summarize"](h)
    assert down==up
    assert down['categories']['series.rank']['CCX']==42*sum(g['shared'] for g in price)
    report('return')
    if fast:return
    old=h0['ND_each_direction']
    shared=dict(pair_sha256=datahash(x[:102440]),initial_sha256=datahash(s[:102440]),
                numerator_sha256=datahash(nd[:102440,34::-1]),locator_sha256=datahash(nd[:102440,35:]))
    assert datahash(x)==h0['cohorts']['all_pairs_sha256'] and shared==h0['cohorts']['shared']
    assert a_hash==h0['cohorts']['A_common_sha256'] and b_hash==h0['cohorts']['B_all_planes_sha256']
    stats=dict(scope="R7 projective series schedule for Astra H, fused linear gates, all charged products and HMR signs tested.",weighted=102400,
        directed=n-102400,common=shared,sha_A_common=a_hash,sha_B=b_hash,field_products=price,old_T_each=old['T'],program_each=down,
        HMR_both_all_samples=2*n*down['ops']['HMR'],saved_T_both=2*(old['T']-down['T']),value_errors=0,restoration_errors=0,unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    from archive7 import write
    write('series7',dict(VERIFIED=stats))
if __name__=="__main__":run()
