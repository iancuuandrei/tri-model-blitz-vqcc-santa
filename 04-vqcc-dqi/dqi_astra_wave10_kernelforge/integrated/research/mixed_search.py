# SPDX-License-Identifier: Apache-2.0
"""Exact CaDiCaL search in explicit low-weight neighborhoods, plus a bounded
unrestricted Wronskian experiment. The two conclusions have different scopes."""
import subprocess,json,time,sys
from itertools import chain
from math import comb
from pysat.card import CardEnc,EncType
from ranklab import ROOT, SAT, linear, rank, bits, dot, basis, forms, mul, target, verify_field
def block_sat(rows, additions):
    weights=[w for w in rows]
    n=len(rows)
    assert all(weights)
    m=max(weights).bit_length()
    # Full span must be available. Each candidate column may be assigned ANY output vector.
    # Forbid reducing a fixed proper subset of output directions by taking
    # their entire row span instead of sampling outputs.
    sat=SAT()
    active=[sat.var() for _ in range(n+len(additions))]
    q=[[sat.var() for j in range(m)] for row in additions]
    for j,row in enumerate(q):
        for v in row:sat.s.add_clause([active[n+j],-v])
    for i,w in enumerate(weights):
        for k in range(m):
            xs=[row[k] for col,row in zip(additions,q) if i in col]
            if not xs:
                if w>>k&1:sat.s.add_clause([active[i]])
                continue
            old=sat.var()
            sat.s.add_clause([-old,active[i]])
            sat.parity(xs+[old],w>>k&1)
    cnf=CardEnc.atmost(active,bound=n-1,top_id=sat.num,encoding=EncType.seqcounter)
    sat.num=cnf.nv
    for clause in cnf.clauses:sat.s.add_clause(clause)
    if sat.solve(100000):
        z=[sat.value(row) for row in q]
        for j,c in enumerate(additions):
            for i in c:weights[i]^=z[j]
        assert sum(bool(t) for t in weights+z)<n
        sat.stats.update(extra_weights=z,old_weights=weights)
    return sat.stats
def inspect(ts,left):
    n=len(ts)
    M=[sum(((d if a>>i&1 else 0)^(b if c>>i&1 else 0))<<(128*i) for i in range(left)) for a,b,c,d,w in ts]
    assert rank(M)==len(ts)
    source=f'{n} {left}\n'+''.join(' '.join(f'{v:032x}' for v in row[:4])+'\n' for row in ts)
    prog=ROOT/('mixed_scan.exe' if sys.platform=='win32' else 'mixed_scan')
    out=subprocess.check_output([str(prog)],input=source,text=True)
    combos=[list(map(int,s.split())) for s in out.splitlines()]
    connected=[{i} for i in range(n)]
    for c in combos:
        mat=0
        for i in c:mat^=M[i]
        assert 0<rank([(mat>>(128*j))&((1<<128)-1) for j in range(left)])<=2
        u=set.union(*(connected[i] for i in c))
        for i in u:connected[i]=u
    g=[]
    for j,S in enumerate(connected):
        if j!=min(S):continue
        pos=sorted(S)
        cols=[[pos.index(i) for i in c] for c in combos if c[0] in S]
        record=block_sat([ts[i][-1] for i in pos],cols)
        g.append(dict(indices=pos,combinations=cols,**record))
    return dict(candidates=n,scanned=comb(n,2)+comb(n,3),extra=len(combos),components=len(g),
        all_unsat=all(x['status']=='UNSAT' for x in g),nontrivial=[x for x in g if len(x['indices'])>1],
        singleton_checks=sum(len(x['indices'])==1 for x in g))
def direct(n,m,k,tab,r,limit,seed=None):
    s=SAT()
    rows=[[[s.var() for i in range(d)] for d in (n,m,n,m,k)] for _ in range(r)]
    for i,line in enumerate(tab):
        for j,y in enumerate(line):
            zs=[s.XOR(s.AND(a[i],d[j]),s.AND(c[i],b[j])) for a,b,c,d,w in rows]
            for t in range(k):
                s.parity([s.AND(z,row[4][t]) for z,row in zip(zs,rows)],y>>t&1)
    if seed:
        # A warm start only. No variable is fixed by the hint.
        s.s.set_phases([v if w>>i&1 else -v for row,wts in zip(rows,seed) for arr,w in zip(row,wts) for i,v in enumerate(arr)])
    if s.solve(limit):
        result=[[s.value(arr) for arr in row] for row in rows]
        assert forms(result,n,m)==tab
        s.stats['terms']=result
    return dict(rank_attempt=r,conflict_budget=limit,**s.stats)
def main():
    loc=ROOT/'results';ws=json.loads((loc/'witnesses.json').read_text())
    res={}
    for name,l in [('6',6),('wronskian',12),('convolution2',48),('hankel2',72),('convolution3',72),('hankel3',120)]:
        res[name]=inspect(ws[name],l)
        print(name,{k:v for k,v in res[name].items() if k!='nontrivial'},flush=True)
    (loc/'neighborhoods.json').write_text(json.dumps(res,indent=2)+'\n')
    t=[[mul(12,x,y)|(mul(12,x,mul(12,y,y))<<12) for y in basis(12)]for x in basis(12)]
    experiments={}
    def add(key,params):
        experiments[key]=direct(*params)
        (loc/'direct.json').write_text(json.dumps(experiments,indent=2)+'\n')
        print(key,experiments[key]['status'],flush=True)
    add('GF64-10',(6,6,6,target(6),10,50000,ws['6']))
    add('GF64-9',(6,6,6,target(6),9,10000))
    add('Wronskian-49',(12,12,24,t,49,2500,ws['wronskian'][:-1]))
    add('Wronskian-35',(12,12,24,t,35,2500))
if __name__=='__main__':main()
