# SPDX-License-Identifier: Apache-2.0
"""Independent saved witness check. From R38 use python -I -B guard.py review/wins.py."""
import csv, hashlib, psutil, collections, sys
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
me=psutil.Process()
me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
assert len(me.cpu_affinity())==1 and Path.cwd().name=="review"
base=Path.cwd().parent
res=base/"results"
p=base/"common"/"parents.txt"
assert hashlib.sha256(p.read_bytes()).hexdigest()=="ee4e27486bf4c8bfe3898fc6a1f31ba1b9bfeb28f01d1369f489b819b70cd984"
def triples(vals):
    assert len(vals)%3==0
    return list(zip(*[iter(vals)]*3))
def tensor(a):
    rows=[0]*60
    for x,y,z in a:
        assert all(0<u<1<<60 for u in (x,y,z))
        f=0
        while y:
            p=y&-y; f^=z<<((p.bit_length()-1)*60); y-=p
        while x:
            p=x&-x; rows[p.bit_length()-1]^=f; x-=p
    return rows
parents=[]
with p.open() as fp:
    for row in fp:
        name,step,fam,r,*masks=row.split()
        parents.append((name,triples(list(map(int,masks)))))
def run(name,oldidx):
    key="38100"
    wins={}
    with (res/(name+"_"+key+".wins")).open() as fp:
        for line in fp:
            i,pid,k,n,*vals=map(int,line.split())
            idx=vals[:k];out=triples(vals[k:])
            target,arr=parents[pid]
            assert i not in wins and len(set(idx))==k and 0<=min(idx) and max(idx)<len(arr)
            assert len(out)==n<k
            src=[arr[j] for j in idx]
            assert tensor(src)==tensor(out)
            assert all(max(v[q].bit_length() for v in out)<=max(v[q].bit_length() for v in src) for q in range(3)) if n else True
            wins[i]=(pid,k,n,idx)
    counts=collections.Counter()
    wide_new=set()
    with (res/(name+"_"+key+".tsv")).open() as f, (res/("baseline_"+key+".tsv")).open() as g:
        before=csv.DictReader(g,delimiter=" ")
        for i,row in enumerate(csv.DictReader(f,delimiter=" ")):
            o=next(before)
            assert all(row[k]==o[k] for k in ("i","pid","rep","k","ab"))
            assert row["d"]==o["dmax"] and row["before"]==o["rank"]
            pid,k,n,r,d,ab,rank,goal=map(int,(row["pid"],row["k"],row["result"],o["result"],row["d"],row["ab"],o["rank"],o["base"]))
            assert not(n==-2 and r>=0 or r==-2 and n>=0)
            if name=="old": assert n==r
            if n>=0:
                assert d<=n<k and wins[i][:3]==(pid,k,n)
                if oldidx and i in oldidx: assert oldidx[i][3]==wins[i][3]
                counts["wins"]+=1
                if rank-k+n<goal:counts["below_base"]+=1
                if r<0 and ab>13:counts["wide_new_rows"]+=1;wide_new.add(pid)
            elif r>=0:counts["missed"]+=1
            if n==-1 and k-d<=3:counts["unknown_in_domain"]+=1
        assert next(before,None)==None and i+1==28635 and len(wins)==counts["wins"]
    print(name,counts,"distinct wide new pid",len(wide_new),"ordered matches",len(wins.keys()&oldidx.keys()))
    return wins
old=run("old",{})
run("same0",old)
run("same4",old)
