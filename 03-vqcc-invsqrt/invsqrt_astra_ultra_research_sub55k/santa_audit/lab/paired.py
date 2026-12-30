"""Descriptive comparison only; run outside a clean search. See Santa_Studiu.md."""
import argparse,csv
from collections import Counter,defaultdict

def read_cones(name):
    with open(name,newline='',encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['family'] in ('independent','mixed')]

def stratum(r,cols):
    return tuple(r[c] for c in cols)

def strata(rows,cols):
    D=defaultdict(list)
    for r in rows:
        if 6<=int(r['size'])<=10: D[stratum(r,cols)].append((int(r['multiplications']),int(r['mul_depth'])))
    return D

def matched(a,b,cols):
    A,B=[strata(rows,cols) for rows in (a,b)]
    common=sorted(A.keys()&B.keys())
    weight={k:min(len(A[k]),len(B[k])) for k in common}
    total=sum(weight.values())
    if not total: print('no overlap',cols); return
    print('matched',cols,'cells',len(common),'weight',total,'puzzles',len({k[0] for k in common}) if cols[0]=='id' else '-')
    for label,D in [('A',A),('B',B)]:
        def avg(f): return sum(weight[k]*sum(map(f,D[k]))/len(D[k]) for k in common)/total
        print(label,'mean',round(avg(lambda x:x[0]),5),'share 3+',round(avg(lambda x:x[0]>=3),5),'share depth 3+',round(avg(lambda x:x[1]>=3),5))

def totals(rows):
    c=Counter()
    for r in rows:
        n=int(r['size'])
        m=int(r['multiplications'])
        c['ops']+=n
        c['mul']+=m
        if n<6: continue
        c['count']+=1
        c['mass']+=n
        if int(r['mul_depth'])>=3:
            c['deep_count']+=1
            c['deep_mass']+=n
        c['excess']+=n-5
        c['sink_fork']+=n*(r['root_type']=='sink' and r['shape']=='fork')
        for k in [3,4,5]:
            if m>=k:
                c[f'count_{k}mul']+=1
                c[f'mass_{k}mul']+=n
    print(dict(c))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('A')
    p.add_argument('B')
    args=p.parse_args()
    a,b=read_cones(args.A),read_cones(args.B)
    for r in a,b: totals(r)
    for keys in [('size',),('id','size'),('id','size','root_type'),('id','size','root_type','shape')]:
        matched(a,b,keys)
