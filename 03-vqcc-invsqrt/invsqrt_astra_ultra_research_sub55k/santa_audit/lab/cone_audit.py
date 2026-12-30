"""Santa #73. Python 3.10+ standard library, read-only on the source CSVs.
Single-track, no numeric values inferred. Optional --puzzles enables a second
partition with one protected write for each target outside the starting set.
"""
import argparse, csv, hashlib, json
from collections import Counter
from pathlib import Path

def read(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        rows={}
        for row in csv.DictReader(file):
            if row['id'] in rows: raise ValueError(f'{path} duplicate id')
            rows[row['id']]=row
        return rows

def check(p, program):
    starts=json.loads(p['starting_values'])
    k,L=int(p['registers']),int(p['value_limit'])
    remaining=set(json.loads(p['targets']))-set(starts)
    r=starts+[None]*(k-len(starts))
    protected=set()
    if not len(starts)<=k or len(program)>4096: raise ValueError('bad length')
    for s,(op,i,j,d) in enumerate(program):
        if not all(type(a)==int and 0<=a<k for a in (i,j,d)): raise ValueError('bad register')
        a,b=r[i],r[j]
        if a is None or b is None: raise ValueError('empty read')
        if op=='+': z=a+b
        elif op=='-': z=a-b
        elif op=='*': z=a*b
        elif op=='/' and b and a%b==0: z=a//b
        else: raise ValueError('illegal arithmetic')
        if not (0<z<=L): raise ValueError('out of bounds')
        r[d]=z
        if z in remaining:
            protected.add(s)
            remaining.remove(z)
    if remaining: raise ValueError('target missed')
    return protected

def partition(prog, pins=(), edge_fan=False):
    versions={}
    parents=[]
    fan=Counter()
    for step,(op,i,j,d) in enumerate(prog):
        if op not in ('+','-','*','/'): raise ValueError('bad op')
        if not all(type(x)==int and 0<=x<48 for x in (i,j,d)): raise ValueError('bad register')
        a=tuple(versions[x] for x in (i,j) if x in versions)
        unique=tuple(dict.fromkeys(a))
        parents.append(unique)
        fan.update(a if edge_fan else unique)
        versions[d]=step
    n=len(prog)
    private=lambda u: fan[u]==1 and u not in pins
    members=[]
    height=[]
    mul_depth=[]
    out=[]
    for z in range(n):
        children=[i for i in parents[z] if private(i)]
        part=[z]
        for i in children: part.extend(members[i])
        members.append(part)
        height.append(1+max((height[i] for i in children),default=0))
        mul_depth.append(int(prog[z][0]=='*')+max((mul_depth[i] for i in children),default=0))
        if private(z): continue
        shape='chain' if len(part)==height[z] else 'fork'
        kind='pin' if z in pins else 'sink' if not fan[z] else 'shared'
        mult=sum(prog[i][0]=='*' for i in part)
        mm=sum(prog[i][0]=='*' and prog[j][0]=='*' for i in part for j in parents[i] if private(j))
        out.append((z,kind,shape,len(part),height[z],mult,mm,mul_depth[z]))
    if sum(t[3] for t in out)!=n: raise RuntimeError('invalid partition')
    return out,fan

def audit(prog, pins=(), edge_fan=False):
    cones,fan=partition(prog,pins,edge_fan)
    c=Counter({'ops':len(prog),'one':sum(fan[z]==1 for z in range(len(prog))),'roots':len(cones)})
    c.update({'op_'+op:sum(x[0]==op for x in prog) for op in '+-*/'})
    for k in range(4,11):
        lens=[n for z,r,f,n,h,m,t,d in cones if n>=k]
        c[f'n{k}']=len(lens)
        c[f'mass{k}']=sum(lens)
        c[f'excess{k}']=sum(lens)-(k-1)*len(lens)
    for z,r,f,n,h,m,t,d in cones:
        c[r]+=n
        c[f]+=n
        c['mul_mul']+=t
        if n>=6:
            c['deep_count']+=int(d>=3)
            c['deep_mass']+=n*int(d>=3)
            c['large_'+r]+=n
            c['large_'+f]+=n
            c['large_'+r+'_'+f]+=n
            c['large_mul']+=m
            c['large_mul_mul']+=t
            c['large_multi_mul']+=n*(m>=2)
    return c

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('family',type=Path)
    parser.add_argument('--puzzles',type=Path)
    parser.add_argument('--edges',action='store_true',help='count x*x twice for the fanout test')
    parser.add_argument('--out',type=Path,help='write new per-puzzle metrics file')
    parser.add_argument('--cones',type=Path,help='write new per-cone file (0-based root step)')
    args=parser.parse_args()
    rows=read(args.csv)
    fam=json.loads(args.family.read_text(encoding='utf-8-sig'))
    puzzles=read(args.puzzles) if args.puzzles else None
    if set(rows)!=set(fam) or (puzzles is not None and set(puzzles)!=set(rows)):
        raise ValueError('id sets differ')
    print(args.csv.name,hashlib.sha256(args.csv.read_bytes()).hexdigest(),'pins',puzzles is not None,'edges',args.edges)
    totals={}
    metrics={}
    all_cones=[]
    for uid,row in sorted(rows.items()):
        prog=json.loads(row['program'])
        pins=check(puzzles[uid],prog) if puzzles is not None else set()
        c=audit(prog,pins,args.edges)
        metrics[uid]=c
        keys=['all',fam[uid]]
        if fam[uid] in ('independent','mixed'): keys.append('ind+mix')
        for key in keys: totals.setdefault(key,Counter()).update(c)
        if args.cones:
            for t in partition(prog,pins,args.edges)[0]: all_cones.append((uid,fam[uid],*t))
    if args.out:
        keys=sorted(set().union(*(c.keys() for c in metrics.values())))
        with args.out.open('x',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['id','family',*keys])
            for uid,c in metrics.items(): w.writerow([uid,fam[uid],*(c[k] for k in keys)])
    if args.cones:
        with args.cones.open('x',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['id','family','root_pc','root_type','shape','size','height','multiplications','direct_private_mul_edges','mul_depth'])
            w.writerows(all_cones)
    for k,t in sorted(totals.items()): print(k,json.dumps(dict(t),sort_keys=True))

if __name__=='__main__': main()
