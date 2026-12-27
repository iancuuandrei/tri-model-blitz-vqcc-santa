from pathlib import Path
import csv,json,hashlib,sys
D=Path(__file__).resolve().parent
assert D==Path.cwd().resolve()
B=D.parents[1]
official=B/'data/official/puzzles.csv'
seedfile=B/'official_arena/sub_official_superfusion_v8.csv'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(prog):
    return hashlib.sha256(json.dumps(prog,separators=(',',':')).encode()).hexdigest()
def reader(p):
    with open(p,encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)
def programs(p):
    progs={r['id']:json.loads(r['program']) for r in reader(p)}
    assert len(progs)==1000 and progs.keys()==cases.keys()
    return progs
assert sha(seedfile)=='613057a7cc5dc1f9b61758d47afcb2527d06acf7d53c76b929a370d07931a6f5'
assert sha(official)=='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
cases={r['id']:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers'])) for r in reader(official)}
seed=programs(seedfile)
gap={r['id']:int(r['gap']) for r in reader('gap.csv')}
target={r['id']:int(r['numeric_target']) for r in reader('gap.csv')}
assert set(seed)==set(gap)==set(target) and sum(gap.values())==18770
def replay(i,p):
    s,t,l,n=cases[i]; a=s+[None]*(n-len(s)); seen=set(s); trace=[]
    assert isinstance(p,list) and len(p)<=4096
    for op,x,y,d in p:
        assert all(type(u)==int and 0<=u<n for u in (x,y,d))
        u,v=a[x],a[y]; assert u and v
        if op=='+': z=u+v
        elif op=='-': z=u-v
        elif op=='*': z=u*v
        elif op=='/': assert u%v==0;z=u//v
        else: raise ValueError(op)
        assert 0<z<=l
        a[d]=z; seen.add(z); trace.append((op,u,v,z))
    assert seen.issuperset(t)
    return trace
def writeblocks(path,ids,progs,fmt,rand=78431):
    with open(path,'w',encoding='utf8',newline='\n') as f:
        for i in ids:
            p=progs[i];s,t,l,n=cases[i]
            trace=replay(i,p)
            if fmt=='j':print('J',i,1,rand+int(i[-4:])*7919,len(p),file=f)
            elif fmt=='p':print('P',i,len(s),*s,len(t),*t,l,n,len(p),file=f)
            elif fmt=='c':print(i,l,n,len(s),len(t),len(p),*s,*t,file=f)
            else:raise ValueError(fmt)
            for x in (trace if fmt=='c' else p):print(*x,file=f)
if __name__=='__main__':
    ids=[i for i in gap if gap[i]>0]
    writeblocks('seed.jobs',ids,seed,'j')
    writeblocks('seed.pfmt',ids,seed,'p')
    writeblocks('seed.cases',ids,seed,'c')