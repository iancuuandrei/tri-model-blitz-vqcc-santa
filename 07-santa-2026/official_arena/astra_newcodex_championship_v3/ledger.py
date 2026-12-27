"""Independent integer replay, practice-validated grouping, frozen scheduling list and final checks."""
import sys, csv, json, hashlib, math, collections, subprocess
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P=ROOT/'data/official/puzzles.csv'
W=ROOT/'results/official/sub_official_superfusion_v2.csv'
S=HERE/'submission_championship_v3.csv'
sys.path.insert(0,str(HERE.parent/'astra_max_official'))
import analyze_official as reference
def rows(f):
    with open(f,encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h,strict=True))
def save(f,data):
    with open(HERE/f,'w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def programs(f):
    a=rows(f)
    assert len(a)==1000 and list(a[0])==['id','program']
    d={r['id']:json.loads(r['program']) for r in a}
    assert len(d)==len(a) and all(len(r['program'].encode())<=131072 for r in a)
    return d
def audit(q,prog,bywidth):
    t=json.loads(q['targets']);start=json.loads(q['starting_values'])
    reg=start+[None]*(int(q['registers'])-len(start))
    need=set(t)-set(start); initial=len(need);seen=set(start)
    ops=collections.Counter()
    assert len(prog)<=4096
    for op,a,b,c in prog:
        assert all(type(i)==int and 0<=i<len(reg) for i in [a,b,c])
        x,y=reg[a],reg[b]
        assert x and y
        if op=='+':v=x+y
        elif op=='-':v=x-y
        elif op=='*':v=x*y
        else: assert op=='/' and x%y==0; v=x//y
        assert 1<=v<=int(q['value_limit'])
        reg[c]=v; ops[op]+=1; ops['repeat']+=int(v in seen)
        bywidth[v.bit_length(),op,'target' if v in need else 'helper']+=1
        need.discard(v);seen.add(v)
    assert not need
    return dict(ops=len(prog),targets=len(t),lb=initial,add=ops['+'],sub=ops['-'],mul=ops['*'],div=ops['/'],repeat=ops['repeat'],helpers=len(prog)-initial)
def group(data,keys):
    m=collections.defaultdict(collections.Counter)
    for r in data:
        c=m[tuple(r[k] for k in keys)]
        c['rows']+=1
        for k in ('targets','lb','ops','add','sub','mul','div','repeat','helpers','gap5','hot','new','saved','improved'):
            if k in r:c[k]+=int(r[k])
    out=[]
    for key,c in sorted(m.items()):
        g=dict(zip(keys,key));g.update(c)
        g.update(per_target=round(g['ops']/g['targets'],3),excess=round(g.pop('gap5')/5,1))
        if 'new' in g:
            g['warm_per_target']=g.pop('per_target')
            g['warm_excess']=g.pop('excess')
            g['final_per_target']=round(g['new']/g['targets'],3)
        out.append(g)
    return out
def profile():
    prac=[dict(reference.structure(r),family=r['family']) for r in rows(ROOT/'data/official/practice_puzzles.csv')]
    votes=[(x['family'],reference.infer(x,prac)[0]) for x in prac]
    check=dict(practice_rows=len(prac),correct=sum(a==b for a,b in votes),confusion={f'{a}->{b}':v for (a,b),v in sorted(collections.Counter(votes).items())})
    print(check,flush=True)
    data=[];hist=[];warm=programs(W)
    for p in rows(P):
        id=p['id'];f=reference.structure(p);fam=reference.infer(f,prac)[0]
        counts=collections.Counter()
        r=audit(p,warm[id],counts)
        band=10*((f['max_bits']+9)//10)
        data.append(dict(id=id,family=fam,band=band,max_bits=f['max_bits'],min_bits=f['min_bits'],**r,gap5=max(0,5*r['ops']-22*r['targets'])))
        for (b,o,kind),n in sorted(counts.items()):
            hist.append(dict(id=id,family=fam,band=band,result_bits=b,op=o,role=kind,count=n))
    assert sum(x['count'] for x in hist)==sum(x['ops'] for x in data)==153964
    assert sum(x['targets'] for x in data)==26902 and sum(x['lb'] for x in data)==26898
    for x in data:x['hot']=int(x['gap5']>0)
    save('profile.csv',data);save('operation_widths.csv',hist)
    summary=group(data,['family','band']);save('profile_groups.csv',summary)
    print('family band rows targets ops per_target excess hot',flush=True)
    for g in summary:print(*(g[k] for k in 'family band rows targets ops per_target excess hot'.split()),flush=True)
    print(group(data,[]))
    (HERE/'profile.json').write_text(json.dumps(dict(validation=check,input_sha256=sha(P),warm_sha256=sha(W),groups=summary,totals=group(data,[])[0]),indent=2))
    order=sorted(data,key=lambda x:(-x['gap5'],x['id']))
    (HERE/'queue.txt').write_text(''.join(f"{r['id']} {r['gap5']} {r['family']}\n" for r in order))
    for f in ('shared','multiplicative','mixed'):
        print(f,[(x['id'],x['ops']) for x in order if x['family']==f][:6])
if __name__=='__main__':profile()
