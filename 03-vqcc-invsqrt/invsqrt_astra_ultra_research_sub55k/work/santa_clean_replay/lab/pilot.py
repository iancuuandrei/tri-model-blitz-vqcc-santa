"""Generate a frozen engineering split solely from one program file and family.json."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
from cone_audit import read,partition,check

def digest(s):
    return hashlib.sha256(('santa-cones-20261227|'+s).encode()).hexdigest()

def select(B,fam,puzzles=None):
    rows=[]
    for uid,row in sorted(B.items()):
        if fam[uid] not in ('independent','mixed'):continue
        prog=json.loads(row['program'])
        protected=check(puzzles[uid],prog) if puzzles is not None else set()
        cuts=partition(prog,protected)[0]
        deep=[(n,z) for z,kind,shape,n,height,m,adj,d in cuts if n>=6 and d>=3]
        rows.append(dict(id=uid,family=fam[uid],ops=len(prog),deep_ops=sum(n for n,z in deep),
                         count=len(deep),candidate_root_pc=' '.join(str(z) for n,z in sorted(deep,reverse=True))))
    positive=[r for r in rows if r['count']]
    other=[r for r in rows if not r['count']]
    by=lambda r:(-r['deep_ops'],-r['ops'],r['id'])
    positive.sort(key=by)
    # First six are deliberately for debugging. Use no prior labels or A programs.
    debug=positive[:6]
    remaining=sorted(positive[6:],key=lambda r:digest(r['id']))
    used=set()
    selected=[]
    for phase,subset in [('debug',debug),('dev',remaining[:24]),('test',remaining[24:72])]:
        for idx,r in enumerate(subset):
            used.add(r['id'])
            selected.append(dict(split=phase,role='depth3',**r))
            if phase=='debug' or idx%2: continue
            pool=[w for w in other if w['id'] not in used and w['family']==r['family']]
            if not pool: continue
            control=min(pool,key=lambda w:(abs(w['ops']-r['ops']),digest(w['id'])))
            used.add(control['id'])
            selected.append(dict(split=phase,role='control',**control))
    for r in sorted(rows,key=by):
        if r['id'] not in used:
            selected.append(dict(split='reserve',role='depth3' if r['count'] else 'control',**r))
    if len(set(r['id'] for r in selected))!=len(rows): raise ValueError('bad split')
    return selected

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('B',type=Path)
    p.add_argument('families',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--puzzles',type=Path,help='optional numeric replay and protected target boundaries BEFORE choosing split')
    args=p.parse_args()
    B=read(args.B)
    fam=json.loads(args.families.read_text(encoding='utf-8-sig'))
    if set(B)!=set(fam): raise ValueError('id sets differ')
    rows=select(B,fam,read(args.puzzles) if args.puzzles else None)
    with args.out.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(Counter((r['split'],r['role']) for r in rows))
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())
if __name__=='__main__': main()
