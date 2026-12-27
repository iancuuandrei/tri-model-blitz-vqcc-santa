"""mkcamp.py <A|B|clean|front> <out.jobs> <secs_expr> <seed> <filter_expr> : jobs from the pool; n = current length, f = frontier length, id available in the expressions"""
import sys, json, random; sys.path.insert(0,'tools')
from elf import *
src,out,se,seed,fl=sys.argv[1:6]; P=load_puzzles(PUZ); F=load_progs(FRONT,P)
B={k:v['prog'] for k,v in json.load(open(f'data/best{src}.json')).items()} if src in 'AB' else load_progs({'clean':CLEAN,'front':FRONT}[src],P)
rows=[]
for k,p in B.items():
    n=len(p); f=len(F[k]); q=P[k]; env=dict(n=n,f=f,id=int(k[-4:]),q=q,k=len(q.starts),t=len(q.targets),L=q.L)
    if eval(fl,env): rows.append((float(eval(se,env)),k,p))
rows.sort(key=lambda r:-r[0]); tot=sum(r[0] for r in rows)
with open(out,'w',newline='\n') as g:
    for s,k,p in rows: g.write(f'J {k} {s:.1f} {seed} {len(p)}\n'+''.join(f'{o} {a} {b} {d}\n' for o,a,b,d in p))
print(len(rows),'jobs,',int(tot),'CPU-s')
