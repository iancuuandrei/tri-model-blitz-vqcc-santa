import sys; sys.path.insert(0,'tools')
from elf import *
from collections import Counter, defaultdict
import statistics as st
P=load_puzzles(PUZ); F=load_progs(FRONT,P); C=load_progs(CLEAN,P)
def feat(p,prog):
    der,order=ssa(p,prog); big=max(t.bit_length() for t in p.targets); q=[0]*10
    for v in der: q[min(9,int(10*(v.bit_length()-0.5)/big))]+=1
    T=set(p.targets); form=Counter()
    for t in T:
        if t not in der: form['start']+=1; continue
        o,a,b=der[t]; g=max(a,b); s=min(a,b)
        if o in '+-':
            d=der.get(g if o=='+' or True else a)
            if d and d[0]=='*' and min(d[1],d[2]).bit_length()>big*0.35: form['bal']+=1
            elif d and d[0]=='*': form['mul']+=1
            else: form['add']+=1
        else: form[o]+=1
    return len(der),q,form
rows=[]
for k,p in P.items():
    if len(F[k])<100: continue
    b=[t.bit_length() for t in p.targets]; n,q,f=feat(p,F[k]); n2,q2,f2=feat(p,C[k]); rows.append((k,len(p.starts),len(p.targets),st.median(b),max(b),n,q,f,n2,q2,f2))
g=defaultdict(list)
for r in rows: g[(round(r[3]),)].append(r)
print('median target bits: puzzles | mean n front clean | decile histogram front | clean | balanced share front clean')
for k in sorted(g):
    R=g[k]
    if len(R)<5: continue
    m=lambda i,j: ' '.join(f'{st.mean(r[i][j_] for r in R):4.0f}' for j_ in range(10)); T=sum(r[2] for r in R)
    print(k[0],len(R),f'| {st.mean(r[5] for r in R):.1f} {st.mean(r[8] for r in R):.1f} |',m(6,0),'|',m(9,0),f"| bal {sum(r[7]['bal'] for r in R)/T:.2f} {sum(r[10]['bal'] for r in R)/T:.2f} mul {sum(r[7]['mul'] for r in R)/T:.2f} {sum(r[10]['mul'] for r in R)/T:.2f} add {sum(r[7]['add'] for r in R)/T:.2f} {sum(r[10]['add'] for r in R)/T:.2f} pure* {sum(r[7]['*'] for r in R)/T:.2f} {sum(r[10]['*'] for r in R)/T:.2f}")
json.dump([(r[0],r[1],r[2],r[3],r[4],r[5],r[6],dict(r[7]),r[8],r[9],dict(r[10])) for r in rows],open('data/phase.json','w'))
