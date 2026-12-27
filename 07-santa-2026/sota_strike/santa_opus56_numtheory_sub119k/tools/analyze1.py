import sys, csv, json, math, collections, statistics as st
sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(); F=load_progs(FRONT,P); C=load_progs(CLEAN,P)
PR=list(csv.DictReader(open(os.path.join(ROOT,'data','official','practice_puzzles.csv'))))
def feat(S,T,L):
    T=sorted(T); b=[math.log2(t) for t in T]
    span=b[-1]-b[0] if len(T)>1 else 0
    near=sum(1 for x,y in zip(T,T[1:]) if (y-x)*1024<y)
    gx=0
    for s in S:
        if s>1: gx=max(gx,sum(1 for t in T if t%s==0)/len(T))
    return dict(ns=len(S),mt=len(T),maxS=max(S),bL=math.log2(L),span=span,near=near,head=math.log2(L)-b[-1],div=gx,minb=b[0])
rows=[]
for r in PR:
    f=feat(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit'])); f['fam']=r['family']; f['tier']=r['design_tier']; rows.append(f)
for fam in ('tiny','independent','shared','multiplicative','mixed'):
    g=[x for x in rows if x['fam']==fam]
    print(fam,len(g)); 
    for k in ('ns','mt','maxS','bL','span','near','head','div','minb'):
        v=sorted(x[k] for x in g); print('   %-5s min %.2f q10 %.2f med %.2f q90 %.2f max %.2f'%(k,v[0],v[len(v)//10],v[len(v)//2],v[9*len(v)//10],v[-1]))
