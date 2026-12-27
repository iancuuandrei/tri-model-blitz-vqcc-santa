import sys, math, csv, json
sys.path.insert(0,'tools')
from elf import *
PR={r['id']:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),r['family']) for r in csv.DictReader(open(os.path.join(ROOT,'data','official','practice_puzzles.csv')))}
def fac(n):
    r=[];d=2
    while d*d<=n and d<200000:
        while n%d==0: r.append(d); n//=d
        d+=1
    if n>1: r.append(n)
    return '.'.join(map(str,r))
def rels(S,T,pmax=2e-4):
    out=[]
    for i,a in enumerate(T):
        for b in T[i+1:]:
            q=(b+a//2)//a; e=b-q*a; p=2*abs(e)/a
            if p<pmax: out.append((p,a,q,e,b))
    return out
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k in PR: S,T,L,fam=PR[k]
        else:
            p=load_puzzles()[k]; S,T,L,fam=p.starts,p.targets,p.L,'?'
        print('=====',k,fam,'S',S,'L 2^%.1f'%math.log2(L),'m',len(T))
        rr=rels(S,T)
        by={}
        for p,a,q,e,b in rr: by.setdefault(b,[]).append((p,a,q,e))
        for t in T:
            print('%20d  %-40s'%(t,fac(t)), ' ; '.join('%d*%d%+d (p%.0e)'%(q,a,e,p) for p,a,q,e in sorted(by.get(t,[]))[:3]))
