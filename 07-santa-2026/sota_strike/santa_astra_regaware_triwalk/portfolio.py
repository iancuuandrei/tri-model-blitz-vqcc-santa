import csv, json, statistics, hashlib, collections, sys, os, subprocess
from pathlib import Path
here = Path(__file__).resolve().parent
proj = here.parents[1]
src = proj.parent / '00-alphaevolve-arena/research/sota_repos/zikuanqi-santa'
pfile = proj / 'data/official/puzzles.csv'
bfile = src / 'submission.csv'
dest = here/'submission_reg_triwalk.csv'
base_sha = '134d6ed94898cc8fd5ca9b981e6e05d1310aab9ab5b0eeacfb49c2d12d605a18'
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with open(f, encoding='utf-8-sig', newline='') as h:
        yield from csv.DictReader(h)
def savecsv(f, r):
    with f.open('w', newline='', encoding='utf-8') as out:
        w=csv.DictWriter(out, list(r[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(r)
def read():
    assert sha(bfile) == base_sha
    P={r['id']:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers'])) for r in rows(pfile)}
    B={r['id']:json.loads(r['program']) for r in rows(bfile)}
    assert len(P)==len(B)==1000 and P.keys()==B.keys() and sum(map(len,B.values()))==123788
    return P,B

def replay(p,prog):
    S,T,L,R=p
    reg=S+[0]*(R-len(S))
    values=set(S)
    n=len(prog)
    live=set()
    peaks=[]; needs=[]; dup=0; dead=0; widths=[]; divs=0
    for op,a,b,c in prog:
        assert all(0<=j<R for j in (a,b,c)) and reg[a] and reg[b] and op in ['+','-','*','/']
        x,y=reg[a],reg[b]
        if op=='/':
            assert x%y==0
            divs+=1
        z=x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        assert 0<z<=L
        reg[c]=z
        dup+=z in values
        values.add(z)
        widths.append(z.bit_length())
    assert set(T)<=values
    for op,a,b,c in reversed(prog):
        needs.append(len(live|{c}))
        live.discard(c)
        live.update((a,b))
        peaks.append(len(live))
    lb=len(set(T)-set(S))
    return dict(ops=n,lower_bound=lb,above_lb=n-lb,starts=len(S),targets=len(T),bits=max(T).bit_length(),limit_bits=L.bit_length(),
                family=f'{(max(T).bit_length()+9)//10*10}b',peak_live=max(peaks,default=0),steps48=peaks.count(48),
                steps47plus=sum(x>=47 for x in peaks),peak_write=max(needs,default=0),writes48=needs.count(48),duplicate_writes=dup,divisions=divs)
def block(pid,p,prog):
    S,T,L,R=p
    return ' '.join(map(str,['P',pid,len(S),*S,len(T),*T,L,R,len(prog)]))+'\n'+''.join(' '.join(map(str,x))+'\n' for x in prog)
def profile():
    P,B=read()
    A=[dict(id=k,**replay(p,B[k])) for k,p in P.items()]
    A.sort(key=lambda r:-(r['above_lb']+r['steps48']*.25+r['steps47plus']*.08))
    for j,r in enumerate(A,1): r['priority_rank']=j
    savecsv(here/'profile.csv',A)
    for count in (1000,320):
        keys=[r['id'] for r in A[:count]]
        (here/f'top{count}.pfmt').write_text(''.join(block(k,P[k],B[k]) for k in keys),encoding='utf8',newline='\n')
    print({k:sum(r[k] for r in A) for k in ('ops','lower_bound','above_lb','duplicate_writes')})
    for subset in (A,[r for r in A if r['ops']>=200],A[:320]):
        x=[r['steps48'] for r in subset if r['peak_live']==48]
        print('n',len(subset),'wall',len(x),'min/median/max',min(x),statistics.median(x),max(x),'avg',statistics.mean(x))
    print('dup',[(r['id'],r['duplicate_writes']) for r in A if r['duplicate_writes']][:45])
    print('bits',collections.Counter(r['bits'] for r in A));print('ops',max(r['ops'] for r in A))
    print('limits',collections.Counter(r['limit_bits'] for r in A))
    print('by size',[(q,len(g),round(statistics.mean(r['ops'] for r in g),2),sum(r['peak_live']==48 for r in g)) for q in sorted(set(r['family'] for r in A)) if (g:=[r for r in A if r['family']==q])])
if __name__=='__main__' and sys.argv[1]=='profile': profile()
