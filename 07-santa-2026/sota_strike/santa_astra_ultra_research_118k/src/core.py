"""Independent exact replay and evidence handling for Santa DAG experiments.
Run with python -B from this experiment's root. Every artifact goes under ROOT.
"""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def env():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):
        os.environ[k]='1'
    for k in ('TMP','TEMP','TMPDIR'): os.environ[k]=str(ROOT/'tmp')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
env()
import csv,json,hashlib,subprocess,re,math
from dataclasses import dataclass
from collections import Counter,defaultdict
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    p=ROOT/p
    assert p.resolve().is_relative_to(ROOT)
    with p.open('w',encoding='utf8',newline='\n') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')
def rows(p):
    with open(p,'r',encoding='utf-8-sig',newline='') as f:
        out={}
        for r in csv.DictReader(f):
            assert r['id'] not in out
            out[r['id']]=r
        return out
def table(p,rs):
    p=ROOT/p
    assert p.resolve().is_relative_to(ROOT)
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0].keys(),lineterminator='\n')
        w.writeheader(); w.writerows(rs)
INPUTS=json.loads((ROOT/'inputs.json').read_text(encoding='utf-8-sig'))
PATHS=[Path(r['path']) for r in INPUTS]
PUZZLES,VERIFIER,FRONTIER,SCRATCH=PATHS[:4]
PRIORITY=PATHS[5]
LABELS=FRONTIER.with_name('gains.csv')
IDS=(ROOT/'cohort.txt').read_text().split()
assert len(set(IDS))==len(IDS)==12
@dataclass
class Puzzle:
    id:str
    starts:list
    targets:list
    limit:int
    k:int
    family:str
    @property
    def bits(self): return math.log2(self.limit)
    @property
    def bin(self): return int((self.bits+5)//10)*10
def load():
    labs=rows(LABELS)
    return {i:Puzzle(i,json.loads(z['starting_values']),json.loads(z['targets']),int(z['value_limit']),int(z['registers']),labs[i]['family']) for i,z in rows(PUZZLES).items()}
def programs(path=FRONTIER):
    return {i:json.loads(z['program']) for i,z in rows(path).items()}
def dump_programs(path,pr):
    table(path,[dict(id=i,program=json.dumps(x,separators=(',',':'))) for i,x in pr.items()])
def opval(op,x,y,limit):
    if op=='+': z=x+y
    elif op=='-': z=x-y
    elif op=='*': z=x*y
    elif op=='/' and y>0 and x%y==0: z=x//y
    else: raise ValueError((op,x,y))
    if not 0<z<=limit: raise ValueError((op,x,y,z,limit))
    return z

class Graph:
    """SSA nodes count writes (including rematerialized values). Inputs occupy 0..s-1."""
    def __init__(self,p,prog,strict=True):
        self.p=p; self.prog=prog
        self.s=s=len(p.starts); self.n=n=s+len(prog)
        self.v=v=p.starts.copy()
        self.parents=pa=[()] * s; self.op=op=['i']*s
        self.dest=list(range(s))
        self.uses=uses=[[] for _ in range(n)]
        self.first=first={x:i for i,x in enumerate(v)}
        self.reg=reg=list(range(s))+[None]*(p.k-s)
        if len(prog)>4096: raise ValueError('program too long')
        for u,(o,a,b,d) in enumerate(prog,s):
            if any(type(r)!=int or r<0 or r>=p.k for r in (a,b,d)): raise ValueError((p.id,u,a,b,d))
            x,y=reg[a],reg[b]
            if x is None or y is None: raise ValueError((p.id,u,a,b,d))
            z=opval(o,v[x],v[y],p.limit)
            v.append(z); pa.append((x,y)); op.append(o); self.dest.append(d)
            uses[x].append(u); uses[y].append(u); first.setdefault(z,u)
            reg[d]=u
        self.missing=sorted(set(p.targets)-set(v))
        if self.missing and strict: raise ValueError((p.id,'missing',self.missing))
        self.roots={first[t] for t in p.targets if t in first and first[t]>=s}
        self.cover=[0]*n
        self.last=[max(a,default=i) for i,a in enumerate(uses)]
        for j,t in enumerate(p.targets):
            if t in first: self.cover[first[t]]|=1<<j
        for u in range(n-1,s-1,-1):
            for x in pa[u]: self.cover[x]|=self.cover[u]
        live={i for i in range(s) if uses[i]}
        self.width=[]; self.dest_width=[]
        for u in range(s,n):
            self.width.append(len(live))
            for x in pa[u]:
                if self.last[x]==u: live.discard(x)
            self.dest_width.append(len(live)+1)
            if uses[u]: live.add(u)
        self.peak=max(self.width+self.dest_width+[0])
        assert self.peak<=p.k and not live
    def export(self,folder='data'):
        with (ROOT/folder/(self.p.id+'.txt')).open('w',encoding='ascii',newline='\n') as f:
            print(self.s,len(self.p.targets),len(self.prog),self.p.k,self.p.limit,file=f)
            print(*self.p.starts,file=f);print(*self.p.targets,file=f)
            for u in range(self.s,self.n):
                print(self.op[u],*self.parents[u],self.v[u],file=f)
    def inspect(self):
        for i,x in enumerate(self.v):
            print('%3d %s %19d %s %s %s %s %s'%(i,'*' if i in self.roots else ' ',x,self.op[i],str(self.parents[i]).ljust(10),str(self.uses[i]).ljust(14),self.cover[i].bit_count(),self.width[i-self.s] if i>=self.s else 'i'))

def verify(path,inp=PUZZLES,label=None):
    cmd=[str(VERIFIER),'verify','--input',str(inp),'--submission',str(path)]
    out=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf8')
    match=re.search(r'VERIFIED puzzles=(\d+) score=(\d+) coverage=InitialAndWrites input_sha256=([a-f0-9]+) submission_sha256=([a-f0-9]+)',out.stdout)
    if out.returncode or not match: raise ValueError([cmd,out.stdout,out.stderr])
    n,score,di,ds=match.groups()
    assert di==digest(inp) and ds==digest(path)
    pr=programs(path)
    assert int(score)==sum(map(len,pr.values())) and int(n)==len(pr) and set(pr)==set(rows(inp))
    r=dict(command=cmd,exit_code=out.returncode,stdout=out.stdout,stderr=out.stderr,puzzles=int(n),score=int(score),input_sha256=di,submission_sha256=ds)
    if label: save('evidence/'+label+'.json',r)
    return r
def prepare():
    for z in INPUTS: assert digest(z['path'])==z['sha256'].lower(),z['path']
    P=load(); A=programs(); B=programs(SCRATCH); rank=rows(PRIORITY)
    assert len(P)==1000 and P.keys()==A.keys()==B.keys()
    e={'A':verify(FRONTIER),'B':verify(SCRATCH),'labels_sha256':digest(LABELS),'cohort_sha256':digest(ROOT/'cohort.txt')}
    assert e['A']['score']==123778 and e['B']['score']==134048
    pops=Counter()
    for i,p in P.items():
        a=Graph(p,A[i]); b=Graph(p,B[i])
        if i in rank: assert int(rank[i]['len_ref'])==len(a.prog)
        if a.n>len(set(a.v)): print('A rematerialized',i,[(x,n) for x,n in Counter(a.v).items() if n>1])
        for track,g in [('A',a),('B',b)]:
            pops[track+'_writes']+=len(g.prog)
            pops[track+'_dead']+=g.cover[g.s:].count(0)
            pops[track+'_recompute']+=g.n-len(set(g.v))
        a.export()
    e['replayed']=dict(pops)
    inp=rows(PUZZLES)
    table('data/cohort.csv',[inp[i] for i in IDS])
    for name,q in [('A',A),('B',B)]:
        path=ROOT/f'data/{name}12.csv'
        dump_programs(path,{i:q[i] for i in IDS})
        e[name+'12']=verify(path,ROOT/'data/cohort.csv')
    d=[dict(id=i,family=P[i].family,bits=P[i].bits,targets=len(P[i].targets),rank=list(rank).index(i)+1 if i in rank else None,LB48=int(rank[i]['LB48']) if i in rank else None,A=len(A[i]),B=len(B[i]),peak=Graph(P[i],A[i]).peak) for i in IDS]
    table('data/cohort_meta.csv',d);e['cohort']=d
    print(json.dumps(e,indent=1));save('evidence/base.json',e)
if __name__=='__main__':
    if len(sys.argv)>1:
        i='scored_'+sys.argv[1]
        Graph(load()[i],programs()[i]).inspect()
    else: prepare()
