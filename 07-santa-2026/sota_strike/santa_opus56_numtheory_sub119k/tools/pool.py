"""pool.py <A|B> [files...] : admit engine output into the best-program pool of a track.
Every program is replayed by the exact Python referee (tools/elf.py) before it is admitted; the pool keeps the shortest one per puzzle.
Track A is seeded with the frontier csv; track B starts empty (constructor output of this session only). Lineage of each row is logged."""
import sys, json, os, glob, time; sys.path.insert(0,'tools')
from elf import *
T=sys.argv[1]; files=sys.argv[2:] or sorted(glob.glob(f'pool/{T}/*.prog'))
P=load_puzzles(PUZ); BF=f'data/best{T}.json'; SF=f'data/seen{T}.json'
def rd(path):
    L=open(path).read().split('\n'); i=0
    while i<len(L):
        if L[i].startswith('J ') or L[i].startswith('R '):
            f=L[i].split(); id=f[1]; n=int(f[-1])
            body=L[i+1:i+1+n]
            if len(body)<n or (len(body)==n and i+1+n>=len(L)): return   # file still being written: last block incomplete
            try: yield id,[[a[0],int(a[1]),int(a[2]),int(a[3])] for a in (l.split() for l in body)]
            except (IndexError,ValueError): return
            i+=1+n
        else: i+=1
if os.path.exists(BF): best=json.load(open(BF))
else:
    best={}
    if T=='A':
        for k,v in load_progs(FRONT,P).items(): best[k]={'n':len(v),'prog':v,'src':'frontier 123778'}
seen=json.load(open(SF)) if os.path.exists(SF) else {}
F=load_progs(FRONT,P); new=imp=bad=0; gain=0; log=open(f'data/pool{T}_log.jsonl','a'); recs=[]
for f in files:
    st=os.stat(f); key=os.path.basename(f)
    if seen.get(key)==[st.st_size,int(st.st_mtime)]: continue
    for id,prog in rd(f):
        try: n,_=replay(P[id],prog)
        except ValueError as e: bad+=1; print('BAD',f,id,e); continue
        o=best.get(id)
        if o is None or n<o['n']:
            if o is None: new+=1
            else: imp+=1; gain+=o['n']-n
            if n<len(F[id]): recs.append((id,len(F[id]),n,key))
            best[id]={'n':n,'prog':prog,'src':key}; log.write(json.dumps({'t':int(time.time()),'id':id,'old':o and o['n'],'new':n,'src':key})+'\n')
    seen[key]=[st.st_size,int(st.st_mtime)]
json.dump(best,open(BF+'.tmp','w'),separators=(',',':')); os.replace(BF+'.tmp',BF); json.dump(seen,open(SF,'w'))
tot=sum(b['n'] for b in best.values()); fr=sum(len(F[k]) for k in best)
print(f'track {T}: {len(best)} puzzles, total {tot}, frontier on the same puzzles {fr} (diff {tot-fr:+d}); new {new}, improved {imp} (gain {gain}), bad {bad}')
for r in recs: print('BELOW FRONTIER',*r)
