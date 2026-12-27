"""compo.py ids file... : middle/large value counts per puzzle for each program source (front, clean, or .prog files)"""
import sys,json
sys.path.insert(0,'tools'); from elf import *
rows={r[0]:r for r in json.load(open('data/rows.json'))}; P=load_puzzles(PUZ)
ids=['scored_%s'%x for x in sys.argv[1].split(',')]
def vals(i,prog):
    p=P[i]; R=list(p.starts)+[0]*(64-len(p.starts)); V=set(p.starts)
    for o,x,y,d in prog:
        u,v=R[x],R[y]; R[d]={'+':u+v,'-':u-v,'*':u*v,'/':u//v if v else 0}[o]; V.add(R[d])
    return V
for src in sys.argv[2:]:
    if src=='front': Q={k:[v] for k,v in load_progs(FRONT,P).items()}
    elif src=='clean': Q={k:[v] for k,v in load_progs(CLEAN,P).items()}
    else:
        Q={};cur=None
        for l in open(src):
            w=l.split()
            if w[0]=='R': cur=[]; Q.setdefault(w[1],[]).append(cur)
            else: cur.append((w[0],int(w[1]),int(w[2]),int(w[3])))
    o=[];a=b=t=0
    for i in ids:
        for pr in Q.get(i,[]):
            top=2**(rows[i][2]*.72); V=vals(i,pr); m=sum(v<=top for v in V); l=sum(v>top for v in V); a+=m;b+=l;t+=1; o.append('%d:%d/%d'%(len(pr),m,l))
    if t: print('%-28s mean middle %.1f large %.1f | '%(src.split('/')[-1],a/t,b/t),' '.join(o))
