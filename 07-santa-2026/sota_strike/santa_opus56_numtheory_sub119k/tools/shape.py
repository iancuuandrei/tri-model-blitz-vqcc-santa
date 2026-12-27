"""shape.py ids source : derivation types of large values and shapes of private cones"""
import sys,json,collections
sys.path.insert(0,'tools'); from elf import *
rows={r[0]:r for r in json.load(open('data/rows.json'))}; P=load_puzzles(PUZ)
ids=['scored_%s'%x for x in sys.argv[1].split(',')]
for src in sys.argv[2:]:
    if src=='front': Q={k:[v] for k,v in load_progs(FRONT,P).items()}
    elif src=='clean': Q={k:[v] for k,v in load_progs(CLEAN,P).items()}
    else:
        Q={};cur=None
        for l in open(src):
            w=l.split()
            if w[0]=='R': cur=[]; Q.setdefault(w[1],[]).append(cur)
            else: cur.append((w[0],int(w[1]),int(w[2]),int(w[3])))
    ty=collections.Counter(); rcL=collections.Counter(); rcM=collections.Counter(); rcT=collections.Counter(); fT=collections.Counter(); sh=collections.Counter(); N=0; cl=collections.Counter()
    for i in ids:
        for pr in Q.get(i,[]):
            N+=1; top=2**(rows[i][2]*.72); p=P[i]; R=list(p.starts)+[0]*(64-len(p.starts)); V={s:None for s in p.starts}; T=set(p.targets)
            for o,x,y,d in pr:
                u,v=R[x],R[y]; r={'+':u+v,'-':u-v,'*':u*v,'/':u//v if v else 0}[o]; R[d]=r
                if r not in V: V[r]=(o,u,v)
            rc=collections.Counter(); us=collections.defaultdict(list)
            for v,e in V.items():
                if e:
                    for q in {e[1],e[2]}: rc[q]+=1; us[q].append(v)
            big=lambda v:v>top
            for v,e in V.items():
                if not e: continue
                if big(v):
                    o,a,b=e; ty[('T' if v in T else 'I')+' '+{(0,0):'m%sm',(1,0):'z%sm',(0,1):'m%sz',(1,1):'z%sz'}[(big(a),big(b))]%('*' if o=='*' else '/' if o=='/' else '+')]+=1
                    (rcT if v in T else rcL)[min(rc[v],6)]+=1
                else: rcM[min(rc[v],8)]+=1
            # private cones of targets
            def cone(t):
                C=set(); st=[t]; cnt=collections.Counter()
                while st:
                    x=st.pop(); e=V[x]
                    if not e: continue
                    for q in {e[1],e[2]}:
                        cnt[q]+=1
                        if cnt[q]==rc[q] and q not in T and V[q]: C.add(q); st.append(q)
                return C
            for t in T:
                if t in V and V[t]: C=cone(t); L=sum(big(q) for q in C); fT[len(C)]+=1; cl[(L,len(C)-L)]+=1
    print('==',src,N,'programs'); print('  large derivations per program:',' '.join('%s %.1f'%(k,v/N) for k,v in sorted(ty.items(),key=lambda x:-x[1])))
    print('  readers of large non-targets',{k:round(v/N,1) for k,v in sorted(rcL.items())},'| of targets',{k:round(v/N,1) for k,v in sorted(rcT.items())},'| of middle values',{k:round(v/N,1) for k,v in sorted(rcM.items())})
    print('  target cone size',{k:round(v/N,1) for k,v in sorted(fT.items())}); print('  cone (large,middle):',' '.join('%d,%d:%.1f'%(k[0],k[1],v/N) for k,v in cl.most_common(14)))
