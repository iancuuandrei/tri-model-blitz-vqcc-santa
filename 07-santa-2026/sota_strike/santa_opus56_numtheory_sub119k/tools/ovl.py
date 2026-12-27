import sys; sys.path.insert(0,'tools')
from elf import *
import math,collections
from priv import vals
P=load_puzzles(PUZ); C=load_progs(CLEAN); F=load_progs(FRONT)
def rep(path,base):
    for l in open(path):
        z=l.split(); i=z[1]; S=set(map(int,z[4:])); p=P[i]; st=set(p.starts); T=set(p.targets)
        V=set(v for v,_,_,_ in vals(p,base[i]))-st-T; S-=st; S-=T; h=collections.defaultdict(lambda:[0,0])
        for v in V:
            b=min(int(math.log2(v))//10,5); h[b][0]+=1; h[b][1]+=v in S
        print(i[7:],len(V),len(S),'kept by 10-bit octave class:',' '.join(f'{10*b}+:{h[b][1]}/{h[b][0]}' for b in sorted(h)))
rep(sys.argv[1],C if len(sys.argv)<3 else F)
