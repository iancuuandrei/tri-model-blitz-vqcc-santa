# P blocks (puzzle data only, no program) for the from-scratch constructor, split over k files
import sys; sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(PUZ); k=int(sys.argv[1]); f=[open(f'work/con/p{j}.txt','w',newline='\n') for j in range(k)]
for q,(i,p) in enumerate(P.items()): f[q%k].write(' '.join(map(str,['P',i,len(p.starts),*p.starts,len(p.targets),*p.targets,p.L,p.R,0]))+'\n')
