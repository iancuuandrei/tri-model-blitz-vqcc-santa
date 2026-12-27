"""overlap.py a.jobs b.jobs : share of internal (non target/start) values of a that occur in b"""
import sys; sys.path.insert(0,'tools')
from elf import *
P=load_puzzles()
def lj(fn):
    out={}; L=open(fn).read().split('\n'); i=0
    while i<len(L) and L[i].startswith('J '):
        _,k,_,_,n=L[i].split(); n=int(n); out[k]=[[x.split()[0]]+[int(y) for y in x.split()[1:]] for x in L[i+1:i+1+n]]; i+=1+n
    return out
A,B=lj(sys.argv[1]),lj(sys.argv[2])
for k in B:
    p=P[k]; t=set(p.targets)|set(p.starts); a=set(replay(p,A[k])[1])-t; b=set(replay(p,B[k])[1])-t
    big=[x for x in a if x>2000]
    print(k[-4:], len(A[k]), len(B[k]), 'internal',len(a),'kept',len(a&b), '| >2000:',len(big),'kept',sum(x in b for x in big))
