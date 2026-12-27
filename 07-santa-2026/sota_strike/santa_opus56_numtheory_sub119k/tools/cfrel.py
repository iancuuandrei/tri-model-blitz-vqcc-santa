"""pairs of targets sharing a hidden hub: T_i ~ a_i*H + e_i  -> a_j*T_i - a_i*T_j unusually small (continued fractions)"""
import sys, math; sys.path.insert(0,'tools')
from rel import *
def cf(x,y,amax):
    # convergents p/q of x/y
    p0,q0,p1,q1=0,1,1,0; a,b=x,y; out=[]
    while b:
        k=a//b; p0,q0,p1,q1=p1,q1,k*p1+p0,k*q1+q0; a,b=b,a-k*b
        if p1>amax and q1>amax: break
        out.append((p1,q1,x*q1-y*p1))
    return out
def pairs(T,smin=8):
    R=[]
    for i,x in enumerate(T):
        for y in T[:i]:
            best=None
            for p,q,r in cf(x,y,1<<30):
                s=math.log2(y)-math.log2(max(1,abs(r)))-math.log2(q)   # bits better than random (|r|~y/q)
                if best is None or s>best[0]: best=(s,p,q,r)
            if best and best[0]>=smin: R.append((best[0],x,y)+best[1:])
    return sorted(R,reverse=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k in PR: S,T,L,fam=PR[k]
        else: p=load_puzzles()[k]; S,T,L,fam=p.starts,p.targets,p.L,'?'
        print('==',k,fam,S,len(T))
        for s,x,y,p,q,r in pairs(T,7)[:40]: print('%.1f  %d*%d - %d*%d = %d'%(s,q,x,p,y,r))
