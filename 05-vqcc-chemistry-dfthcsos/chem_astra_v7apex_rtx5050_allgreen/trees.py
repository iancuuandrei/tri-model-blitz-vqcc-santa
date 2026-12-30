# SPDX-License-Identifier: Apache-2.0
"""Local tree search. Optimize interchanges across the cluster boundaries."""
import numpy as np
from geometry import row_mass,stats,STEP
from functools import lru_cache

def improved(u,w,roots):
    # Directions with very high curvature are adjustable early during locking.
    # Price isolated low-curvature splits more heavily than standard p(h).
    strength=4*row_mass(u,w)
    @lru_cache(maxsize=1400)
    def mass(node):
        if isinstance(node,int):return u[:,node]**2
        return mass(node[0])+mass(node[1])
    @lru_cache(maxsize=40000)
    def charge(node):
        if isinstance(node,int):return 0.
        a,b=node
        h=mass(node)*strength
        p=h/(1+(h/3.e-7)**.57)
        theta=np.arctan2(np.sqrt(mass(b)),np.sqrt(mass(a)))/STEP
        penalty=(theta-np.rint(theta))**2*12
        return float(p@(.86+.14*penalty))
    @lru_cache(maxsize=40000)
    def objective(node):
        if isinstance(node,int):return 0.
        return charge(node)+objective(node[0])+objective(node[1])
    def tree(edges):
        sub=list(range(76))
        for p,c in edges[::-1]:sub[p]=(sub[p],sub[c])
        return sub[0]
    def height(node):
        return 0 if isinstance(node,int) else 1+max(map(height,node))
    def nni(node,depth):
        if isinstance(node,int):return node
        a,b=map(lambda z:nni(z,depth+1),node)
        choices=[(a,b)]
        for x,y in [(a,b),(b,a)]:
            if isinstance(x,int):continue
            i,j=x
            choices.extend([((i,y),j),((j,y),i)])
        if not isinstance(a,int) and not isinstance(b,int):
            choices.extend([((a[0],b[0]),(a[1],b[1])),((a[0],b[1]),(a[1],b[0]))])
        return min([z for z in choices if depth+height(z)<=10] or [(a,b)],key=objective)
    candidates=[]
    for root in roots:
        init=node=tree(root)
        for _ in range(16):
            new=nni(node,0)
            if objective(new)>=objective(node)-1.e-14:break
            node=new
        candidates.append((objective(node),node,objective(init)))
    score,winner,old=min(candidates,key=lambda x:x[0])
    out=[]
    def visit(node,d):
        if isinstance(node,int):return node
        a,b=sorted([visit(child,d+1) for child in node])
        out.append((d,a,b))
        return a
    assert visit(winner,0)==0
    return np.array(sorted(out),dtype='<i8')[:,1:].copy(),dict(proxy_before=old,proxy_after=score)

if __name__=='__main__':
    from physics import HERE
    import states,sys
    z=states.read(HERE/'runs'/sys.argv[1]/'continuous'/sys.argv[2])
    u,w,edges=z['u'],z['w'],z['edges']
    print('original',stats(u,w,edges))
    new,info=improved(u,w,[edges])
    print('refined',info,stats(u,w,new))
