# SPDX-License-Identifier: Apache-2.0
"""Search q19/q20 together over their reachable signatures with shared auxiliaries."""
from sharing import *
def factprod(cols,all1):
    f=[0]
    for v in cols:f.extend([z^v for z in f])
    r=reducer([all1]+cols)
    tab={}
    for i,x in enumerate(f[1:],1):
        for j in range(1,i):
            v=x&f[j]
            red=r(v)
            if red and red not in tab:tab[red]=(i,j,v)
    return list(tab.values())
def probe(cols,all1,tgt,budget):
    n=len(cols)
    pp=list(combinations0(n))
    products=[cols[i]&cols[j] for i,j in pp]
    aff,null=affine_space([all1]+cols+products,tgt)
    if aff is None:return
    # Search all equivalences of the resulting quadratic on the valid input set.
    for i in range(1<<min(len(null),14)):
        if i:aff^=null[(i&-i).bit_length()-1]
        r=rank_decomp(aff,n,pp)
        if len(r[0])<=budget:return r
def combinations0(n):return itertools.combinations(range(n),2)
def main():
    data=np.load(ROOT/'analysis/joint.npy')
    X=data[[10,2,3,4,5,6]]
    y19=data[13];y20=data[15]
    all1,cols,t19,f=masks(X,y19)
    t20=masks(X,y20)[2]
    choices=json.loads((ROOT/'analysis/sharing.json').read_text())
    hits=[]
    for ij,_,_ in choices.values():
        u,v=ij
        g=f[u]&f[v]
        expr=probe(cols+[t19,g],all1,t20,1)
        if not expr:raise RuntimeError('invalid shared product')
        count=0
        for a,b,h in factprod(cols+[g],all1):
            rec=probe(cols+[g,h],all1,t19,2)
            if rec is not None:
                obj=dict(g=ij,h=[a,b],q19=rec,q20=expr)
                print('solution',obj,flush=True)
                hits.append(obj)
                (ROOT/'analysis/joint_solutions.json').write_text(json.dumps(hits,indent=2))
                count+=1
                if count>=3:break
        print('finished',ij,count,flush=True)
    print('solutions',len(hits),flush=True)
if __name__=='__main__':main()
