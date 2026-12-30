# SPDX-License-Identifier: Apache-2.0
"""Certificates for all 33 single-coordinate deletions. Derive sparse
integer relations on features common to both choices of the rounding bit.
Only verify() and exact integer distances are needed to check the result.
"""
from round_bound import *
def eliminate(j,db,ids):
    part=db[ids];word,e=profile(part,0,j);w1,e1=profile(part,1,j)
    same=(word==w1)&(e==e1)
    ids=ids[same];word=word[same];e=e[same]
    t=db['tol'][ids].astype(np.int64)
    A=features(word,j)
    scale=max(1,int(np.max(abs(e)))>>30)
    # This numerical optimization only selects support and signs.
    lp=linprog([0]*33+[-1],A_ub=np.c_[np.r_[A,-A],np.ones(2*len(A))],
               b_ub=np.r_[t-e,t+e]/(S*scale),bounds=(None,None),options=dict(threads=1))
    if not lp.success:return
    ix=np.flatnonzero(abs(lp.ineqlin.marginals)>1e-8)
    sgn=1-2*(ix>=len(A)).astype(np.int64)
    ix=ix%len(A)
    try:weights=relation(A[ix],sgn)
    except AssertionError:return
    signed=[x*int(y) for x,y in zip(weights,sgn)]
    distance=abs((sum(r*int(e[i])for i,r in zip(ix,signed))+(1<<60))%(1<<61)-(1<<60))
    num=sum(abs(r)*int(t[i])for i,r in zip(ix,signed))-distance
    if num>=0:return
    doc=dict(drop=j,x=(ids[ix]+1).tolist(),signed_weights=signed,numerator=num,denominator=sum(weights),period=1<<61)
    doc['upper_margin']=verify(doc)
    return doc
def run():
    db=cache()
    result=json.loads((HERE/'dual.json').read_text())
    for item in result:
        item['period']=1<<61
        verify(item)
    ceiling=result.pop()
    rng=np.random.default_rng(128)
    old=np.unique(np.r_[[v-1 for d in result+[ceiling]for v in d['x']],np.array(WITNESS)-1])
    hard=np.load(HERE/'slack.npy',mmap_mode='r')
    pool=hard[:2].min(axis=0).argsort()[:900]
    for j in range(2,33):
        doc=None
        for trial in range(18):
            if j<24 or trial==0:
                ix=np.unique(np.r_[old,pool,np.arange(300),rng.integers(0,N,size=800)])
            else:
                # Triangular rare classes keep the determinant small.
                idx=[]
                for k in range(8):
                    low=1<<(20-2*k)
                    high=min(4*low,N+1)
                    idx.extend(rng.integers(low,high,size=(60 if k==0 else 8))-1)
                ix=np.unique(idx)
            doc=eliminate(j,db,ix)
            if doc:break
        if doc:result.append(doc)
        print(j,len(doc['x'])if doc else '-',flush=True)
    inputs={k for r in result+[ceiling]for k in r['x']}
    print('covered',len(result),'distinct inputs',len(inputs),flush=True)
    save('deletions.json',dict(covered=len(result),distinct_inputs=len(inputs),cases=result,ceiling=ceiling))
if __name__=='__main__':run()
