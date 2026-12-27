# SPDX-License-Identifier: Apache-2.0
"""Test permutations and exact sign gauges against the observed 16-way bank code."""
from synth import *
from chem import step,decode
def rank47(a):
    x=a[:1216].reshape(76,16,5)
    x=x^x[:,:1]^x[:1]^x[:1,:1]
    return len(span(wordcols(x[1:,1:].reshape(-1,5))))
def ranks(w):
    return [rank47(w[:,5*k:5*k+5]^(w[:,5*k-5:k*5] if k else 0)) for k in range(15)]
def sign(w,edges):
    v=decode(w*step,edges)
    z=np.empty_like(w)
    for k in reversed(range(75)):
        a,b=edges[k]
        x,y=v[:,a].copy(),v[:,b].copy()
        n=np.rint(np.arctan2(y,x)/step).astype(int)
        q=(n%64)^(((n>>5)&1)<<6)
        z[:,k]=q
        v[:,a]=np.hypot(x,y)*np.where(((n-q)%128)==0,1.,-1.)
    return z
def test():
    z=dict(np.load('guarded.npz'))
    w=z['angle_words'];e=z['tree_edges'];v=decode(step*w,e)
    base=ranks(w)
    rz=sign(w,e);u=decode(step*rz,e)
    mag=float(np.max(np.minimum(np.max(abs(v-u),axis=1),np.max(abs(v+u),axis=1))))
    assert np.all((rz>>6)==((rz>>5)&1)) and mag<1.e-12
    rep=dict(original=base,original_sum=sum(base),existing_signed_exceptions=int(np.count_nonzero((w>>6)^((w>>5)&1))),
             signed=ranks(rz),signed_max_vector_difference_up_to_sign=mag,changed_words=int(np.sum(rz!=w)))
    rng=np.random.default_rng(954244)
    def score(name,perms):
        results=[]
        for p in perms:
            assert np.array_equal(np.sort(p),np.arange(A))
            results.append(sum(ranks(w[p])))
        rep[name]=dict(count=len(results),minimum=min(results),maximum=max(results),mean=np.mean(results))
    def rows(mode):
        for trial in range(24):
            p=np.arange(A)
            b=p[76:].reshape(9,127)
            if mode=='r':b[:]=b[rng.permutation(9)]
            if mode=='any':
                for block in b:rng.shuffle(block)
            if mode=='banks':
                for i in range(9):
                    start=(76+i*127+15)//16;end=(76+(i+1)*127)//16
                    d=p[start*16:end*16].reshape(-1,16);d[:]=d[rng.permutation(len(d))]
            yield p
    for m in ['r','any','banks']:score(m,rows(m))
    # Swap any two commuting rotations across an interval where each can
    # move independently. Re-evaluate only the affected deltas.
    tests=[];best=sum(base);improving=None
    for i in range(75):
        occupied=set()
        for j in range(i+1,75):
            if occupied.intersection(e[i]):break
            if set(e[i]).isdisjoint(e[j]) and not occupied.intersection(e[j]):
                w2=w.copy();w2[:,[i,j]]=w2[:,[j,i]]
                affected=sorted(k for k in {i//5,j//5,i//5+1,j//5+1} if k<15)
                value=sum(base)
                for k in affected:value+=rank47(w2[:,5*k:5*k+5]^(w2[:,5*k-5:k*5] if k else 0))-base[k]
                tests.append(value)
                if value<best:best=value;improving=(i,j)
            occupied.update(e[j])
    rep['commuting_swaps']=dict(count=len(tests),minimum=min(tests),ties=tests.count(sum(base)),improving=improving)
    rep['dead_words']=int(np.sum(deadmask(w,e)))
    print(json.dumps(rep,indent=2))
    Path('gauges.json').write_text(json.dumps(rep,indent=2)+'\n')
if __name__=='__main__':test()
