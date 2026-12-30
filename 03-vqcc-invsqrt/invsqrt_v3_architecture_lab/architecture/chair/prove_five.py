"""An algebraic obstruction to a separate q26 reconstruction with four products.
Input coordinates are the 32 nonconstant, nontarget wires at KMB cut 11423.
Hypotheses: the original cut values, zero scratch, no other saved information.
Run with python -B prove_five.py. The optional switch --replay checks a second
data simulator with random HMR results. Neither routine changes key13.
"""
from pathlib import Path
import math,sys,os,json,tempfile,subprocess,hashlib,itertools
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from probe_window import classical,load,key,N
from audit_compare import bits_to_int
H=[15,16,17,18,19,20,21,8,9,10,11,12,13,14,29,27,34]
L=[0,1,2,3,4,5,6,7,22,23,24,25,28,30,31]

def trajectory():
    assert sorted(H+L+[26,32,33,35])==list(range(36))
    q=classical(load('key13'),[11423],0)[11423]
    assert [i for i,w in enumerate(q) if not w]==[32,33,35]
    E=bits_to_int(q,[26]+H);L0=bits_to_int(q,L)
    del q
    if '--replay' in sys.argv:
        sys.path.insert(0,r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts')
        import qhdl_bitsim as B
        src=key/'invsqrt.kmx'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='4fe910e8a1775f297d9f05ae74e572352e43e13f717703236a443d9644a52905'
        op,_,xq=B.parse_kmx(src)
        for start in range(1,N+1,524288):
            xs=np.arange(start,min(start+524288,N+1),dtype=np.int64)
            s=B.BitSim(op,rows=xs,num_qubits=36,x_qubits=xq,outcome=545450+start)
            s.run(stop=11423)
            for w in [32,33,35]:assert not s.q[w].any()
            for word,coords in [(E,[26]+H),(L0,L)]:
                x=word[start-1:start-1+len(xs)]
                for j,w in enumerate(coords):
                    assert np.array_equal(B.unpack_bits(s.q[w],s.n),(x>>j)&1)
    return E,L0
def fw(z):
    x=z.astype(np.int64)
    for i in range(len(x).bit_length()-1):
        p=x.reshape(-1,2,1<<i)
        a,b=p[:,0].copy(),p[:,1].copy()
        p[:,0],p[:,1]=a+b,a-b
    return x
def count_masks(E,L0):
    with tempfile.TemporaryDirectory(dir=here)as folder:
        folder=Path(folder)
        exe=folder/'directions.exe'
        subprocess.run(['g++','-O3','-march=native','-std=c++17',str(here/'directions.cpp'),'-o',str(exe)],check=True)
        inputs=folder/'states.bin'
        np.column_stack((E,L0)).tofile(inputs)
        raw=folder/'reach.bin'
        subprocess.run([str(exe),str(inputs),str(raw)],check=True)
        return np.fromfile(raw,dtype=np.uint8).reshape((16,1<<17,2))
def kernels(vals):
    # With at most eight linear forms from H, every kernel direction must be
    # consistent, along with its whole kernel of >=512 elements.
    ok=vals[0].sum(axis=-1)<2
    sizes=[int(ok.sum())]
    while True:
        counts=fw(fw(ok)**2)//(1<<17)
        last=ok&(counts>=512)
        if np.array_equal(ok,last):break
        ok=last;sizes.append(int(ok.sum()))
    assert 512<=len(np.flatnonzero(ok))<1024 and all((z&127)==0 for z in np.flatnonzero(ok))
    # Therefore dim(kernel)=9 inside the ten remaining coordinates.
    V=np.arange(1024)
    masks=[];out=[]
    for p in range(1,1024):
        ids=V[np.bitwise_count(V&p)%2==0]<<7
        if not ok[ids].all():continue
        masks.append(p)
        # One representative of each linear functional on that hyperplane.
        pivot=p&-p
        A=V[V&pivot==0]
        ch=(np.bitwise_count(A[:,None]&(ids[None,:]>>7))&1).astype(int)
        cost=np.sum(vals[0,ids[None,:],ch^1],axis=1)
        for ix in np.flatnonzero(cost==0):
            beta=int(A[ix])
            # Rank eight on H means that every external L-bit difference has
            # an H lift to the full kernel. Check all 256 cosets and 2 signs.
            w=(np.arange(256)&127)^((np.arange(256)>>7)*pivot<<7)
            choices=[]
            for j in range(1,16):
                bad=np.stack([np.sum(vals[j,w[:,None]^ids[None,:],ch[ix,:]^e^1],axis=1)
                               for e in [0,1]],axis=1)
                found=[(int(u),int(v))for u,v in zip(*np.where(bad==0))]
                choices.append(found)
            assert all(x==[(0,0)] for x in choices)
            out.append(dict(mask=p,beta=beta,only_external_coset_and_sign=[0,0],checked_external_units=15))
    assert masks==[256,512] and [c['beta'] for c in out]==[512,0]
    return sizes,out

def monomial_screen(data,n,degree):
    points=sorted(data)
    X=[sum(((x>>j)&1)<<i for i,x in enumerate(points)) for j in range(n)]
    one=(1<<len(points))-1
    Y=sum(data[x]<<i for i,x in enumerate(points))
    piv={}
    def reduce(v):
        while v:
            p=v.bit_length()
            if p not in piv:break
            v^=piv[p]
        return v
    def add(v):
        v=reduce(v)
        if v:piv[v.bit_length()]=v
    def term(idx):
        v=one
        for j in idx:v&=X[j]
        return v
    for j in range(degree):
        for t in itertools.combinations(range(n),j):add(term(t))
    rank=len(piv); assert reduce(Y)
    # If exactly four products made degree five, its degree-five component
    # would be the product of five linear forms modulo terms of degree <=4.
    # Enumerate subspaces once, using unique reduced-row-echelon bases.
    lin=[0]
    for x in X:lin.extend([a^x for a in lin])
    count=0;good=0
    for a in itertools.combinations(range(n),degree):
        opts=[[1<<i] for i in a]
        for pos,z in enumerate(a):
            for j in range(z+1,n):
                if j not in a:opts[pos].extend([v^(1<<j) for v in opts[pos]])
        for s in itertools.product(*opts):
            v=one
            for u in s:v&=lin[u]
            count+=1
            if not reduce(v^Y):good+=1
    for t in itertools.combinations(range(n),degree):add(term(t))
    return dict(care=len(points),rank4=rank,rank5=len(piv),fits_degree_5=(reduce(Y)==0),
                subspaces=count,compatible=good)
def main():
    E,L0=trajectory()
    vals=count_masks(E,L0)
    sizes,options=kernels(vals)
    for o in options:
        raw=((E>>1)&127)|((np.bitwise_count((E>>8)&o['mask'])&1).astype(np.uint32)<<7)
        y=(E&1)^(np.bitwise_count((E>>8)&o['beta'])&1).astype(np.uint32)
        z=np.unique(2*raw+y)
        assert len(z)==len(set(z>>1))
        data={int(x>>1):int(x&1)for x in z}
        o.update(monomial_screen(data,8,5))
        assert o['subspaces']==97155 and not o['compatible']
    # Positive control at the harder partial support. The known degree-five
    # product of the low five variables is detected even with quadratic noise.
    positive=monomial_screen({x:int(x&31==31)^int((x&96)==96)for x in data},8,5)
    assert positive['compatible']>0
    result=dict(H=H,L=L,kmb_cut=11423,cases=N,screen_sizes=sizes,options=options,
                replay='qhdl random outcomes and zero-path KMB' if '--replay' in sys.argv else 'zero-path KMB',
                positive_control=positive,min_products=5,max_net_fixed_gain=6.25,
                best_possible_fixed_score=59869.13499727274-6.25*36,
                scope='Separate q26, fixed other coordinates, no retained extra features. No statement about changing a row or embedding restoration in the next addition.')
    print(json.dumps(result,indent=2))
    (here/'five_bound.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
