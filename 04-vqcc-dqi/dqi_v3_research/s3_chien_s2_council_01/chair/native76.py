# SPDX-License-Identifier: Apache-2.0
"""Reproduce the exact common scaling at the physical F10 entry, with fresh S2 replay."""
from fixtures76 import *
def start():
    path=HOME/'astra_return'/'check.py'
    raw=ast.parse(path.read_text(encoding="utf-8-sig"))
    helpers=[n for n in raw.body if isinstance(n,ast.FunctionDef) and n.name in ['swap_if','start_state']]
    assert len(helpers)==2
    ns=dict(f=front,np=np,km=front.km,ki=front.ki,sq=front.sq,mul=mul,I=I)
    exec(compile(ast.Module(body=helpers,type_ignores=[]),str(path),'exec'),ns)
    return ns['start_state']
def sample_history():
    for row in hist_cases()[0]:
        z=p.d.trace(row,places());d,g=z['Df'],z['Nf']
        deriv=front.v.C.deriv(d)
        x=[i for i in range(1,4096) if not M.peval(d,i)]
        y=[M.div(M.peval(g,i),M.mul(M.peval(deriv,i),int(front.XU[i]))) for i in x]
        assert len(x)==row['weight'] and all(y)
        assert list(M.syndromes(dict(zip(x,y)))[1:])==row['shifted']
        yield x,y
def inputs(fast):
    rng=np.random.default_rng(0x76D310)
    hist=np.bincount(rng.choice(36,size=102400,p=p.weights()),minlength=36)
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            n=min(4096,int(count)-start)
            if fast:n=min(8,n)
            yield p.word_sample(t,n,rng)[2:]
            if fast:break
    for x,y in sample_history():yield np.array(x,np.int32)[:,None],np.array(y,np.int32)[:,None]
def produce(fast):
    orig,heads=cached(fast)
    dst=np.empty_like(orig,subok=False)
    initial=start();pos=0;counts=collections.Counter()
    for xs,es in inputs(fast):
        H,N,D,side,flags=initial(xs,es)
        for i in range(32,-1,-1):
            k=M.kappa((i+1)//2)
            v=pencil(D,H[i])
            v[:-2]^=mul(N,k);v[1:-1]^=N;v[2:]^=N
            N,D=D,v
        n=xs.shape[1];sl=slice(pos,pos+n)
        assert np.array_equal(heads[sl],np.array(H).reshape((66,n)).T)
        o=orig[sl].T
        assert np.all(D[-1]) and np.all(o[35])
        scale=mul(D[-1],I[o[35]])
        vv=np.vstack((D,N))
        assert np.array_equal(vv,mul(o,scale))
        counts["low_carry_zero"]+=int(flags[0].sum())
        counts["same_scale"]+=int((scale==1).sum())
        counts["different_scale"]+=int((scale!=1).sum())
        counts["selected_escrow"]+=int(flags[5].sum())
        dst[sl]=vv.T
        pos+=n
    assert pos==len(orig)
    print("VERIFIED native scale",pos,dict(counts),sha(dst),flush=True)
    if not fast:
        np.save(HOME/'tmp'/'native.npy',dst,allow_pickle=False)
        save('native',dict(VERIFIED=dict(scope="S1 carry, F10 and S2 raw arithmetic in actual #76 word scale, no full gate verification.",
            weighted=102400,historical=14,counts=counts,reference_sha256=sha(orig),sha256=sha(dst),proportionality_errors=0)))
    return dst
def native(fast):
    if fast:return produce(True)
    a=np.load(HOME/'tmp'/'native.npy',mmap_mode='r')
    assert sha(a)==read(HOME/'receipts'/'native.json')['VERIFIED']['sha256']
    return a
if __name__=="__main__":produce('--fast' in sys.argv)
