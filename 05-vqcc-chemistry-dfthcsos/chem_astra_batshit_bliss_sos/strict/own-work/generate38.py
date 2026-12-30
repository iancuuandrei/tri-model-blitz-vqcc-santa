# SPDX-License-Identifier: Apache-2.0
from structured import *
def array(a):
    return (c_uint64*(len(a)*3))(*(m for x in a for m in (x&((1<<64)-1),(x>>64)&((1<<64)-1),x>>128)))
def vector(a,i):
    return sum(int(a[3*i+j])<<(64*j) for j in range(3))
def build(k,goal,trials,budget,seed):
    t0=time.time();initial,H,L,O=setup()
    terms=json.load(open(f'paired{k}.json'))[0] if os.getenv('USE_JOINT')=='1' else getterms(k)
    if os.getenv('USE_PAD')=='1':terms=json.load(open(f'pad{k}.json'))[0]
    lib=CDLL(str(Path('subalgebra.so').resolve()))
    fn=lib.buildPrefix
    Z=[x for _,_,u,v,f in terms for x in (u,v)]
    a=(c_uint64*360)(); order=(c_int*128)();hist=(c_int*65)();counts=(c_int*65)()
    res=fn(array(H),array(Z),len(terms),goal,seed,trials,budget,a,order,hist,counts)
    rep=dict(k=k,goal=goal,seed=seed,trial=res,limit=trials,budget=budget,seconds=round(time.time()-t0,3),
        hist={i:h for i,h in enumerate(hist) if h},probes=sum(counts))
    print(rep,flush=True)
    if not res:return
    tt=[terms[j] for j in order[:len(terms)]]
    ev=initial+[(vector(a,i*2),vector(a,i*2+1)) for i in range(2*goal)]
    W=FREE.copy()
    for x,y in ev:
        S=span(W);assert solve(S,x)!=None and solve(S,y)!=None and solve(S,x&y)==None
        W.append(x&y)
    assert all(solve(span(W),x)!=None for y,z,h,g,f in tt[:goal] for x in (h,g))
    name=Path(f'prefix{k}_{goal}_{seed}.json')
    name.write_text(json.dumps([tt,ev,rep])+'\n')
    return name
if __name__=='__main__':
    g,t,b,s,*ks=map(int,sys.argv[1:])
    for k in ks:build(k,g,t,b,s+100*k)
