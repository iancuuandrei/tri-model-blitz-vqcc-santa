# SPDX-License-Identifier: Apache-2.0
from support38 import *
from ctypes import c_uint32

def scaffold(E,cols,rng):
    # Generate the chosen hyperplanes directly with one multiplication per
    # dimension. Only a five-bit table is needed for this part.
    W=[v&0xffffffff for v in FREE[:6]];S=span(W);e=[]
    while len(W)<32-len(cols):
        for trial in range(4096):
            a=mul(2*rng.getrandbits(len(W)-1),W)
            b=mul(2*rng.getrandbits(len(W)-1),W)
            if any((a&b&v).bit_count()%2 for v in cols):continue
            if add(S,a&b,0)==None:break
        else:return
        W.append(a&b)
        lift=lambda x:((x<<128)^(x<<96)^(x<<64)^(x<<32)^x)&ALLH
        e.append((lift(a),lift(b)))
    return e

def narrow(path,skip,early,seed,limit):
    terms,ev,meta=json.loads(Path(path).read_text());g=meta['goal'];k=meta['k']
    rng=Random(seed+73*k)
    Z=[x for _,_,u,v,f in terms[:g] for x in (u,v)]
    E,H,L,O=setup()
    lowset=[x&0xffffffff for x in L[:6]]
    B=span(H);S=span(H+Z)
    for x,y in ev[26:26+early]:
        v=x&y
        for a in [x,y,v]:
            m=solve(B if a!=v else S,a)
            lowset.append(mul(m&((1<<35)-1),H)&0xffffffff)
        O.append(v);add(B,v,1<<(len(O)+31))
    if k in (1,5):lowset.append(SHEAR&0xffffffff)
    K=perp(lowset,32)
    print('room',k,g,skip,early,len(K),flush=True)
    if len(K)<skip:return
    while True:
        cols=[mul(rng.getrandbits(len(K)),K) for _ in range(skip)]
        if len(span(cols))==skip:break
    e=scaffold(E,cols,rng)
    if not e:return
    e+=ev[26:26+early]
    W=FREE.copy()
    for x,y in e:
        assert solve(span(W),x)!=None and solve(span(W),y)!=None
        W.append(x&y)
    lib=CDLL(str(Path('libnarrow.so').resolve()))
    fn=lib.extendNarrow
    out=(c_uint64*360)(); counts=(c_int*64)()
    v=array(O+[0]*64)
    tt=(c_uint32*10)(*cols)
    S=span(W); D=[]
    for x in Z:
        if add(S,x,0)==None:D.append(x)
    assert len(D)==2*g-early
    t=time.time()
    res=fn(array(W),array(D),len(D),v,len(O),len(W),tt,out,c_uint64(seed),limit,counts)
    print('narrow',k,g,skip,early,seed,res,len(D),sum(counts),round(time.time()-t,2),flush=True)
    if res!=len(D):return
    for i in range(res):
        a,b=vector(out,2*i),vector(out,2*i+1)
        assert solve(span(W),a)!=None and solve(span(W),b)!=None and solve(span(W),a&b)==None
        e.append((a,b)); W.append(a&b)
    assert all(solve(span(W),x)!=None for x in Z)
    m=dict(meta,skip=skip,early=early,compress_seed=seed,limit2=limit,probes2=sum(counts))
    file=Path(f'narrow{k}_{g}_{skip}_{seed}.json')
    file.write_text(json.dumps([terms,e,m])+'\n')
    return file
if __name__=='__main__':
    skip,early,seed,limit=map(int,sys.argv[1:5])
    for f in sys.argv[5:]:narrow(f,skip,early,seed,limit)
