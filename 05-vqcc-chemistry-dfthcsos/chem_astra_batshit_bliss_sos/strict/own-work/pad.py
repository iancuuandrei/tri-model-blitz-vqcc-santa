# SPDX-License-Identifier: Apache-2.0
from generate38 import *
from ctypes import c_uint32,byref
def parity(k,seed=139):
    terms=json.load(open(f'paired{k}.json'))[0]
    # At l=0 every low control vanishes. At l=1,2 the offset is the
    # cross-section difference. All remaining low points are padding.
    w=np.load('inherited/guarded.npz')['angle_words']
    W=w[:,k*5:k*5+5]^(w[:,k*5-5:k*5] if k else 0)
    actual=[int(v) for i,v in enumerate(wordcols(W)) if i%7<6]
    small=[sum(((x>>(i*8))&1)<<i for i in range(153)) for x in actual]
    legs=[sum((((x>>(i*8+l))^(x>>(i*8)))&1)<<i for i in range(153)) for x in actual for l in (1,2)]
    # Include the entire five-bit algebra so the construction and its
    # subsequent three- or four-column compression respect this parity.
    _,H,_,_=setup()
    R=perp(H+legs,153)
    piv=next(x for x in R if x>>152)
    K=[x^(piv if x>>152 else 0) for x in R if x!=piv]
    assert len(K)>=32
    def missing(phi):
        v=sum(((x&phi).bit_count()%2)<<j for j,x in enumerate(small))
        mask=phi^1<<152
        for y,z,a,b,c in terms:
            if ((a&b&mask).bit_count()%2)^(((a&mask).bit_count()&1)&((b&mask).bit_count()&1)):v^=c
        return v
    t=time.time();fn=CDLL(str(Path('libpad.so').resolve())).pad
    rng=Random(k*13+seed)
    for it in range(12):
        rng.shuffle(K)
        base=piv^mul(rng.getrandbits(len(K)),K)
        z=missing(base);first=[missing(base^x) for x in K[:32]]
        a=(c_uint32*1024)()
        for i in range(32):
            a[i*32+i]=first[i]^z
            for j in range(i):
                a[i*32+j]=a[j*32+i]=missing(base^K[i]^K[j])^z^first[i]^first[j]
        ans=c_uint32()
        if fn(a,c_uint32(z),byref(ans)):
            phi=base^mul(ans.value,K)
            assert not missing(phi) and all(not (x&phi).bit_count()%2 for x in H+legs)
            def fix(x):return x^(((x&phi).bit_count()%2)<<152)
            new=[[y,z,fix(a),fix(b),c] for y,z,a,b,c in terms]
            assert len(span(FREE+[x for y,z,a,b,c in new for x in (a,b)]))==152
            rep=dict(k=k,phi=hex(phi),d=len(K),seed=seed,block=it,choice=ans.value,seconds=round(time.time()-t,3))
            print(rep,flush=True)
            Path(f'pad{k}.json').write_text(json.dumps([new,rep])+'\n')
            return
        print(k,'no lift',it,round(time.time()-t,3),flush=True)
    raise RuntimeError('No valid parity')
if __name__=='__main__':
    for k in map(int,sys.argv[1:]):parity(k)
