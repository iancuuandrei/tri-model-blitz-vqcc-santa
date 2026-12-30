"""Small, independently checkable algebraic-degree witnesses for
the literal one-bit shift implementation of the high update."""
from window import *

def cube(table):
    # Table ordered by the 20 live controls, with 2 for no constraint.
    # A nonzero XOR over an axis-aligned cube certifies degree >= dim.
    N=20
    def packed(x):return int.from_bytes(np.packbits(x,bitorder='little'),'little')
    ok=packed(table!=2);one=packed(table==1)
    bits=(1<<(1<<N))-1
    masks=[bits//(1+(1<<(1<<b)))for b in range(N)]
    best=(0,0,0);nodes=0
    def extend(valid,odd,start,free):
        nonlocal best,nodes
        nodes+=1
        h=free.bit_count()
        if h>best[0] and valid&odd:
            hit=valid&odd
            best=h,(hit&-hit).bit_length()-1,free
        need=max(0,best[0]-h)
        for b in range(start,N-need):
            if nodes>=128:return
            low=valid&(valid>>(1<<b))&masks[b]
            if not low or low.bit_count()<(1<<need):continue
            xor=odd^(odd>>(1<<b))
            if low&xor:extend(low,xor,b+1,free|(1<<b))
    extend(ok,one,0,0)
    d,base,free=best
    if d:
        v=np.array([base])
        for k in range(N):
            if free>>k&1:v=np.r_[v,v+(1<<k)]
        assert len(v)==1<<d and table[v].max()<2 and np.bitwise_xor.reduce(table[v])==1
    return dict(degree=d,base=base,free=free)
def prove():
    db=cache()
    p=np.unique(db['p'].astype(np.int64)^np.maximum(db['k'].astype(np.int64)-7,0))
    before,u=layers(p,4)
    want=((u>>4)<<5)|(u&15)
    cert=[]
    for b in range(20,3,-1):
        a=controls(before,b)
        f=((before^want)>>b)&1
        tb=np.full(1<<20,2,np.uint8);tb[a]=f
        assert np.array_equal(tb[a],f)
        cert.append(dict(target=b,**cube(tb)))
        before^=f<<b
    assert np.array_equal(before,want)
    out=dict(reached=len(p),witnesses=cert,independent_both_directions=2*sum(max(0,a['degree']-1) for a in cert))
    print(out['reached'],[a['degree'] for a in cert],out['independent_both_directions'])
    save('witness.json',out)
if __name__=='__main__':prove()
