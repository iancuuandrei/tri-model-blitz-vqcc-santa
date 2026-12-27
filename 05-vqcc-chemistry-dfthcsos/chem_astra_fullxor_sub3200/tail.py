# SPDX-License-Identifier: Apache-2.0
"""Search two simultaneous column kills on the penultimate coded run."""
from reduced import *
def directions(pool,holes,rng):
    # A two-column kill assigns each low address a nonzero two-bit label.
    # Avoid collisions between labels of free cells in a common bank.
    from collections import Counter
    counts=Counter(map(tuple,holes))
    banks=[]
    for hh,count in counts.items():
        masks={}
        for a in hh:masks[a//16]=masks.get(a//16,0)|(1<<(a%16))
        banks.append((count,list(masks.values())))
    idx=np.arange(32768,dtype=np.uint16)
    bits=np.zeros((len(pool),32768),np.uint8)
    for j,(y,z,*_) in enumerate(pool):
        bits[j]=(np.bitwise_count(y&idx)|np.bitwise_count(z&idx))&1
    active=[int.from_bytes(a,'little') for a in np.packbits(bits,axis=0).T]
    samp=[]
    gen=np.random.default_rng(rng.getrandbits(63))
    for _ in range(10):
        v=gen.integers(1,32768,40000,dtype=np.uint16)
        w=(gen.integers(1,32768,40000,dtype=np.uint16)&v)^(v^32767)
        for x,y in zip(v.tolist(),w.tolist()):
            n=(active[x]|active[y]).bit_count()
            if n<109:continue
            a=(x<<1)|(x.bit_count()&1);b=(y<<1)|(y.bit_count()&1)
            gap=0
            for count,masks in banks:
                # Rank of two projected point-incidence columns per bank.
                g=sum(bool(t&a or t&b)+bool(t&a and t&b and t&(a^b)) for t in masks)
                gap+=count*max(0,150-n-g)
            samp.append((gap,-n,x,y))
    samp.sort()
    print('two-column best',samp[:2],[(c,len(m)) for c,m in banks],flush=True)
    return [[x,y] for _,_,x,y in samp[:40]]

def modify(k,seed,folder):
    import reduced
    # Change only the last group's direction search and only within the
    # corresponding three-loader run.
    root=Path(folder);root.mkdir(exist_ok=True)
    pack=dict(np.load('guarded.npz'))
    w=pack['angle_words'];dead=deadmask(w,pack['tree_edges'])
    stats=[]
    for ix in [k-1,k,k+1]:
        t=build_reduced(ix,None,root,seed,w,dead if ix!=k+1 else None)
        stats.append(t)
        if ix==k and t['ccx']>224:return False
    (root/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
    np.savez(root/'factor.npz',**pack)
    return True
if __name__=='__main__':
    for seed in range(752,762):
        if modify(9,seed,'optimized9'):break
