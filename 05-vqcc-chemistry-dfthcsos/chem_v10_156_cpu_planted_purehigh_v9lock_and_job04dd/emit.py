# SPDX-License-Identifier: Apache-2.0
"""Emit, prove and simulate pinned endpoint transitions, including candidate families."""
from common150 import *
from engine47_v10 import compile_47_v10
from verify136 import verify_family_64shot
A_LIST=[1219,1311,1408,1473,1501]
CASES=[(15,20),(15,16),(15,14),(12,16)]
def fixture(A,L,m,independent=False):
    rng=np.random.default_rng(A*10000+L*100+m)
    h=np.arange(A)//16
    car=rng.integers(2,size=(h[-1]+1,5),dtype=np.uint8)[h]
    p=(30-m+4-np.arange(5))//5
    mask=((1<<p)-1).astype('u1')
    def high():return rng.integers(64,size=(h[-1]+1,5),dtype=np.uint8)[h]&mask
    def endpoint(H):
        a=(rng.integers(64,size=(A,5),dtype=np.uint8)&~mask)|H
        return a|(((a>>5)^car)<<6)
    H=high()
    x,y=endpoint(H),endpoint(high() if independent else H)
    if L==12:
        # ANF(9,11,13)=0, equivalently equal XOR on the three pairs of four-row sets.
        d=x^y
        for i in [9,11,13]:
            ix=[j for j in range(i) if i&j==j]
            for z in range(i,A,16):
                d[z]=np.bitwise_xor.reduce(d[z-i+np.array(ix)],axis=0)
        y=x^d
    return x,y
def emit(k,x,y,extra):
    raw,meta,mode=compile_47_v10(x,y,mode="planted" if np.any(x) else "strict",n_gl11=0,max_ccz=0)
    save(k,x,y,raw,meta,mode,extra)
    return raw,meta
def family(path):
    with np.load(path,allow_pickle=False) as z:q=z['angle_words'].astype('u1')
    tag=g.sha256_file(path)[:16]
    assert q.shape[1]==75 and q.max()<128
    x=np.zeros_like(q[:,:5]); parts=[]
    for i,y in enumerate(np.split(q,15,axis=1)):
        k=f'{tag}_B{i:02}'
        if Path(f'proofs/{k}.json').exists():
            raw=Path(f'kmb/{k}.kmb').read_bytes()
            assert g.sha256_bytes(raw)==json.loads(Path(f'proofs/{k}.json').read_text())['verify']['sha256']
        else:raw,_=emit(k,x,y,dict(batch=i,source=g.sha256_file(path)))
        parts.append(raw);x=y
    g.safe_dump_json(f'family_{tag}.json',verify_family_64shot(parts,q,salt_prefix=tag,repeats=16))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1].endswith('.npz'):family(sys.argv[1])
    else:
        for A in A_LIST:
            for L,m in CASES:
                k=f'A{A}_L{L}_m{m}'
                if Path(f'proofs/{k}.json').exists():continue
                _,meta=emit(k,*fixture(A,L,m),dict(A=A,L=L,m=m))
                assert meta['n_planted_high']==35-m


