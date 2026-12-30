"""Reproduce the two MAIN cuts from frozen key13. No other lane's inputs."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
KEY=Path(os.environ.get('KEY13',r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13'))
N=3133452
SHA='27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737'
sys.path.insert(0,str(KEY))
from binary import encode
F=[8,9,10,11,12,13,14,29,27,34]
V=list(range(15,22))

def bits(v):
    return int.from_bytes(np.packbits(v,bitorder="little"),"little")
def unpack(n):
    return np.unpackbits(np.frombuffer(n.to_bytes((N+7)//8,"little"),dtype=np.uint8),bitorder="little",count=N)
def word(q,wires):
    a=np.zeros(N,np.uint32)
    for i in wires[::-1]:
        a <<= 1
        a |= unpack(q[i])
    return a

def sim():
    kmx=(KEY/'output/invsqrt.kmx').read_text('ascii')
    assert hashlib.sha256(encode(kmx)).hexdigest()==SHA
    data={'X','CX','CCX','CSWAP','SWAP','HMR'}
    lines=kmx.splitlines()[23:]
    assert lines[8183]=='X q26' and lines[11423]=='CX q26 q34'
    assert not any('q26' in s.split() for s in lines[8184:11423])
    assert lines[11631]=='CX q26 q8'
    xs=np.arange(1,N+1,dtype=np.uint32)
    q=[bits((xs>>i)&1) for i in range(22)]+[0]*14
    full=(1<<N)-1
    def update(arr,g,a):
        i=a[-1]
        if g=='X': arr[i]^=full
        elif g=='CX': arr[i]^=arr[a[0]]
        elif g=='CCX': arr[i]^=arr[a[0]]&arr[a[1]]
        elif g=='HMR': arr[i]=0
        else:
            assert g in ('SWAP','CSWAP')
            d=(arr[a[-2]]^arr[i]) & (arr[a[0]] if g=='CSWAP' else full)
            arr[i]^=d
            arr[a[-2]]^=d
    # Split on each guard touching computational data, then merge by exact equality.
    # This proves data independence for arbitrary HMR histories, without simulating phase.
    stack=[]; other=None; joins=[]
    for j,s in enumerate(lines[:11632]):
        if j==11423:
            assert other is None and not stack
            cut=list(q)
        t=s.split()
        g=t[0]; b=t[-1] if 'if' in t else None
        if g=='PUSH_CONDITION': stack.append(b); continue
        if g=='POP_CONDITION': stack.pop(); continue
        if g not in data:
            assert g in ('Z','CZ','CCZ','NEG','Z_POW','BIT_STORE0')
            if other is not None and g=='BIT_STORE0': assert t[1]!=guard
            continue
        assert not stack
        a=[int(u[1:]) for u in t if u.startswith('q')]
        if b is not None:
            if other is None: other=list(q); guard=b; start=j
            assert b==guard
        else: update(q,g,a)
        if other is not None:
            assert g!='HMR' or t[-1]!=guard
            update(other,g,a)
            if q==other:
                joins.append([start,j,guard])
                other=None
    assert other is None and not stack
    return cut,q,joins

def counts(addr,y):
    a=np.bincount((addr<<1)|y,minlength=512).reshape(-1,2)
    return dict(reached=int((a.sum(axis=1)>0).sum()),conflicts=int((a.min(axis=1)>0).sum()))

def main():
    q,r,joins=sim()
    a=word(q,V+[34])
    z=unpack(q[26])
    assert not any(q[i] or r[i] for i in [32,33,35])
    out=dict(sha=SHA,domain=N,joins=joins,q26_ones=int(z.sum()),q=counts(a&127,z),qs=counts(a,z),qst=counts(a|(word(q,[27])<<8),z))
    assert out['qs']['conflicts']==0
    tr=np.bincount((a<<1)|z,minlength=512).reshape(256,2)
    out['counts']=tr.tolist()
    out['truth']=''.join('1' if o else '0' if n else '-' for n,o in tr)
    out['free']=[i for i,c in enumerate(out['truth']) if c=='-']
    out['full_sign_pairs']={f'{p}{v}':int(np.sum((z==p)&((a>>7)==v))) for p in (0,1) for v in (0,1)}
    # At the optimized entry, q9 has the opposite polarity from the arithmetic
    # bit. Check the normalization against the exact post-row KMX data.
    y=word(q,F)^2
    d=257+2*(a&127)
    assert np.array_equal((y+np.where(z,-d,d))&1023,word(r,F))
    assert all(q[j]==r[j] for j in range(36) if j not in F)
    n=word(q,V+F)
    hist=np.bincount((n<<1)|z,minlength=1<<18).reshape(-1,2)
    out['q_and_target']=dict(reached=int((hist.sum(axis=1)>0).sum()),conflicts=int((hist.min(axis=1)>0).sum()))
    out['post_q_sign']=counts(word(r,V+[34]),z)
    out['post_q_sign_and_next']=counts(word(r,V+[34,27]),z)
    (HERE/'reach.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k not in ('counts','joins')},len(joins),'guard merges',flush=True)
    # Store only independent input columns, grouped for cheap replay.
    low=word(q,[0,1,2,3,4,5,6,7,22,23,24,25,28,30,31])
    np.savez(HERE/'cuts.npz',div=(a&127).astype(np.uint8),target=y.astype(np.uint16),sign=z,other=low.astype(np.uint16))
if __name__=='__main__': main()
