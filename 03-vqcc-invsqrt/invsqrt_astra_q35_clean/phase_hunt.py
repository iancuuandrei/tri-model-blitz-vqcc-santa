# SPDX-License-Identifier: Apache-2.0
"""Search across cuts for phase masks on x<64 and their complements."""
from rotation_lp import *
def masks(path):
    ops,hdr,xq=B.parse_kmx(path)
    rows=np.r_[np.arange(1,1025),np.arange(1025,B.MAX_X,107),np.array([4**k+p for k in range(5,11) for p in (0,1,2,3)])]
    s=B.BitSim(ops,rows=rows,num_qubits=40,x_qubits=xq)
    hits={}
    pivot={}
    target=sum(1<<(x-1) for x in (1,2,4,5,6,7,*range(16,64)))
    def search(i,s):
        # Dependencies among the wires outside the small-x slice.
        # Every surviving combination has support only on x=1..63, modulo sampling.
        nonlocal hits
        ids=[int.from_bytes(w[:7].tobytes(),'little') for w in s.q]
        ids.append((1<<(7*64))-1)
        vals=[int.from_bytes(w[16:21].tobytes(),'little') for w in s.q]+[(1<<(5*64))-1]
        span={}
        for q,(v,r) in enumerate(zip(ids,vals)):
            if not v: continue
            h=v>>63 | (r<<385)
            rep=1<<q
            while h:
                k=h.bit_length()-1
                if k not in span:
                    span[k]=(h,rep,v)
                    break
                x,y,z=span[k]
                h^=x; rep^=y; v^=z
            if h or not v or v in hits: continue
            wires=[z for z in range(40) if rep>>z&1]
            if not wires: continue
            m=np.bitwise_xor.reduce(s.q[wires],axis=0)
            if rep>>40: m^=s.valid
            if int(m[0])!=v or m[1:].any():continue
            hits[v]=(i,wires,rep>>40)
    s.run(snaps=[i for i,o in enumerate(ops) if o.q and o.code in (B.C_CCX,B.C_CSWAP,B.C_CX,B.C_HMR,B.C_ZPOW,B.C_X)],on_snap=search)
    print('small x parity masks',len(hits),flush=True)
    for k,v in sorted(hits.items()):
        print(f'{k:016x}',v,'target' if k==target else '',flush=True)
    for k,v in hits.items():
        if k==target:continue
        if target^k in hits:
            print('PAIR',v,hits[target^k],flush=True)
        for k2,v2 in hits.items():
            if k2>=k or k2==target or target^k^k2 not in hits: continue
            print('TRIPLE',v,v2,hits[target^k^k2],flush=True)
    (ROOT/'analysis/small_masks.json').write_text(json.dumps(hits,indent=2))
if __name__=='__main__': masks(ROOT/'analysis/carry5280.kmx')
