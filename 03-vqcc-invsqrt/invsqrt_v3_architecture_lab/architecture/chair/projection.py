"""Test a 22-bit inverse prefix on the actual 36-qubit candidate.
Work on the exact signed residuals. The linear test generously exposes every
sign, the retained residue bits and the upper input bits across time.
No timing or clean-wire penalty is charged in this test.
"""
import numpy as np
from itertools import combinations
import hashlib,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
gen=here/'joint_replay'
sys.path.insert(0,str(gen))
from oracle import words
from idle import TAPS

def packed(z):
    return int.from_bytes(np.packbits(z&1,bitorder='little').tobytes(),'little')
def reduce(v,sol,table):
    while v:
        r=v.bit_length()-1
        if r not in table:break
        q,w=table[r]
        v^=q
        sol^=w
    return v,sol
def add(v,sol,table):
    v,sol=reduce(v,sol,table)
    if v:table[v.bit_length()-1]=v,sol
def cell(x,tgt,n):
    keys=np.unique((x<<1)|tgt)
    if len(np.unique(keys>>1))!=len(keys):return
    bits=[packed(keys>>(1+i))for i in range(n)]
    lab=packed(keys)
    table={}
    for d in range(n+1):
        for js in combinations(range(n),d):
            v=(1<<len(keys))-1
            for j in js:v&=bits[j]
            add(v,0,table)
        if not reduce(lab,0,table)[0]:
            return dict(inputs=n,states=len(keys),degree=d,products_at_least=max(d-1,0))
    assert False

def run():
    N=3133452
    hist=np.zeros(1<<15,bool)
    example=np.zeros(1<<15,np.int64)
    for start in range(1,N+1,65536):
        x=np.arange(start,min(start+65536,N+1),dtype=np.int64)
        k,q,p,u,y,r=words(x,'root')
        tag=((q&127)<<8)|((u>>12)&255)
        hist[tag]=True
        example[tag]=x
    a=np.flatnonzero(hist)
    n=len(a)
    v=a>>8
    u=(((a&255)^128)-128)<<12
    d=257+2*v
    r={};y={17:np.ones_like(v)}
    rem=(1<<27)+u-3*d*(1<<17)
    for t in (16,15,14,13,12):
        r[t]=rem
        y[t]=(rem>=0).astype(np.int64)
        rem=rem-(2*y[t]-1)*(d<<t)
    r[11]=rem
    # Compare against full, untruncated simulation for one preimage per address.
    k,q,p,u0,Y,R=words(example[a],'root')
    assert np.array_equal(u0>>12,u>>12) and np.array_equal(q&127,v)
    for t in range(12,17):
        # y17 is the leading bit 25. Seven tail decisions follow y[-1].
        assert np.array_equal(y[t],(Y>>(t+8))&1)
    result=[]
    bridge={}
    for b in (23,22,21):
        cases=[]
        for t in range(16,11,-1):
            high=(r[t]>>(b-1))&1
            for m in range(1,8):
                out=cell((v>>(7-m))|(high<<m),y[t]^y[t+1],m+1)
                if out:break
            cases.append(dict(step=t,transition=out))
        cols={'1':np.ones_like(v)}
        for i in range(7):cols[f'v{i}']=(v>>i)&1
        for i in range(12,20):cols[f'U{i}']=(u>>i)&1
        for t in range(16,11,-1):cols[f'y{t}']=y[t]
        for t in range(16,10,-1):
            for i in range(max(t,12),b):cols[f'r{t}.{i}']=(r[t]>>i)&1
        table={}
        for i,z in enumerate(cols.values()):add(packed(z),1<<i,table)
        def express(f):
            v,mask=reduce(packed(f),0,table)
            return [k for i,k in enumerate(cols)if mask>>i&1]if not v else None
        lost={}
        for t,tag in [(16,'init'),(15,'post16'),(14,'post15'),(13,'post14'),(12,'post13'),(11,'post12')]:
            for i in TAPS[tag]:
                if i>=b:
                    z=(r[t]>>i)&1
                    if tag in ('post16','post15','post14')and i<23:z=z^y[t+1]
                    lost[f'{tag}.{i}']=z
        f=np.zeros_like(v)
        for z in lost.values():f^=z
        if b==22:
            # The bit-22 pair differs by the column d6 and the carry
            # out of column five of (~R16 if y16 else R16) + d*2**16.
            h=(r[16]>>21)&1
            j=(r[15]>>21)&1
            a=(d>>5)&1
            c5=a^h^j
            c6=a^((a^h^y[16])&(h^j))
            oriented=((r[16]>>16)^(-y[16]))&63
            assert np.array_equal(c5,((oriented&31)+(d&31))>>5)
            assert np.array_equal(c6,(oriented+(d&63))>>6)
            want=y[12]^y[13]^y[16]^((d>>6)&1)^c6
            assert np.array_equal(want,f)
            assert express(f) is None
            bridge=dict(identity='y12 ^ y13 ^ y16 ^ v5 ^ v4 ^ ((v4 ^ R16.21 ^ y16) & (R16.21 ^ R15.21))',
                   mismatches=int(np.sum(f!=want)), mismatches_if_product_removed=int(((a^h^y[16])&(h^j)).sum()),
                   min_products_with_union=1,pre_add_y16=cell((v>>1)|(j<<6),y[16],7),
                   post_add_y16=cell((v>>1)|(h<<6),y[16],7),
                   c6_without_y16=cell(v|(j<<7)|(c5<<8),c6,9),
                   caveat='The product mixes epochs. Need co-resident values at the reverse carry boundary. A Boolean identity alone gives no gate saving.')
        # Exact two-sided linear obstruction. Produce legal witnesses with odd
        # target parity and zero parity in every granted coordinate.
        rem=reduce(packed(f),0,table)[0]
        bad=[]
        if rem:
            bit=rem.bit_length()-1
            w=1<<bit
            for j in sorted(table):
                if (table[j][0]&w).bit_count()%2:w|=1<<j
            assert all((packed(z)&w).bit_count()%2==0 for z in cols.values())
            assert (packed(f)&w).bit_count()%2==1
            ids=[j for j in range(n)if w>>j&1]
            bad=example[a[ids]].tolist()
        quad=dict(table)
        pairs=[]
        if rem:
            vals=[packed(vv)for vv in cols.values()]
            for i,j in combinations(range(1,len(vals)),2):
                add(vals[i]&vals[j],1<<(len(vals)+len(pairs)),quad)
                pairs.append((i,j))
                if not reduce(packed(f),0,quad)[0]:break
        ures,sol=reduce(packed(f),0,quad)
        result.append(dict(width=b,transitions=cases,linear_rank=len(table),lost_taps={k:express(z) for k,z in lost.items()},
              combined_xor=express(f),linear_obstruction_legal_x=bad,quadratic_possible_in_union=(ures==0),
              quadratic_rank_examined=len(quad),sample_number_of_products=(sol>>len(cols)).bit_count() if not ures else None))
    out=dict(sha=hashlib.sha256((gen/'output/invsqrt.kmb').read_bytes()).hexdigest(),legal=N,distinct=n,
             model='Low 12 bits cannot change decisions through t=12. Every y and retained bit at every step is granted for XOR remapping. Quadratic features across different times are an optimistic relaxation.',projection=result,bridge22=bridge)
    (here/'projection.json').write_text(json.dumps(out,indent=2)+'\n')
    print(n)
    for o in result:
        print(o['width'],[e['transition']for e in o['transitions']],o['combined_xor'],len(o['linear_obstruction_legal_x']),o['quadratic_possible_in_union'],o['sample_number_of_products'])
if __name__=='__main__':run()

