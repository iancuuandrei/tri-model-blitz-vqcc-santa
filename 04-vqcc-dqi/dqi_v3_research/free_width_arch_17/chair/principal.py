# SPDX-License-Identifier: Apache-2.0
"""Isolated test of the in-place principal-unit involution with the
actual first normalized frame from every weighted input. No frame
preparation or removal is included in the measured T count.
"""
from power_four import *
sys.path.insert(0,str(R13/'chair'))
from first_column import g,tensor,pack,equal as gate_equal,ag
from functools import cache

@cache
def columns(p):
    def pp(x):
        for _ in range(p.bit_length()-1):x=g.mul24(x,x)
        return x
    return tuple(pp(1<<i) for i in range(24))

@cache
def masks(p):
    def dual(l):
        return sum(((c&l).bit_count()%2)<<j for j,c in enumerate(columns(p)))
    net=[(dual(l),r,o) for l,r,o in tensor()]
    mixed=[];simple=[]
    for l,r,o in net:
        assert l and r
        if l==r:simple.append((l,o))
        else:mixed.append((l,r,o))
    return net,mixed,simple

def layer(sim,w,p,reverse):
    net,mixed,simple=masks(p)
    n=len(w)
    for i in (range(2,n) if reverse else range(n-1,1,-1)):
        for j in range(1,i//p+1):
            k=i-p*j
            if k==0:sim.xor_linear_cols(w[j],w[i],columns(p))
            elif j==k:
                sim.emit_mixed(w[j],w[i],mixed)
                for l,o in simple:
                    for a in g.bits(l):
                        for b in g.bits(o):sim.cx(w[j][a],w[i][b])
            else:sim.emit_bipartite(w[j],w[k],w[i],net)

def ledger(n):
    rows={}
    for p in (2,4,16):
        if p>=n:continue
        net,mixed,simple=masks(p)
        direct=sum((i-1)//p for i in range(1,n))
        same=(n-1)//(p+1)
        rows[p]=dict(products=direct,same_word=same,duplicate_controls=len(simple),
                expected_T=(direct-same)*len(net)+same*len(mixed))
    return rows

def invert_reference(x):
    # Constant term one, independently of the field scalar retained
    # at slot zero. Compare r*s=1 directly on positive slots.
    y=x.copy()
    for i in range(2,len(x)):
        y[i]^=np.bitwise_xor.reduce(times(x[1:i],y[1:i][::-1]),axis=0)
    return y

def fixture(quick):
    data=m.j.data6()[m.j.COHORTS['weighted']]
    if quick:data=data[-128:]
    src=np.empty((len(data),70),np.uint16);dst=np.empty_like(src)
    for i in range(0,len(data),2048):
        sl=slice(i,i+2048)
        x=m.linear(m.inputs()[0],data[sl,:70].T.astype(np.int32)).reshape(35,2,-1)
        heads=m.trial(x[:3]);assert heads.any(axis=1).all()
        a,b,c,d=m.polynomials(x[:3],heads);r=x[3:]
        z=times(c[0],r[0])^d[0];assert z.any(axis=0).all()
        # Independent normalization by ordinary polynomial product.
        test=m.prod(c,r)[:len(r)];test[:len(d)]^=d
        test=times(inv(z),test)
        chart(r,c,d,z,True);r[0]=inv(z);equal(r[1:],test[1:])
        src[sl]=x.reshape(70,-1).T
        r[:]=invert_reference(r)
        dst[sl]=x.reshape(70,-1).T
    return src,dst

def test(x,y):
    n=len(x);s=g.ExactGateSim(pack(x.T),n,0,840)
    before=s.v.copy()
    wires=[list(range(12*i,12*(i+1))) for i in range(70)]
    words=[wires[i]+wires[i+1] for i in range(6,70,2)]
    amount=ledger(32)
    for p in (2,4,16):
        t=s.t_count();layer(s,words,p,False)
        assert s.t_count()-t==amount[p]['expected_T']
    gate_equal(s,wires,y.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    ph=ag.phase_probe(s,840);after=s.ops.copy()
    for p in (16,4,2):layer(s,words,p,True)
    rec=ag.measurement(s,before,ph,ops,mid,n,a,s.t_count()-a,after)
    assert rec['peak_Q']==840 and rec['sign_lane_pairs']==0
    rec.update(input_sha=m.digest(x.T),output_sha=m.digest(y.T))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],amount,flush=True)
    return rec

def main():
    q='--fast' in sys.argv
    x,y=fixture(q)
    print('VERIFIED first frame ready',len(x),flush=True)
    result=test(x,y)
    ls={n:ledger(n) for n in range(32,0,-4)}
    total=sum(line['expected_T'] for part in ls.values() for line in part.values())
    finish('principal',dict(physical=result,profiles=ls,
       scope='Only the positive coefficients of the first principal unit. The input is already normalized. All 70 words restored.'),
       dict(build=False,new_score=None,net_saving=None,exact_Q=None,exact_T=None,
          eight_regular_blocks_both_T=2*total,
          missing=['all frame changes and zero controls','actual raw-to-tape gate synthesis','routing and global score']))
if __name__=='__main__':main()
