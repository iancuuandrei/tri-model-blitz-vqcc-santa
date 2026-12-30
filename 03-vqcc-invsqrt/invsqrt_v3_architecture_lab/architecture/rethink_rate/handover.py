"""Price the bit connecting the real 23-bit head and the 22-bit division.
Compare keeping the bit to measuring and reconstructing it. Use unitary
transitions in both directions. No assumption of a free quotient bit.
"""
from short_head import *
from primitives import lookup
from prefix import solve

def sign_data():
    # Obtain all pairs of signs from the bottom and top of each U range.
    # A monotone cell can straddle at most one multiple of 2^19 in y.
    src=np.load(HERE/'envelope.npz')
    out={}
    for q0 in range(128):
        d=257+2*q0
        a,b=[((1<<27)+int(src[k][q0]))//(d<<12) for k in ('vmin','vmax')]
        assert 0<=b-a<=1
        for y in range(a,b+1):out[q0|((1^(y&1))<<7)]=1^((y>>1)&1)
    assert len(out)==191
    return np.array(sorted(out),dtype=np.int64),np.array([out[i] for i in sorted(out)],dtype=np.int64)

def design():
    x,y=sign_data()
    def pack(a):return int.from_bytes(np.packbits(a,bitorder='little'),'little')
    ranks=sorted(range(256),key=lambda j:(j.bit_count(),j))
    z=pack(y)
    c=Tape(35);c.reclaim(range(22,33));c.tag('CLASS')
    best=None
    for flip in range(256):
        a=x^flip
        m=solve([pack((a&r)==r) for r in ranks],z)
        assert m is not None
        terms=[r for i,r in enumerate(ranks) if m>>i&1]
        if best and len(terms)>best[1]+4:continue
        row=np.arange(256,dtype=np.int64)
        truth=np.zeros_like(row)
        for mask in terms:truth^=(row&mask)==mask
        assert np.array_equal(truth[a],y)
        c.ops=[];lookup(c,list(range(8)),[8],truth)
        cost=c.toffolis_exp()
        if best is None or cost<best[0]:best=(cost,len(terms),dict(flip=flip,terms=terms,cost=cost))
    return best[2]
def implement(rule):
    c=Tape(35);c.reclaim(range(22,33));c.tag('REGENERATE')
    q=list(range(20,27));r=list(range(20))+[30,31,32];ins=q+[r[21]]
    neg=[a for i,a in enumerate(ins) if rule['flip']>>i&1]
    row=np.arange(256,dtype=np.int64);truth=np.zeros_like(row)
    for mask in rule['terms']:truth^=(row&mask)==mask
    c.flip(neg);lookup(c,ins,[r[22]],truth);c.flip(neg)
    assert c.toffolis_exp()==rule['cost']
    return c

def rewire(op,remap,off):
    for o in op:
        if o[0] in ('BBEG','BEND'):continue
        n=dict(X=1,Z=1,CX=2,CZ=2,CCZ=3,CSWAP=3,SWAP=2,CCX=3,ANDC=3,ANDE=3,HMR=1,CANDC=3,CANDE=3,NEG=0,PUSH=0,POP=0,BST0=0,INV=0,CBEG=0,CEND=0,CREDIT=1)[o[0]]
        yield (o[0],*(remap[r]for r in o[1:n+1]),*(off+r if r is not None else r for r in o[n+1:]))

def combined(rule,keep):
    c,r,v=head(35);f=c.ops[:];rv=c.rev(f)
    h,rb=body(35,keep)
    layout=r[:22]+v+[27,28,29]+[32,33,34]
    assert sorted(layout)==list(range(35))
    if not keep:
        mark=c.bit()
        f.append(('HMR',r[22],mark))
        z=implement(rule)
        rv=z.ops+[('Z',r[22],mark)]+rv
    f+=list(rewire(h.ops,layout,c.nbits))
    rv=list(rewire(rb,layout,c.nbits))+rv
    return c,r,v,f,rv

def check(keep,rule,last):
    c,r,v,f,rv=combined(rule,keep)
    db=cache()
    for x in batches(last):
        a=db[x[0]-1:x[-1]]
        k=a['k'].astype(np.int64);q=a['q'].astype(np.int64)
        p=a['p'].astype(np.int64)^np.maximum(0,k-7)
        u=corr(p);y,rem=main(q,u)
        sim=K.Sim(len(x),35,seed=int(x[0])+337)
        sim.set_word(r[:20],u);sim.set_word(v,q-128);sim.set_word([27,28,29],np.minimum(k,7))
        start=sim.q.copy();sim.run(f)
        bits=21 if keep else 20
        assert np.array_equal(sim.get_word(r[2:2+bits]),(~y)&((1<<bits)-1))
        assert np.array_equal(sim.get_word(r[:2]),rem&3)
        assert not sim.q[33 if keep else 32:].any()
        sim.run(rv)
        assert np.array_equal(sim.q,start) and not sim.sign.any() and not sim.ang.any()
    return dict(keep=keep,peak=35,checked=last,errors=0,forward=c.toffolis_exp(f),reverse=c.toffolis_exp(rv),
                total=c.toffolis_exp(f)+c.toffolis_exp(rv))
if __name__=='__main__':
    a=design()
    print(a['cost'],a['flip'],len(a['terms']),flush=True)
    quick='--quick' in sys.argv
    doc=dict(rule=a)
    for keep in (True,False):
        name='keep' if keep else 'release'
        doc[name]=check(keep,a,8192 if quick else N)
        print(doc[name],flush=True)
    if not quick:save('handover.json',doc)
