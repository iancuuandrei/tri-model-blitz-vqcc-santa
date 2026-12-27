"""In-memory composition on both existing 36-wire operation streams.
Do not call build(), binary.write(), or serialize a circuit. Emits only a
JSON proof receipt. The source segment splices are re-created for each run."""
from r2_patch import fix5
from r2_partial import partial7
from r2_sign import *
import kickmix as km
def lower(text):
    # L5 uses only one guard level. Unconditional HMR of an inactive
    # zero helper is valid, and makes all local outcome bits independent.
    z=[];guard=None
    for s in text:
        if s.startswith('PUSH_CONDITION'):
            assert guard==None;guard=s.split()[-1]
        elif s=='POP_CONDITION':
            assert guard!=None;guard=None
        elif guard==None or s.startswith('HMR '):z.append(s)
        elif ' if ' in s:z.extend(['PUSH_CONDITION if '+guard,s,'POP_CONDITION'])
        else:z.append(s+' if '+guard)
    assert guard==None
    return z
def build_layer(src,outdir):
    sys.path.insert(0,str(src))
    import core as C, build as B, oracle,affine_erase as AE
    original=C.partial_bank;new={}
    def wrap(c,src,tgt,cin,debts,cap):
        assert cin==None and cap==2
        bid=len(c.blocks)-1
        new[bid]=lower(partial7(src,tgt,debts,c.free,2000+20*bid))
        return original(c,src,tgt,cin,debts,cap)
    C.partial_bank=wrap
    c,md=B.make(oracle.config('root'))
    assert len(new)==4 and c.peak==36
    h=load(outdir/'build.json')
    raw=C.K.kmx_text(c,list(range(22))).splitlines()
    def simplify(z):
        while True:
            x=B.simplify(z)
            if len(x)==len(z):return x
            z=x
    before=simplify(raw)
    hits={int(k):v for k,v in h['affine_rewrites'].items()}
    assert AE.rewrite(before,hits)==(outdir/'invsqrt.kmx').read_text().splitlines()
    def width(t):
        return {'BBEG':0,'BEND':0,'CBEG':0,'CEND':0,'CREDIT':2,'ANDE':2,'CANDE':4}.get(t[0],1)
    starts={id(c.blocks[i][0]):i for i in new}
    pos=23;updates=[]
    for j,u in enumerate(c.ops):
        if id(u) in starts:
            bid=starts[id(u)]
            block=c.blocks[bid]
            assert c.ops[j:j+len(block)]==block
            updates.append((pos,pos+sum(map(width,block)),bid))
        pos+=width(u)
    assert len(updates)==4 and pos==len(raw)
    for i,j,b in reversed(updates):raw[i:j]=new[b]
    now=simplify(raw)
    change=len(now)-len(before)
    assert before[min(hits):]==now[min(hits)+change:]
    after=AE.rewrite(now,{i+change:v for i,v in hits.items()})[23:]
    after,m=fix5(after)
    return after,dict(raw_KMX_ranges=[(a+1,b,k) for a,b,k in updates],lift=m)
def cost(text):
    # Exhaust exact old-bit support for each condition. No assumption
    # that inputs to inhibited BIT_STORE0 are still independent.
    price=Counter();gates=Counter();cond={};stack=[]
    for line in text:
        g,d,b=parse(line);gates[g]+=1
        if g=='HMR':cond[d[-1]]=('v',d[-1])
        if g=='PUSH_CONDITION':stack.append(cond[b])
        if g=='POP_CONDITION':stack.pop()
        if g=='BIT_STORE0':
            assert not stack and b!=None
            cond[d[0]]=('block',cond[d[0]],cond[b])
        if g in ('CCX','CCZ','CSWAP'):
            expr=stack+([cond[b]] if b!=None else [])
            def keys(x):
                return {x[1]} if x[0]=='v' else keys(x[1])|keys(x[2])
            def ev(x):
                return lookup[x[1]] if x[0]=='v' else ev(x[1]) and not ev(x[2])
            ids=sorted(set().union(*(keys(x) for x in expr)))
            p=0
            for values in product([0,1],repeat=len(ids)):
                lookup=dict(zip(ids,values))
                p+=int(all(ev(x) for x in expr))
            price[p/2**len(ids)]+=1
    return dict(by_probability=price,products=sum(k*v for k,v in price.items()),static=sum(price.values()),ops=gates)
def main(which):
    src,outdir=(SRC,OUT) if which=='cut' else (LS,LO)
    after,m=build_layer(src,outdir)
    # Instantiate only the changed real fragments in the native API.
    # The full oracle stays a transient list for the symbolic checker.
    bill=cost(after)
    assert bill['products']==(1475.25 if which=='cut' else 1470.75)
    print(bill,flush=True)
    stats=proof(after)
    assert stats['phase']['margin']==71998893
    score=36*(bill['products']+price(stats['phase']['margin'],33,2))
    print(score,stats['phase'],stats['groups'],stats['assignments'])
    report('fuse_'+which,dict(bill=bill,meta=m,all=stats,expected_score=score),
        [HERE/'r2_sign.py',HERE/'r2_patch.py',HERE/'r2_partial.py',HERE/'r2_roll.py',outdir/'invsqrt.kmx',outdir/'build.json']+deps(src))
if __name__=='__main__':main(sys.argv[1])
