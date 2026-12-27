"""Independent exact measurement proof on small packets of legal x.
A branch interval is collapsed only after checking every live guard assignment,
every local HMR coefficient and the common data exit. No shot sampling here.
The only lookup of a candidate repair uses a specified, tested quadratic form."""
from r2_env import *
DATA={'X','CX','CCX','SWAP','CSWAP'}
SIGN={'Z','CZ','NEG','CCZ'}
def intervals(ops):
    created={};use=defaultdict(list);parents=set()
    for i,(g,d,b) in enumerate(ops):
        if g=='HMR':
            assert b is None and d[-1] not in created
            created[d[-1]]=i
        if g=='BIT_STORE0':
            assert b!=None and d[0]!=b
            use[d[0]].append(i);parents.add(d[0])
        if b!=None:
            assert b in created
            use[b].append(i)
            if g in DATA or g in ('PUSH_CONDITION','BIT_STORE0'):parents.add(b)
    windows=[]
    for b in sorted(parents):
        ids=use[b];l=ids[0];r=ids[-1]+1
        if len(ids)>3 and ids[1]==l+1 and ids[2]==l+3 and ids[3]>l+5 and [g for g,*_ in ops[l:l+6]]==['CCX','CZ','HMR','PUSH_CONDITION','CZ','POP_CONDITION']:
            windows.append((l,l+6,b));l=ids[3]
        if ops[r-1][0]=='PUSH_CONDITION':r+=2
        windows.append((l,r,b))
    merged=[]
    for l,r,b in sorted(windows):
        if merged and l<merged[-1][1]:
            merged[-1][1]=max(r,merged[-1][1]);merged[-1][2].append(b)
        else:merged.append([l,r,[b]])
    spans={}
    for l,r,bs in merged:
        inside={d[-1] for g,d,b in ops[l:r] if g=='HMR'}
        assert not inside&parents
        assert all(not use[b] or use[b][-1]<r for b in inside)
        partial=any(use[b][-1]>=r for b in bs)
        if partial:assert len(bs)==1 and not any(g=='BIT_STORE0' for g,d,b in ops[l:r])
        spans[l]=(r,bs,inside,partial)
    return spans,created,use
def execute(ops,q,one,outer):
    q=q[:];loc={};z=0;ext=outer.copy();stack=[];on=1;paid=0
    for g,d,b in ops:
        if g=='PUSH_CONDITION':
            stack.append(on);on&=ext[b]
        elif g=='POP_CONDITION':on=stack.pop()
        elif g=='BIT_STORE0':
            if on and ext[b]:ext[d[0]]=0
        elif g=='HMR':
            assert on and not stack and b is None
            loc[d[-1]]=q[d[0]];q[d[0]]=0
        elif g in SIGN:
            if not on:continue
            u=ph(g,d,q,one)
            if b in loc:loc[b]^=u
            elif b==None or ext[b]:
                z^=u
                if g=='CCZ' and b is not None:paid+=1
        elif g in DATA:
            if on and (b==None or ext[b]):
                opdata(g,d,q,one)
                if g in ('CCX','CSWAP') and b!=None:paid+=1
        else:raise ValueError((g,d,b))
    assert not stack and not any(loc.values())
    return q,z,paid
def run(prog,x,peek=None,gatecheck=True):
    ops,spans,seen,use=prog
    one=(1<<len(x))-1; q=words(x)+[0]*14
    orig=q[:];debt={};fixed=0;angles=[];i=0
    while i<len(ops):
        if i in spans:
            end,bs,inner,partial=spans[i]
            assert all(k in debt for k in bs)
            for mask in range(1<<len(bs)):
                ext={b:mask>>j&1 for j,b in enumerate(bs)}
                w,z,c=execute(ops[i:end],q,one,ext)
                if not mask:
                    assert not z
                    baseline=w
                else:
                    assert w==baseline,(i,bs)
                    if partial:debt[bs[0]]^=z
                    else:
                        for k in bs:
                            if ext[k]:z^=debt[k]
                        assert z==0,(i,end,bs,mask,z.bit_count())
                        for k in bs:
                            if ext[k]:z^=debt[k]
                if peek:peek(i,end,bs,mask,q,z,c,one)
            if not partial:
                for k in bs:del debt[k]
            q=baseline;i=end;continue
        g,d,b=ops[i]
        if g=='HMR':
            a,j=d;debt[j]=q[a];q[a]=0
            if not use[j]:assert not debt.pop(j)
        elif g in SIGN:
            v=ph(g,d,q,one)
            if b==None:fixed^=v
            else:
                debt[b]^=v
                if i==use[b][-1]:assert not debt.pop(b),(i,b)
        elif g=='Z_POW':
            assert b==None;angles.append((d[1],q[d[0]]))
        else:
            assert g in DATA and b==None,(i,g,d,b)
            opdata(g,d,q,one)
        i+=1
    assert not debt and q==orig
    if not gatecheck:return None
    t=np.zeros(len(x),dtype=U)
    for val,mask in angles+[(1<<63,fixed)]:
        v=np.unpackbits(np.frombuffer(mask.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little')[:len(x)]
        t+=U(val)*v.astype(U)
    return t
def program(lines):
    ops=list(map(parse,lines))
    return (ops,*intervals(ops))
def symbolic_stats(prog):
    ops,spans,created,use=prog
    guarded=sum(1 for g,d,b in ops if g in ('CCX','CCZ','CSWAP') and b!=None)
    intervals0=[]
    for l,(r,bs,sub,p) in spans.items():
        intervals0.append(dict(begin=l+24,end=r+23,guard=bs,local=sorted(sub),partial=p,
                        branches=1<<len(bs)))
    return dict(groups=len(spans),measurements=len(created),local=sum(len(t[2]) for t in spans.values()),
            assignments=sum(1<<len(t[1]) for t in spans.values()),conditional_products=guarded,
            CCZ=sum(g=='CCZ' for g,*_ in ops),details=intervals0)
def taps(q,one):
    yield one,()
    for i,t in enumerate(q):yield t,(i,)
    for i,u in enumerate(q):
        if u:
            for j in range(i):yield u&q[j],(i,j)
def mine(prog):
    # A GF(2) inconsistency on a subset is a certificate that the fixed
    # entrance wires cannot carry the whole sign via Clifford phases there.
    x=np.r_[np.arange(1,257),np.arange(N-124,N+1),np.random.default_rng(42).integers(1,N+1,2750)]
    candidate={};tested={}
    def peek(i,r,bs,mask,q,z,c,one):
        if not c:return
        B={};features=[]
        for j,(f,t) in enumerate(taps(q,one)):
            features.append(t); rankput(B,f,1<<j)
        rank=len(B)
        sol=rankput(B,z)
        tested[i,mask]=(c,rank,sol!=None)
        if sol!=None:candidate[i,mask]=[f for j,f in enumerate(features) if sol>>j&1]
    run(prog,x,peek,False)
    return candidate,tested
def proof(lines,NX=N):
    prog=program(lines);out=symbolic_stats(prog)
    cand,tested=mine(prog)
    misses=Counter()
    def peek(i,e,bs,m,q,z,c,one):
        sel=(i,m)
        if sel not in cand:return
        for t in cand[sel]:
            z^=one if not t else q[t[0]] if len(t)==1 else q[t[0]]&q[t[1]]
        misses[sel]+=z.bit_count()
    print('checking',out['groups'],out['assignments'],'Clifford candidates',[(i+24,m) for i,m in cand],flush=True)
    total=0
    for x in chunks(65536):
        theta=run(prog,x,peek)
        check(out,'phase',x,theta,reference(x))
        total+=len(x)
        if total>=NX:break
    assert not out['phase']['failures']
    out.update(yielded=total,unpaid=0,dirty=0)
    out.update(clifford=[dict(start=i+24,mask=m,active=c,rank=rank,sample_ok=ok,misses=misses[i,m] if ok else None,
                            polynomial=cand.get((i,m))) for (i,m),(c,rank,ok) in tested.items()])
    return out
if __name__=='__main__':
    which=sys.argv[1]
    d=LO if which=='lane' else OUT
    p=d/'invsqrt.kmx'
    out=proof(p.read_text().splitlines()[23:])
    print(out['phase'],[(r['start'],r['mask'],r['active']) for r in out['clifford'] if r['misses']==0])
    report('sign_'+which,out,[p])
