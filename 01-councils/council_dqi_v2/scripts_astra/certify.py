"""Recheck proposed products with exact bit vectors and independent interval origins.
No hash comparison is used for accepting any reuse or for adjacent tensor ranks.
"""
from algebra import *
from itertools import chain
class Buffer:
    def __init__(self):
        self.v=vector('I');self.base=0;self.ch=iter(chunks())
    def span(self,l,r):
        assert self.base<=l
        if l-self.base>32768:
            take=min(l-self.base,len(self.v))
            del self.v[:take]
            self.base+=take
        while self.base+len(self.v)<r:
            w=next(self.ch)
            if not self.v and self.base+len(w)<=l:self.base+=len(w)
            else:self.v.extend(w)
        return self.v[l-self.base:r-self.base]
def run(vs,anchors=None):
    """Exact formal local normal form. Offsets in bit zero. Returns control pairs
    for CCX events at anchors, or all CCX events if anchors is None."""
    qv=[2<<h for h in range(889)]
    atom=890
    out=[]
    need=anchors is not None
    d=0
    known={}
    for i,v in enumerate(vs):
        op=v>>20;y=(v>>10)&1023;z=v&1023
        if op==CX and not d:qv[z]^=qv[y]
        elif op==SWAP and not d:qv[y],qv[z]=qv[z],qv[y]
        elif op==X and not d:qv[z]^=1
        elif op in (HMR,RESET) and not d:qv[z]=0
        elif op in (ALLOC,FREE,CZ,Z):pass
        elif op==BEGIN:d+=1
        elif op==END:d-=1
        elif op<1024 and not d:
            a,c=qv[op],qv[y]
            if not need or i in anchors:out.append((i,a,c,op,y,z))
            if need and i in anchors:
                key=(a,c) if a<c else (c,a)
                if key not in known:known[key]=atom;atom+=1
                qv[z]^=1<<known[key]
            else:qv[z]^=1<<atom;atom+=1
        elif 1024<=op<2048:pass
        else:
            assert op<3072 or op in (MCX,MSWAP,MX,X,CX,SWAP,HMR,RESET)
            qv[z]=1<<atom;atom+=1
            if op in (MSWAP,SWAP) or 2048<=op<3072:qv[y]=1<<atom;atom+=1
    assert d==0,(d,len(vs))
    return out
def accept(terminal_start=32211349):
    rows=list(csv.DictReader((OUT/'matches.csv').open()))
    groups=[]
    for i,r in sorted(enumerate(rows),key=lambda p:int(p[1]['begin'])):
        a,b0=int(r['begin']),int(r['end'])
        if not groups or groups[-1][1]<a:groups.append([a,b0,[]])
        groups[-1][1]=max(b0,groups[-1][1]);groups[-1][2].append((i,a,b0))
    print('coalesced intervals',len(groups),'events',sum(b-a+1 for a,b,_ in groups))
    buf=Buffer()
    ct=Counter()
    for l,r,sp in groups:
        if terminal_start<=l<terminal_start+642:l=terminal_start
        sub=buf.span(l,r+1)
        keys=set(x-l for i,a,b0 in sp for x in (a,b0))
        got={l+i:(min(a,c),max(a,c),x,y,z) for i,a,c,x,y,z in run(sub,keys)}
        for j,a,b0 in sp:
            row=rows[j]
            u,w=got[a],got[b0]
            assert u[2:]+w[2:]==tuple(int(row[k]) for k in ('x1','y1','z1','x2','y2','z2'))
            match=u[:2]==w[:2]
            row['exact']=int(match)
            ct[row['first_stage'],row['stage'],match]+=1
        check()
    print('exact',ct)
    schedules=defaultdict(list)
    for row in rows:
        if row['exact']:
            mask=int(row['pool'],16)
            if mask:
                schedules[row['stage'],mask].append((int(row['begin']),int(row['end'])))
    pools=[]
    for (st,m),ints in schedules.items():
        # Disjoint or identical pools within each stage. Earliest-finish maximizes
        # cardinality for one lane. For many lanes use latest compatible lane.
        live=[-1]*m.bit_count();chosen=[]
        for a,b0 in sorted(ints,key=lambda x:x[1]):
            avail=[i for i,e in enumerate(live) if e<a]
            if avail:
                i=max(avail,key=live.__getitem__)
                live[i]=b0;chosen.append((a,b0,i))
        pools.append(dict(stage=st,mask=ranges(m),size=m.bit_count(),intervals=len(ints),max_fixed=len(chosen),chosen=chosen))
    print([(p['stage'],p['mask'],p['intervals'],p['max_fixed']) for p in pools])
    # Unlimited moves between idle hosts still obey the coherent cut capacity.
    exact=[r for r in rows if r['exact']]
    byst=Counter(r['stage'] for r in exact)
    summary={}
    for st in byst:
        sp=[(int(r['begin']),int(r['end'])) for r in exact if r['stage']==st]
        def optimal(k):
            live=[];count=0
            for a,b1 in sorted(sp):
                live=[x for x in live if x>=a]+[b1]
                if len(live)>k:live.remove(max(live))
                else:count+=1
            return count
        summary[st]={str(j):optimal(j) for j in (1,2,4,6,12,16,24,32,48,64,256)}
    dump('certificate.json',dict(classification=[(*k,v) for k,v in ct.items()],fixed=pools,extra_clean_ceiling=summary))
    with (OUT/'certified.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(summary)
def reduceword(a,p):
    while a:
        j=a.bit_length()
        if j not in p:p[j]=a;return 1
        a^=p[j]
    return 0
def rank(u):
    p={}
    for a in u:reduceword(a,p)
    return len(p)
def degree2(pairs):
    # Encode inputs in the common independent linear basis. The strict lower
    # triangle of a*b + b*a is the degree-two part of Boolean multiplication.
    piv={}
    def coords(x):
        t=0
        while x:
            k=x.bit_length()
            if k not in piv:piv[k]=(x,1<<len(piv))
            y,v=piv[k];t^=v;x^=y
        return t
    src=[(coords(a),coords(b)) for a,b in pairs]
    out=[]
    n=len(piv)
    for a,b in src:
        v=0
        for u,w in ((a,b),(b,a)):
            while u:
                i=u.bit_length()-1
                v^=(w&((1<<i)-1))<<(n*i)
                u^=1<<i
        out.append(v)
    return out
def adjacent():
    by=spans()
    seq=sorted((t,*v) for t,v in by.items())
    buf=Buffer()
    cnt=Counter()
    bypair=defaultdict(Counter)
    split_stats=Counter()
    details=[]
    for (t,e,i,s,st,l,r),(u,f,j,h,st1,a,c) in zip(seq,seq[1:]):
        if e!=u:continue
        vs=buf.span(l,c)
        got=run(vs)
        assert len(got)==s+h and len([1 for line,*_ in got if line<r-l])==s,(len(got),s,h,st,i,j)
        raw=[(x>>1,y>>1) for _,x,y,*_ in got]
        left=raw[:s];right=raw[s:]
        def components(ans,k):
            if k==166:return [ans[:62],ans[62:124],ans[124:]]
            if k==186:return [ans[:62],ans[62:124],ans[124:]]
            if k==84:return [ans[:42],ans[42:]]
            return [ans]
        def record_split(a,b):
            sp0=set(chain.from_iterable(a));sp1=set(chain.from_iterable(b))
            haspair=len(a)==62 or len(b)==62
            if not haspair:return
            split_stats['edges']+=1
            split_stats['common_forms_sum']+=len(sp0&sp1)
            split_stats['same_form']+=int(bool(sp0&sp1))
            split_stats['common_subspace']+=int(rank(sp0)+rank(sp1)>rank(sp0|sp1))
            split_stats['common_product']+=len({tuple(sorted(x)) for x in a}&{tuple(sorted(x)) for x in b})
        C=components(left,s)
        for a1,b1 in zip(C,C[1:]):record_split(a1,b1)
        record_split(C[-1],components(right,h)[0])
        v0=set(chain.from_iterable(left));v1=set(chain.from_iterable(right))
        n0=rank(v0);n1=rank(v1);n=n0+n1-rank(v0|v1)
        same=len(v0&v1)
        # Exact kernel dimension for deleting whole rank-one factors while allowing
        # arbitrary binary downstream output maps on this fixed dictionary.
        if n>1:
            prod=degree2(raw)
            p0=rank(prod[:s]);p1=rank(prod[s:])
            share=p0+p1-rank(prod)
            intr=s+h-p0-p1
        else:share=intr=0
        exact=len({tuple(sorted(p)) for p in left}&{tuple(sorted(p)) for p in right})
        match=0
        if n>=12:
            for a0 in zip(*left):
                for b0 in zip(*right):
                    if rank(a0)==rank(b0)==rank(a0+b0) and rank(a0)>=12:match=1
        assert share>=0
        key=f'{s}+{h}'
        for stats in (cnt,bypair[key]):
            stats['adjacencies']+=1
            stats['intersect']+=int(n>0)
            stats['shared_12_or_more']+=int(n>=12)
            stats['same_operand_span']+=match
            stats['same_projection']+=int(same>0)
            stats['common_forms_sum']+=same
            stats['duplicate_product']+=exact
            stats['cross_quadratic_dependencies']+=share
            stats['intrinsic_on_intersecting']+=intr
        details.append((i,j,st,st1,key,n0,n1,n,match,same,exact,share,intr))
        if len(details)%500==0:print(len(details),check())
    print(cnt)
    dump('adjacent.json',dict(total=cnt,by_pair=bypair,paired62=split_stats))
    with (OUT/'adjacent.csv').open('w',newline='') as fh:
        w=csv.writer(fh);w.writerow('block1 block2 stage1 stage2 sizes span1 span2 intersection same_operand same_forms exact_products cross_degree2 intrinsic_if_intersect'.split())
        w.writerows(details)
if __name__=='__main__':accept();adjacent()
