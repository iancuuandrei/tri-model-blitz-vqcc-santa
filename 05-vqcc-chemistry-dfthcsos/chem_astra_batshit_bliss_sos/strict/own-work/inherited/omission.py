# SPDX-License-Identifier: Apache-2.0
"""Shared-factor omitted high functions and terminal encoded-basis measurement.
The word inputs are not accessed by any control, even for the linear fan-out."""
from reduced import *
from ctypes import *
import json

def solution(rows):
    # Echelon with lowest pivot, matching the native screening pass.
    S={};x=[0]*128
    for v,m in rows:
        while v:
            a=(v&-v).bit_length()-1
            if a not in S:
                S[a]=(v,m)
                break
            v^=S[a][0];m^=S[a][1]
        else:assert not m
    for i in sorted(S,reverse=True):
        v,m=S[i]
        x[i]=m^mul(v,x)
    assert all(mul(v,x)==m for v,m in rows)
    return x

def put_basis(q):
    # Build the entire reachable subspace of quadratic signs, taking
    # a triangular basis in the original coordinates and reversing it.
    early=[];terms=[];measure=[];live=[];S={}
    def append(v,g):
        add(S,v,1<<len(terms));terms.append(g)
    def admit(i):
        append(q[i],str(i))
        for j in live:append(q[i]&q[j],f'{i}.{j}')
        live.append(i)
    append(ALL,'~')
    for i in range(11):admit(i)
    pend=[i for i in q if i>=46]
    while pend:
        T=S.copy()
        for i in pend:
            result=add(T,q[i],1<<(5000+i))
            if result!=None:break
        else:return
        src=(result>>5000)^(1<<i)
        if src:
            for j in bits(src):q[i]^=q[j]
            early.append('l '+str(i)+' = '+' '.join(str(j) for j in bits(src)))
        f=result&((1<<5000)-1)
        measure.append('m '+str(i)+' = '+' '.join(terms[j] for j in bits(f)))
        pend.remove(i);admit(i)
    return early+measure[::-1],sum(len(l.split())-3 for l in early)

def instance(path,d,rng):
    # Realize the last d coordinates of the original C-4 cache as a
    # common-control bank. Its basis need not match the original wire order.
    old={i:pack((np.arange(A)>>i)&1) for i in range(11)}
    c=[];p=[];linear=[]
    def form(v):
        return reduce(xor,(old[int(i)] if i!='~' else ALL for i in v),0)
    for line in path.read_text().splitlines():
        s=line.split()
        if s[0]=='s':
            t=int(s[1]);j=s.index('*');h=s.index('>') if '>' in s else len(s)
            a,b=form(s[3:j]),form(s[j+1:h])
            if t>=46:
                old[t]=a&b;c.append(line)
            else:p.append((a,b,t,sum(1<<int(i) for i in s[h+1:])))
        if s[0]=='l':
            t=int(s[1])
            linear.append((t,form(s[s.index('=')+1:])^(ALL if '~' in s else 0)))
    assert len(c)==79
    start=125-d
    q={i:x for i,x in old.items() if i<start}
    ids=[*range(4,11),*range(57,start)]
    def rand():
        a=sum(1<<i for i in ids if rng.getrandbits(1))
        return a,reduce(xor,(q[i] for i in bits(a)),0)
    oldspace=span(old.values())
    for attempt in range(32):
        y,vy=rand()
        T={};xs=[];products=[]
        for i,x in q.items():add(T,x,1<<i)
        for t in range(256):
            u,v=rand()
            w=v&vy
            if solve(oldspace,w)==None:continue
            if add(T,w,1<<(start+len(xs))) is None:
                xs.append(u);products.append(w)
                if len(xs)==d:break
        if len(xs)==d:break
    else:raise RuntimeError('no common-control complement')
    add(T,ALL,1<<128)
    mask=(1<<start)-1
    allowed=mask^((1<<46)-1)
    def coords(x):
        a=solve(T,x)
        assert a!=None
        return a&mask,(a>>start)&((1<<d)-1),(a>>128)&1
    items=[(coords(a),coords(b),t,f) for a,b,t,f in p]
    L=[(t,coords(x)) for t,x in linear]
    required=[(a&allowed,0) for a in xs+[y]]
    spec=dict(base=q,lines=c[:-d],omitted=products,Y=y,X=xs,items=items,L=L,required=required,allowed=allowed,start=start)
    return spec

def plan(m,ntrials,seed):
    rows=[(v&m['allowed'],rhs) for a,b,_,_ in m['items'] for v,rhs,s in (a,b)]+m['required']
    data=(c_uint64*(3*len(rows)))(*(y for x,v in rows for y in (x&((1<<64)-1),x>>64,v)))
    n=len(m['items']);d=len(m['X'])
    idx=(c_int*n)();stats=(c_int*2)()
    fn=CDLL(str(Path('windows.so').resolve())).search
    rank=fn(n,d,len(m['required']),ntrials,seed,data,idx,stats)
    assert rank>0
    return [[m['items'][j] for j,i in enumerate(idx) if i==group] for group in range(stats[1])],rank,stats[0]

def emit_encoded(m,groups,reserve=0):
    q=m['base'].copy();start=m['start'];allowed=m['allowed']
    tmp=start
    out=['plan 1','sel 11','words 5 7',f'scratch {start-46+1}']+m['lines']
    direct=[0]*128
    for t,(a,extra,one) in m['L']:
        if one or a:out.append(f'l {t}'+(' ~' if one else '')+' = '+' '.join(map(str,bits(a))))
        direct[t]=extra
    current=[0]*128
    stats=[]
    for g,items in enumerate(groups):
        mask=allowed
        if reserve and g==len(groups)-1:
            mask&=~((1<<(57+reserve))-1)
        rows=[(a&mask,r) for a,r in m['required']]+[(a&mask,r) for A0,B0,t,f in items for a,r,s in (A0,B0)]
        S={}
        if any(add(S,a,r) for a,r in rows):return
        target=solution(rows)
        delta=[a^b for a,b in zip(current,target)]
        if g==0:
            for i in range(11,46):delta[i]=direct[i]
        # The exact cost of a transition is the binary rank of its
        # coefficient matrix. Factor it as a product of two full-rank maps.
        S={};left=[];dest=[]
        for i,v in enumerate(delta):
            z=solve(S,v)
            if z==None:
                add(S,v,1<<len(left))
                left.append(v);dest.append([]);z=1<<(len(left)-1)
            for u in bits(z):dest[u].append(i)
        for v,fan in zip(left,dest):
            out.append(fmt(mul(v,m['X']),m['Y'],tmp))
            out.append('c '+str(tmp)+' > '+' '.join(map(str,fan)))
            out.append('e '+str(tmp))
        current=target
        stats.append(len(left))
        for a,b,t,f in items:
            out.append(fmt(a[0]^(a[2]<<128),b[0]^(b[2]<<128),t,f))
    for j in q:q[j]^=mul(current[j],m['omitted'])
    fin=put_basis(q)
    if fin is None:return
    steps,cx=fin
    kept=len(span(current))
    return out+steps,stats,cx,kept

def run(k,root,ds,count):
    dst=Path(root);dst.mkdir(exist_ok=True)
    records=[]
    for d in ds:
        seed=1297*k+17*d+429
        m=instance(Path('proto_plans' if k in CODED else 'dense')/f'angle_k_{k}.plan',d,Random(seed))
        groups,rank,t=plan(m,count,seed)
        result=emit_encoded(m,groups)
        rec=dict(k=k,omitted=d,batches=[len(g) for g in groups],screened=count,seed=seed,trial=t,rank_price=rank,terminal_closed=result!=None)
        if not result:
            # A row capacity restriction on the terminal window keeps the
            # degree-two bootstrap intact. Only split off a shorter window
            # when the existing terminal batch lacks a quadratic flag.
            for reserve in [5,10,14,18]:
                final=groups[-1]
                cap=(68-2*d-1-reserve)//2-2
                trial=groups if len(final)<=cap else groups[:-1]+[final[:-cap],final[-cap:]]
                result=emit_encoded(m,trial,reserve)
                if result:
                    rec.update(reserve=reserve,terminal_closed=True,batches=[len(g) for g in trial])
                    break
        if result:
            lines,stats,cx,kept=result
            assert sum(stats)<=rank+(d if 'reserve' in rec else 0)
            rec.update(ccx=sum(l.startswith('s ') for l in lines),original=79+len(m['items']),updates=stats,retained_rank=kept,encoded_cx=cx,qubits=m['start']+2)
            dir=dst/f'd{d}';dir.mkdir(exist_ok=True)
            (dir/f'angle_k_{k}.plan').write_text('\n'.join(lines)+'\n')
        print(rec,flush=True)
        records.append(rec)
        (dst/f'report{k}.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':
    for k in map(int,sys.argv[4:]):run(k,sys.argv[1],list(map(int,sys.argv[2].split(','))),int(sys.argv[3]))
