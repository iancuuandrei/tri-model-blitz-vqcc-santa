# SPDX-License-Identifier: Apache-2.0
"""Pack signed parity columns. Choose the polarity of each adder to absorb constant shifts."""
from lower import *
from itertools import product

def words(terms,nb):
    columns=defaultdict(list)
    for mask,wt in sorted(terms.items()):
        if not mask:continue
        for k in range(min(nb,abs(wt).bit_length())):
            if abs(wt)>>k&1:columns[k].append((mask,1 if wt>0 else -1))
    output=[]
    while columns:
        i=min(columns)
        run=[]
        for j in range(i,nb):
            if j not in columns:break
            opts=[(x,s) for x,s in columns[j] if xor_matrix([v[0] for v in run]+[x]) is not None]
            if not opts:break
            cur=min(opts,key=lambda xs:(xs[0].bit_count(),xs[0]))
            run.append(cur)
            columns[j].remove(cur)
            if not columns[j]:del columns[j]
        ci=None
        if i in columns:
            for x in columns[i]:
                if xor_matrix([v[0] for v in run]+[x[0]]) is not None:
                    ci=x
                    columns[i].remove(x)
                    if not columns[i]:del columns[i]
                    break
        output.append((i,run,ci))
    return output

def schedule(terms,n):
    groups=words(terms,n)
    # A complemented parity exchanges +a with -(1-a) at the price of an offset.
    states={terms.get(0,0):[]}
    for i,run,cin in groups:
        nxt={}
        for val,seen in states.items():
            for polarity in (1,-1):
                correction=sum((polarity-s)<<(i+j) for j,(_,s) in enumerate(run))//2
                if cin:correction+=(polarity-cin[1])*(1<<i)//2
                for inject in ([0] if cin else [0,1]):
                    rem=val-correction-polarity*(inject<<i)
                    if rem not in nxt:nxt[rem]=seen+[(polarity,inject)]
        states=nxt
    def cost(v):
        x=v%(1<<n)
        k=0
        for j in range(n):
            if x&1:
                k+=n-j
                x+=1 if x&3==3 else -1
            x>>=1
        return k,abs(v)
    best=min(states,key=cost)
    return list(zip(groups,states[best])),best

def dense_run(c,t,src,cin):
    n=len(t)
    k=len(src)
    free=c.cap-c.live
    if n==1 or (free>=2 and NW.plan(n-2,free)[0] is not None):
        return add(c,src,t,cin)
    if k==1 and cin is None:return increment(c,t,src[0])
    if free and k>=n-1:
        return add(c,src,t,cin)
    dirty=sorted(set(range(c.next))-set(c.free)-set(t)-set(src)-{cin})
    # Compute the low part and carry on a short clean prefix if the outside dirty bank is too small.
    need=max(0,n-k-2)
    if len(dirty)+free-1<need:
        if k>=2 and free>=1:
            cut=max(k+1,min(n-2,k+2))
            carry=c.alloc(1)[0]
            block=t[:cut]
            base=len(c.ops)
            if free>=2:
                dense_run(c,block+[carry],src,cin)
            else:
                if cin is not None:increment(c,block+[carry],None if cin==ONE else cin)
                for j,u in enumerate(src):increment(c,block[j:]+[carry],u)
            calc=c.ops[base:]
            increment(c,t[cut:],carry)
            c.ops.extend(c.mirror(calc))
            c.free_([carry])
            dense_run(c,block,src,cin)
            return
        if cin is not None:increment(c,t,None if cin==ONE else cin)
        return runadd(c,src,t)
    extra=c.alloc(max(0,need-len(dirty)))
    q=c.alloc(1)[0]
    if cin==ONE:c.x(q)
    d=(dirty+extra)[:need]+[None,None]
    dense(c,src+d,t,q if not isinstance(cin,int) else cin)
    if cin==ONE:c.x(q)
    neg(c,t[k:])
    dense(c,d,t[k:],q)
    neg(c,t[k:])
    c.free_([q]+extra)

def packed_sum(c,sig,t,terms):
    ops,k=schedule(terms,len(t))
    for (i,word,cin),(sgn,inj) in ops:
        parts=word+([cin] if cin else [])
        piv,logic=xor_matrix([x for x,_ in parts])
        for a,b in logic:c.cx(sig[a],sig[b])
        flags=[sig[w] for w,(_,s) in zip(piv,parts) if s!=sgn]
        neg(c,flags)
        if sgn==-1:neg(c,t[i:])
        dense_run(c,t[i:],[sig[w] for w in piv[:len(word)]],sig[piv[-1]] if cin else (ONE if inj else None))
        if sgn==-1:neg(c,t[i:])
        neg(c,flags)
        for a,b in reversed(logic):c.cx(sig[a],sig[b])
    const(c,t,k)
