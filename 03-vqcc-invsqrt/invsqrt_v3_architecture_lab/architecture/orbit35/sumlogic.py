# SPDX-License-Identifier: Apache-2.0
"""Reversible extraction of a bit of a signed sum of XORs. The low
accumulator is returned clean even with no spare carry wires."""
from synth import *
import random
from collections import Counter
import itertools

def select_rows(n,coeffs,m):
    # All rows positive after recoding a negative bit as complemented.
    # An unused pair is any linear form plus its complement. It adds
    # a known constant which is included in the integer recurrence.
    rng=random.Random(943)
    init=tuple(sorted((mask,v)for mask,v in coeffs.items() if mask and v))
    for k in range(1,14):
        states=[(init,coeffs.get(0,0),[])]
        for p in range(m):
            width=k*(2 if p==0 else 1);keep={}
            for vec,const,done in states:
                odd=[a for a,b in vec if b&1]
                if len(odd)>width+1:continue
                slot=(width+1-len(odd))%2==0
                empty=(width+int(slot)-len(odd))//2
                if k<2 and empty:continue
                digitset=range(1<<len(odd)) if len(odd)<=8 else [rng.getrandbits(len(odd))for _ in range(160)]
                for pat in digitset:
                    con=const-pat.bit_count()-empty
                    if slot and con%2:continue
                    newc=con//2
                    sgn={a:(pat>>i)&1 for i,a in enumerate(odd)}
                    nxt=tuple((a,v)for a,b in vec if (v:=(b//2+sgn.get(a,0))%(1<<(m-p)))!=0)
                    key=(nxt,newc%(1<<(m-p)))
                    if key not in keep:keep[key]=(nxt,newc,done+[(list(sgn.items()),empty,None if slot else con%2)])
            states=sorted(keep.values(),key=lambda z:(sum(b&1 for _,b in z[0]),sum(b.bit_count()for _,b in z[0])))[:150]
            if not states:break
        if not states:continue
        for items,constant,cols in states[:15]:
            for _ in range(25):
                outs=[];rows=[[]for i in range(k)]
                for i,(real,pairs,w) in enumerate(cols):
                    digits=list(real)
                    for j in range(pairs):
                        tmp=rng.randrange(1,1<<n)
                        digits.extend(((tmp,0),(tmp,1)))
                    rng.shuffle(digits)
                    outs.append(digits.pop() if w is None else (0,w))
                    for j,row in enumerate(rows):
                        row.append(digits.pop())
                        if i==0:row.append(digits.pop())
                    assert not digits
                if all(rank([a for a,b in row])==m+1 for row in rows):
                    return outs,rows,(xors(a for a,b in items if b&1),constant&1)
    raise RuntimeError(('packing',n,m,coeffs))
def rank(col):
    base={}
    for x in col:
        while x:
            p=x.bit_length()-1
            if p not in base:base[p]=x;break
            x^=base[p]
    return len(base)
def xors(seq):
    v=0
    for a in seq:v^=a
    return v
def terms(mask):
    return [i for i in range(mask.bit_length()) if mask>>i&1]
def contribute(c,x,t,digit):
    a,b=digit
    if b:c.x(t)
    for i in terms(a):c.cx(x[i],t)
def basis(c,x,row):
    seq=[];forms=[a for a,b in row];ws=[]
    for i,(a,b) in enumerate(row):
        p=next(j for j in terms(forms[i])if j not in ws)
        ws.append(p)
        rem=forms[i]^(1<<p)
        for j in terms(rem):
            c.cx(x[j],x[p]);seq.append((x[j],x[p]))
        for j in range(i+1,len(row)):
            if forms[j]>>p&1:forms[j]^=rem
    for j,(a,b) in zip(ws,row):
        if b:c.x(x[j])
    def restore():
        for j,(a,b) in zip(ws,row):
            if b:c.x(x[j])
        for a,b in reversed(seq):c.cx(a,b)
    return [x[i]for i in ws],restore

def ripple(c,src,tgt,carry,top):
    made=[]
    for a,b in zip(src[:-1],tgt[:-1]):
        c.cx(a,b);c.cx(a,carry);c.ccx(carry,b,a)
        made.append((a,b,carry));carry=a
    a,b=src[-1],tgt[-1]
    c.cx(a,b);c.cx(a,carry);c.ccx(carry,b,top)
    c.cx(a,top);c.cx(a,carry);c.cx(carry,b)
    for a,b,carry in reversed(made):
        c.ccx(carry,b,a);c.cx(a,carry);c.cx(carry,b)
def extract_bit(c,x,target,formula,mod=None):
    e=formula['b']-1 if mod is None else mod
    coeffs={sum(1<<k for k in a):int(v)for a,v in zip(formula['terms'],formula['weights'])if v}
    if not e:
        for i,k in coeffs.items():
            if k&1:contribute(c,x,target,(i,0))
        return 0
    initial,rows,extra=select_rows(len(x),coeffs,e)
    scratch=c.alloc(e)
    start=len(c.ops)
    for q,d in zip(scratch,initial):contribute(c,x,q,d)
    for row in rows:
        sources,undo=basis(c,x,row)
        ripple(c,sources[1:],scratch,sources[0],target);undo()
    contribute(c,x,target,extra)
    back=c.mirror([o for o in c.ops[start:]if o[-1]!=target and not (o[0]=='CX' and o[2]==target)and not(o[0]=='X' and o[1]==target)])
    c.ops.extend(back)
    c.free_(scratch)
    return len(rows)
def test(path):
    doc=read(path);n=doc['n']+doc['m']+int(doc['kind']=='inverse')
    c=core.Tape(35);c.tag('FIT')
    q=17
    k=extract_bit(c,list(range(n)),q,doc)
    x=np.arange(1<<n,dtype=np.int64)
    s=K.Sim(len(x),35)
    s.set_word(range(n),x);s.run(c.ops)
    y=x*0
    for a,b in zip(doc['terms'],doc['weights']):
        if a:y+=b*np.bitwise_xor.reduce([(x>>i)&1 for i in a],axis=0)
        else:y+=b
    assert np.array_equal((y>>(doc['b']-1))&1,s.q[q])
    assert not s.q[22:].any()
    print(path.name,k,c.toffolis_exp(),flush=True)
if __name__=='__main__':
    for z in ('forward_6_3_3','forward_8_2_4','inverse_9_2_5'):test(ROOT/('fit_'+z+'.json'))

