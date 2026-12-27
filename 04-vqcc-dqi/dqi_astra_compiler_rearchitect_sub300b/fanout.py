# SPDX-License-Identifier: Apache-2.0
"""Projection-aware word IR. Signatures are candidate keys, never rewrite proofs."""
import ir,sys,json,zipfile,csv,itertools
from types import SimpleNamespace
from pathlib import Path
from collections import defaultdict,Counter
from bind import dump
sys.path.insert(0,str(Path('source').resolve()))
from trace_plan import mul
from functools import reduce,cache
from operator import xor
def inc(ms,w):return tuple(reduce(xor,(v for j,v in enumerate(w) if (m>>j)&1),0)for m in ms)
def inv(rows,w):
    r={}
    for m,v in zip(rows,w,strict=True):
        if v is None:continue
        while m:
            h=m.bit_length()-1
            if h not in r:r[h]=m,v;break
            x,y=r[h];m^=x;v^=y
        else:assert v==0
    a=[]
    for j in range(len(r)):
        m,v=r[j]
        a.append(inc((m,),a)[0]^v)
    return tuple(a)
def gf24():
    # Arithmetic-only loader for the pinned rank-99 tensor.
    with zipfile.ZipFile('source/vendor/dqi_source.zip') as z:
        n=next(n for n in z.namelist() if n.endswith('/extension24_tensor.py'))
        s=z.read(n).decode()
    env=dict(F=SimpleNamespace(mul=mul,square=lambda a:mul(a,a)),__name__='arithmetic',cache=cache)
    exec(compile(s[s.index('def trace('):],n,'exec'),env)
    assert env['DELTA']==2048
    return env['multiplication_tensor']()
def power(x,n):
    if n==0:return 1
    a=power(mul(x,x),n//2)
    return mul(a,x) if n&1 else a
def scale(a,w):
    cols=[mul(a,1<<j)for j in range(12)]
    return inc([sum((v>>i&1)<<j for j,v in enumerate(cols))for i in range(12)],w)
def plus(a,b):return tuple(x^y for x,y in zip(a,b,strict=True))
def unjet(i,a,s):
    d=2048+i
    # In the i-th place x^2+x=d, sqrt(x)=x+sqrt(d).
    # Invert native_place and the triangular transformation before old.top_trace.
    u=next(t for t in range(4096)if t^mul(t,t)==i)
    def back(w):return plus(w[:12],scale(u,w[12:])),w[12:]
    v,w=back(a);r,t=back(s)
    root=power(d,2048)
    return plus(v,plus(scale(root,r),scale(d,t))),plus(w,plus(r,scale(root^1,t)))
def trace_words(i,pair):
    # For 8 consecutive places the CRT cofactor is even-degree monic.
    # At place i all other polynomials reduce to constants i XOR j.
    z=power(reduce(mul,(j^i for j in range(8)if i!=j),1),4094)
    return scale(z,pair[1]),scale(z,plus(pair[0],pair[1]))
def main():
    ir.init();a,b=ir.aa,ir.bb
    terms=gf24()
    assert len(terms)==99 and all(x==y for x,y,z in terms)
    K=[x for x,y,z in ir.K];L=[x for x,y,z in terms]
    def forms(i,n):return tuple(a[i:i+n]),tuple(b[i:i+n])
    def word(i,m):return tuple(inv(m,w)for w in forms(i,len(m)))
    def sig(t):return '.'.join('%016x'%v for v in t)
    # Terminal and 7 converter post-pass replacements on the released branches.
    (p1,d1),(mixp,mixd),(p0,d0)=[word(61683+42*i,K) for i in range(3)]
    assert plus(p1,p0)==mixp and plus(d1,d0)==mixd
    border=iter([(p1,d1),(p0,d1),(p1,d0),(p0,d0)])
    jets=[]
    for i in range(1,8):
        offset=129502+297*(i-1)
        (A,W),(B,V),(S,U)=[word(offset+99*k,L) for k in range(3)]
        assert plus(A,S)==B and plus(W,U)==V
        a0=trace_words(i,unjet(i,A,S));w0=unjet(i,W,U)
        jets.extend([('K12',w0[0],a0[0]),('K12',w0[1],a0[1]),('L24',S,U)])
    jets=iter(jets)
    controls=defaultdict(list);pairs=defaultdict(list);spans=defaultdict(list)
    tokens={};products={};pcount=Counter();alignment=Counter();details=[]
    def label(x):return tokens.setdefault(x,len(tokens))
    hitclasses=Counter();xt={}
    for r in ir.calls:
        label0=r['kind'];i=r['t0'];j=r['t1'];n=r['raw_hi']-r['raw_lo'];idx=r['id']
        status='direct'
        if r['direct']:left,right=forms(i,n)
        elif r['stage']=='terminal_return':
            # 22 retained + 3 merged copies, uniquely realigned via overdetermined tensor relations.
            nominal=r['raw_lo']-317
            hits=[t for t in range(26)if ir.test(nominal-t)]
            assert len(hits)==1
            i=nominal-hits[0];j=i+41;left,right=forms(i,n)
            status='realigned';alignment[hits[0]]+=1
        elif r['stage'] in ('extract','extract_return'):
            assert i<0 and j>=0
            m=K if n==42 else L
            left,right=[inc(m,inv(m,(None,*g))) for g in forms(j-n+2,n-1)]
            i=j-n+2;status='cache_hole'
            cert=[(x['first'],x['last']) for x in json.load(open('evidence/release/cache11/certified.json'))]
            first=next(bisect_index for k,(f,h) in enumerate(cert) if (bisect_index:=ir.bisect.bisect_left(ir.op,f+4*k+1))>=0 and ir.bisect.bisect_left(ir.op,h+4*k+2)==i)
            assert sorted((a[first],b[first]))==sorted((left[0],right[0]))
        elif r['stage']=='terminal':
            x,y=next(border);left,right=inc(K,x),inc(K,y);status='border_reconstructed'
        else:
            assert r['stage']=='converter'
            v,x,y=next(jets);assert v==label0
            m=K if v=='K12' else L
            left,right=inc(m,x),inc(m,y);status='jet_reconstructed'
        assert len(left)==len(right)==n
        dim=24 if label0=='L24' else 12
        sigs=[ir.reduce(v)for v in [left,right]]
        assert all(len(v)==dim for v in sigs)
        l,h=map(label,sigs)
        for t,side in zip((l,h),'AB'):spans[t].append((idx,side))
        # Also compare ordered linear projection vectors identically (no GL equivalence).
        for v in [left,right]:controls[v].append(idx)
        for x,y in zip(left,right):
            pair=tuple(sorted((x,y)))
            if pair in xt:
                before=ir.calls[xt[pair]]
                hitclasses[before['stage'],r['stage']]+=1
            xt[pair]=idx
        prod=tuple(sorted((l,h)))
        pairs[prod].append(idx);pcount[status]+=1
        details.append(dict(id=idx,stage=r['stage'],kind=label0,caller=r['caller'],raw_lo=r['raw_lo'],raw_hi=r['raw_hi'],start=i,end=j,map=status,A=l,B=h,product=products.setdefault(prod,len(products)),ordered_A=sig(left),ordered_B=sig(right)))
    assert not list(jets) and not list(border)
    dump('algebra.csv',details)
    dump('operands.csv',[dict(operand=t,dim=len(v),fanout=len(spans[t]),basis=sig(v),uses=' '.join(str(i)+s for i,s in spans[t]))for v,t in tokens.items()])
    def info(c):
        return dict(classes=len(c),shared=sum(len(v)>1 for v in c.values()),max=max(map(len,c.values())),hist=dict(sorted(Counter(map(len,c.values())).items())))
    out=dict(coverage=pcount,terminal_alignment=alignment,raw=dict(Counter(r['kind']for r in ir.calls)),span=info(spans),ordered=info(controls),unordered_span_pairs=info(pairs),projection_products=len(xt),repeat_projections=sum(hitclasses.values()),repeat_path={'/'.join(k):v for k,v in hitclasses.items()})
    out['by_kind']={}
    for kind in out['raw']:
        d=defaultdict(list)
        for r in details:
            if r['kind']==kind:
                for s in ('A','B'):d[r[s]].append(r['id'])
        out['by_kind'][kind]=info(d)
    Path('fanout.json').write_text(json.dumps(out,indent=2));print(json.dumps(out)[:1700])
if __name__=='__main__':main()
