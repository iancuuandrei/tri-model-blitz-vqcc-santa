# SPDX-License-Identifier: Apache-2.0
"""Exact rank-one closure inside the pinned product spaces. Standard library only."""
import ast, io, json
from zipfile import ZipFile
from functools import cache,lru_cache
from types import SimpleNamespace
from collections import Counter
from field import *

def pivots(rows):
    p={}
    for i,x in enumerate(rows):
        w=1<<i
        while x:
            j=x.bit_length()-1
            if j not in p:p[j]=x,w;break
            y,t=p[j];x^=y;w^=t
    return p
def red(x,p):
    y=w=0
    while x:
        j=x.bit_length()-1
        if j in p:
            a,b=p[j];x^=a;w^=b
        else:y|=1<<j;x^=1<<j
    return y,w
def mat(x,y,n):
    return sum(y<<(n*i) for i in range(n)if x>>i&1)
def kernel(rows):
    p={}
    for i,x in enumerate(rows):
        w=1<<i
        while x:
            j=x.bit_length()-1
            if j not in p:p[j]=x,w;break
            y,t=p[j];x^=y;w^=t
        if not x:yield w
def nonsymmetric(ts,n):
    p=pivots(mat(a,b,n)for a,b,w in ts)
    assert len(p)==len(ts)
    bas=[[red(1<<(n*i+j),p)[0]for j in range(n)]for i in range(n)]
    rows=[0]*n
    for v in range(1,1<<n):
        # Gray traversal.
        x=v^(v>>1)
        rows=[l^r for l,r in zip(rows,bas[(v&-v).bit_length()-1])]
        ker=list(kernel(rows))
        for t in range(1,1<<len(ker)):
            y=lin(ker,t)
            r,w=red(mat(x,y,n),p)
            assert not r
            yield w
def symmetric(ts,n):
    assert all(a==b for a,b,w in ts)
    p=pivots(mat(a,b,n)for a,b,w in ts)
    assert len(p)==len(ts)
    candidates=[0]
    # At width d, require that the leading d-square is attainable.
    # This never filters an extendible rank-one matrix.
    counts=[]
    for d in range(1,n+1):
        m=(1<<d)-1
        h=pivots(mat(a&m,b&m,d)for a,b,w in ts)
        if len(h)<d*(d+1)//2:
            candidates=[v for u in candidates for v in (u,u+(1<<(d-1))) if not red(mat(v,v,d),h)[0]]
        else:candidates+=[u+(1<<(d-1))for u in candidates]
        counts.append(len(candidates)-1)
    return [red(mat(v,v,n),p)[1]for v in candidates if v],counts
def archive():
    # Keep only pure functions from the pinned Apache-2.0 extension tensor generator,
    # by Syed Asad Ali. No module-level code, project imports or circuit routines.
    with ZipFile(BASE/'source.zip') as z:
        need={'_toom4_quartic_terms','_toom4_tower12_raw_terms','_gf8_toom4_mul12','_gf_sub_mul','_sub_inv_gf','_karatsuba_terms'}
        t=ast.parse(z.read('vendor/scripts/cirq_gf2_tower.py').decode())
        t.body=[a for a in t.body if isinstance(a,ast.FunctionDef)and a.name in need]
        context={'lru_cache':lru_cache}
        exec(compile(t,'cirq_gf2_tower.py','exec'),context)
        base=list(context['_toom4_quartic_terms'](12,0x1053))
        pair=json.loads(z.read(next(u for u in z.namelist()if u.endswith('/minorcircuit_22187.json'))))['terms']
        with ZipFile(io.BytesIO(z.read('vendor/dqi_source.zip'))) as inner:
            name=next(u for u in inner.namelist()if u.endswith('/night_root/extension24_tensor.py'))
            src=inner.read(name).decode()
    tree=ast.parse(src)
    tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef)]
    env=dict(F=SimpleNamespace(mul=f,square=sq),cache=cache,DELTA=2048)
    exec(compile(tree,name,'exec'),env)
    ext=env['multiplication_tensor']()
    return pair,ext,base
def exact(ts,n,target):
    for i in range(n):
        for j in range(n):
            assert total(w for a,b,w in ts if a>>i&1 and b>>j&1)==target(1<<i,1<<j)
def study(ts,sol):
    n=len(ts)
    assert {1<<i for i in range(n)}<=set(sol)
    extra=[z for z in sol if z.bit_count()>1]
    result=dict(rank=n,rank_one_matrices=len(sol),extra=len(extra),extra_support=sorted([z.bit_count()for z in extra]))
    # A missing original weight must be supplied by at least one incident extra term.
    if not extra:
        result.update(fixed_span_minimum=n)
    else:
        supported=reduce(int.__or__,extra)
        weights=[w for i,(_,_,w)in enumerate(ts) if supported>>i&1]
        result.update(possible_columns=supported.bit_count())
        assert supported.bit_count()==sum(t.bit_count() for t in extra)
        freq=[max(Counter(w for i,(_,_,w)in enumerate(ts) if z>>i&1).values()) for z in extra]
        result.update(max_weight_repeats=freq,fixed_span_minimum=n-sum(max(0,x-1) for x in freq))
        if all(z.bit_count()==2 for z in extra) and len(weights)==2*len(extra):
            ranks=[len(pivots(w for i,(_,_,w)in enumerate(ts) if z>>i&1)) for z in extra]
            result.update(disjoint_pair_ranks=ranks,fixed_span_minimum=n-len(weights)+sum(ranks))
    return result
def joint_checks(pair):
    # Reconstitute only the archived tensor construction on the actual three B sites.
    with ZipFile(BASE/'source.zip') as z:
        tree=ast.parse(z.read('polarized_gf16_kernels.py').decode())
    keep={'_invert_gf2_cols','jb186_terms_for_pair'}
    tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name in keep]
    env=dict(cache=cache,F12=SimpleNamespace(mul=f,pow=powf,invert=fi),
             _mc62_x2_terms_local=lambda:[(b,a,w)for a,b,w in pair])
    exec(compile(tree,'polarized_gf16_kernels.py','exec'),env)
    count=0
    for a,j in [(1,0),(2,0),(2,1)]:
        diff=ka(2*a)^ka(2*j)
        ts=env['jb186_terms_for_pair'](diff,root(2*a^diff^2048))
        assert len(ts)==186
        def term(h,n):
            v=(h&4095)^ks(4096+2*a,h>>12)
            w=root(h&4095)^ks((4096+2*a)^root(ka(2*j)),root(h>>12))
            return kref(v,n)|(kref(w,n)<<24)
        exact(ts,24,term)
        count+=24*24
    return count
def run():
    pair,ext,base=archive()
    exact(base,12,f)
    sol12=list(nonsymmetric(base,12))
    exact(pair,12,lambda x,y:f(x,y)|(f(x,sq(y))<<12))
    exact(ext,24,kref)
    sol=list(nonsymmetric(pair,12))
    rep=study(pair,sol)
    se,counts=symmetric(ext,24)
    return dict(joint_b_basis_pairs=joint_checks(pair),base=study(base,sol12),paired=rep,extension=study(ext,se),prefix_counts=counts,
       basis_pairs=[144,144,576],scope='Input tensor span fixed. Arbitrary binary rank-one products within that span, arbitrary output masks. No universal rank claim.')
if __name__=='__main__':print(json.dumps(run(),indent=2))

