# SPDX-License-Identifier: Apache-2.0
"""A column-independent tail. Simultaneously kill seven bank directions and
complete an eighth by solving a fifth-output-only freedom in the left kernel."""
from reduced import *
from pathlib import Path
import json
def prefix(k,source='seed/plans'):
    root=Path(source)
    record=(json.loads((root/'rejoin.json').read_text()) if (root/'rejoin.json').exists()
            else next(t for t in json.loads((root/'plan.json').read_text())['plans'] if t['k']==k))
    v=int(record['bank_parity'],16)
    cache=Narrow(v,Random(55))
    w=np.load(root/'factor.npz')['angle_words']
    targets=wordcols(w[:,k*5:k*5+5]^w[:,k*5-5:k*5])
    out,reach=basis(Cache(),targets)
    order=[i for g in record['groups'] for i in g['indices']]
    forms={q:cache.values[q] for q in range(11)}
    terms=[]
    for line in (root/f'angle_k_{k}.plan').read_text().splitlines():
        p=line.split()
        if p[0]!='s':continue
        i=int(p[1]);u=p.index('*');q=p.index('>') if '>' in p else len(p)
        def val(s):return reduce(xor,(forms[int(j)] for j in s),0)
        a,b=val(p[3:u]),val(p[u+1:q])
        if i>=46:forms[i]=a&b;continue
        def parts(a):
            y=(a>>1)&32767;h=sum(((a>>(16*i))&1)<<(i-1) for i in range(1,77))
            assert not (v&h).bit_count()%2
            return y,h
        y,g=parts(a);z,h=parts(b)
        mask=sum(1<<(j-11) for j in [i,*map(int,p[q+1:])])
        terms.append((y,z,h,g,mask))
    assert len(terms)==record['ccx']-79
    front=terms[:-record['groups'][-1]['products']]
    sl=record['groups'][-1]['indices']
    clean=[]
    for y,z,h,g,s in front:
        for i in sl:
            if (s>>out[i])&1:s^=reach[i]
        clean.append((y,z,h,g,s))
    return targets,cache,out,reach,clean,sl,v

def rowsolve(k,folder,count=50,seed=490):
    root=Path(folder);root.mkdir(exist_ok=True)
    targets,cache,out,reach,pool,sl,V=prefix(k)
    b=len(sl);assert b==5
    rho=[mixed(targets[out[i]])[:75] for i in sl]
    need=sum(((sum((((targets[out[i]]>>(16*h))^targets[out[i]])&1)<<(h-1) for h in range(1,77))&V).bit_count()%2)<<j for j,i in enumerate(sl))
    P=[rows_from(t)[:75] for t in pool]
    def mat(x):return sum(u<<(15*i) for i,u in enumerate(x))
    def unfold(m):return [(m>>(15*i))&32767 for i in range(75)]
    A=[mat(x) for x in P]
    rng=Random(seed+51*k)
    for it in range(count):
        zs=[rng.getrandbits(75) for j in range(7)]
        def syn(x):return sum(mul(z,x)<<(15*i) for i,z in enumerate(zs))
        M=[syn(x) for x in P]
        S=span(M);K=kernel(M)
        masks=[solve(S,syn(x)) for x in rho]
        if None in masks:continue
        masks=[m^mul(rng.getrandbits(len(K)),K) for m in masks]
        R=[unfold(mat(x)^mul(m,A)) for x,m in zip(rho,masks)]
        L=span(zs);extra=[v for v in perp([v for x in R[:-2] for v in hcol(x)],75) if add(L,v,0) is None]
        free=[unfold(mul(u,A)) for u in K]
        from ctypes import byref
        matrows=[sum(((col&z).bit_count()%2)<<j for j,z in enumerate(extra)) for x in R[-2:]+free for col in hcol(x)]
        fn=CDLL(str(Path('meet.so').resolve())).pairsearch
        u,v=c_int(0),c_int(0)
        if not fn((c_uint32*len(matrows))(*matrows),len(extra),len(K),2,byref(u),byref(v)):continue
        for j in [u.value+v.value*1024]:
            delta=[mul(a,K) for a in [u.value,v.value]]
            mm=masks[:-2]+[x^y for x,y in zip(masks[-2:],delta)]
            RR=R[:-2]+[unfold(mat(x)^mul(y,A)) for x,y in zip(R[-2:],delta)]
            rows=[sum(x[l]<<(15*i) for i,x in enumerate(RR)) for l in range(75)]
            rows.append(mul(V&HB,rows))
            null=perp(rows,75)
            if len(null)<9:continue
            raw=expand(rows,null[:9],15,b,rng)
            if raw is None:continue
            val=need
            for i,m in enumerate(mm):
                for h in bits(m):val^=((V&pool[h][2]&pool[h][3]).bit_count()%2)<<i
            cur,moves=switch([(y,z,h,g,s) for s,y,z,h,g in raw],null[:9],15,b,V,val,rng,500)
            if not cur:continue
            terms=pool.copy()
            for i,m in enumerate(mm):
                for h in bits(m):terms[h]=(*terms[h][:-1],terms[h][-1]^reach[sl[i]])
            F=[reach[i] for i in sl]
            for y,z,h,g,s in cur:terms.append((y,z,h,g,mul(s,F)))
            cost=cache.compile(targets,terms,root/f'angle_k_{k}.plan')
            record=dict(loader=k,seed=seed,trial=it,prefix=len(pool),extra_direction=j,rank=len(span(rows)),switch=moves,ccx=cost)
            print(record,flush=True)
            (root/f'row{k}.json').write_text(json.dumps(record,indent=2)+'\n')
            return
    print(k,'no result',flush=True)
if __name__=='__main__':rowsolve(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
