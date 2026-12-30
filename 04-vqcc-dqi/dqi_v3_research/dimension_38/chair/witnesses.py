# SPDX-License-Identifier: Apache-2.0
"""Independent evaluation on all basis pairs and an isolated #76 additive gate check."""
from helpers import *
from unknowns import terms,read
import csv,collections,struct
sys.path.insert(0,str(old/'chair'))
import bit_proof as bp
dimensions={'mul12':(12,12,42),'wr12':(12,24,62),'mul24':(24,24,99),'lift':(24,60,166)}
def digest(t,a):
    h=hashlib.sha256(t.encode())
    for z in sorted(a):h.update(struct.pack('<QQQ',*z))
    return h.digest()
def values(t,a):
    d,z,_=dimensions[t];out=[0]*z
    for u,v,w in a:
        assert 0<u<1<<d and 0<v<1<<d and 0<w<1<<z
        f=0
        while u:
            f|=v<<((u&-u).bit_length()-1)*d;u&=u-1
        while w:
            out[(w&-w).bit_length()-1]^=f;w&=w-1
    return out
def cols(t):
    d,z,_=dimensions[t]
    fn=(lambda x,y:bp.canonical(x,y)) if t=='lift' else (lambda x,y:bp.ref.oracle(t,x,y))
    return [fn(1<<i,1<<j)for i in range(d)for j in range(d)]
refs={t:cols(t)for t in dimensions}
refbits={t:[sum(((w>>q)&1)<<i for i,w in enumerate(target))for q in range(dimensions[t][1])]for t,target in refs.items()}
def gates(t,a,planes):
    d,z,_=dimensions[t]
    dirty=[bp.rng.getrandbits(d*d) for _ in range(z)]
    X=list(range(d));Y=list(range(d,2*d));Z=list(range(2*d,2*d+z))
    v=bp.controls(d)+dirty
    b=bp.B(v.copy());bp.emit(b,X,Y,Z,a)
    assert b.line[:2*d]==v[:2*d] and b.t==len(a)
    assert all((b.line[i]^dirty[q])==planes[q]for q,i in enumerate(Z))
    bp.emit(b,X,Y,Z,a[::-1])
    assert b.line==v and b.t==len(a)*2
    return len(v),b.t//2
def witnesses(name,ps):
    with (res/(name+'.wins')).open()as f:
        for l in f:
            i,j,k,n,*a=map(int,l.split());idx=a[:k];out=terms(a[k:])
            assert len(a)==k+n*3 and len(idx)==len(set(idx))==k
            t,parent=ps[j];assert all(0<=v<len(parent) for v in idx)
            prev=[parent[v]for v in idx]
            nex=[z for m,z in enumerate(parent)if m not in idx]+out
            yield t,i,j,idx,prev,out,nex
def main():
    report={};verified=set();chosen={};seen=set();phases=collections.Counter()
    names=sys.argv[1:]
    for key in ('38100','38601'):
        ps=read(key);count0=0
        for t,a in ps:
            h=digest(t,a)
            if key=='38601':assert h not in seen
            if h not in seen:
                assert values(t,a)==refbits[t];count0+=1;seen.add(h)
        report[key]=dict(parents=len(ps),unique_new=count0)
        for prefix in names:
            name=prefix+'_'+key
            if not (res/(name+'.wins')).is_file():continue
            pp=set();ww=set();after=set();atbase=set()
            st=collections.Counter()
            for t,i,j,idx,prev,out,nex in witnesses(name,ps):
                st['count']+=1
                d,z,r=dimensions[t]
                planes=values(t,prev)
                assert planes==values(t,out) and values(t,nex)==refbits[t]
                assert len(nex)<len(ps[j][1]) and len(nex)>=r
                gates(t,out,planes)
                phases[t]+=d*d*z
                pp.add(j)
                delta=collections.Counter(prev);delta.subtract(out)
                support=(tuple(sorted((+delta).elements())),tuple(sorted((-delta).elements())))
                ww.add((t,support));h=digest(t,nex);after.add(h)
                if h not in verified:
                    assert gates(t,nex,refbits[t])==(2*d+z,len(nex))
                    verified.add(h)
                if len(nex)==r:
                    atbase.add(h);st['restored']+=1
                    if t not in chosen and prefix.startswith('same'):chosen[t]=dict(name=name,case=i,pid=j,scheme=nex)
            report[key][prefix]=dict(st,distinct_parents=len(pp),unique_rewrites=len(ww),distinct_outputs=len(after),unique_at_base=len(atbase))
            print(name,report[key][prefix],flush=True)
        del ps
    pilot={}
    for dest in sorted((res/'pilot').glob('*/closed.json')):
        final=json.loads(dest.read_bytes());p=dest.parent/'accepted.dat'
        assert sha(p)==final['accepted_sha']
        nc=0
        for l in p.read_text().splitlines():
            t,n,*v=l.split();a=terms(v);d,z,r=dimensions[t]
            assert len(a)==int(n)>=r
            assert values(t,a)==refbits[t]
            assert gates(t,a,refbits[t])==(2*d+z,len(a))
            nc+=1
        assert nc==final['accepted']
        pilot[dest.parent.name]=nc
    assert len(chosen)==3
    save(res/'chosen.json',chosen)
    doc=dict(VERIFIED=report,unique_parents=len(seen),unique_shortened_parents=len(verified),pilot=pilot,
        mask_basis_check_per_witness_by_target=phases,encoder=bp.digest,local_widths={t:2*d+z for t,(d,z,r)in dimensions.items()},
        note='Lift dimensions are virtual. Gates use restored dirty targets, reversed term order and exact independent output sign exponents. No internal HMR, no score or integrated circuit.')
    print('VERIFIED',len(seen),len(verified),phases,pilot)
    save(res/'witnesses.json',doc)
if __name__=='__main__':main()
