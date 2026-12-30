# SPDX-License-Identifier: Apache-2.0
"""Match every original index, check each witness and record the actual structural changes."""
from witnesses import *
from qualify import verify_deps
import archive36
from collections import Counter
import itertools
def readtsv(name):
    with (res/(name+'.tsv')).open()as f:
        for x in csv.DictReader(f,delimiter=' '):
            yield {k:(tuple(map(int,v.split(','))) if k=='indices' else int(v))for k,v in x.items()}
def sig(x):
    return tuple(x[k] for k in ('i','pid','rep','k','ab','d','before','seed','indices'))
def geometry(a):
    rows={}
    def red(v):
        while v:
            h=v.bit_length()
            if h not in rows:break
            v^=rows[h]
        return v
    def ins(v):
        v=red(v)
        if v:rows[v.bit_length()]=v
    for v in reference:ins(v)
    assert len(rows)==42
    vs=[prod(x,y) for x,y,w in a]
    outside=sum(int(red(v)!=0)for v in vs)
    for v in vs:ins(v)
    return len(rows)-42,outside
def prod(x,y):
    return sum(y<<(12*i)for i in range(12)if x>>i&1)
reference=[prod(x,y)for x,y,w in archive36.raw()[4]]
def rich(parents):
    hist=Counter();sigs=set()
    for a in parents:
        h=digest('mul12',a)
        if h in sigs:continue
        sigs.add(h)
        d,m=geometry(a);hist['count']+=1
        hist['outside']+=int(m>0);hist['d3_m8']+=int(d>=3 and m>=8)
        hist['max_d']=max(hist['max_d'],d);hist['max_m']=max(hist['max_m'],m)
    return dict(hist)
def sealold():
    n=0
    for s in (old/'PROOFS.sha256').read_text(encoding='utf-8-sig').splitlines():
        if not s.strip():continue
        digest_,f=s.split(None,1);p=(old/f).resolve(strict=True)
        assert p.is_relative_to(old) and p.suffix.lower()!='.kmb'
        assert sha(p)==digest_,f
        n+=1
    return n
def collect(key,tag):
    a0='oldB'if key=='38100'else 'oldA'
    ps=read(key)
    report={};order=[a0,'sameB','pickB']
    seen=set();missing=[]
    for mode in order:
        name=mode+'_'+key
        extra=tag+name;inc=mode!=a0
        patch={x['i']:x for x in readtsv(extra)} if inc else {}
        patchwin={};origwin={}
        st=Counter();typc=collections.defaultdict(Counter)
        cases=set();updates=set();allchanges=set();atbase=set();mulbase=[]
        for src,win in [(name,origwin)]+([(extra,patchwin)]if inc else []):
            for t,i,j,idx,prev,out,nex in witnesses(src,ps):
                assert i not in win
                d,z,r=dimensions[t]
                win[i]=(j,tuple(idx),len(out))
                assert values(t,prev)==values(t,out) and values(t,nex)==refbits[t]
                if src==extra:
                    assert gates(t,out,values(t,prev))==(d*2+z,len(out))
                    assert gates(t,nex,refbits[t])==(d*2+z,len(nex))
                    st['new_gate_checks']+=d*d*z
                h=digest(t,nex);allchanges.add(h)
                if len(nex)==r:
                    atbase.add(h)
                    if t=='mul12':mulbase.append(nex)
                if len(nex)<r:raise ValueError(('record',t,i,len(nex)))
        paired=readtsv(a0+'_'+key)
        for i,x in enumerate(readtsv(name)):
            ref=next(paired)
            assert i==x['i']==ref['i']
            assert all(x[e]==ref[e]for e in ('pid','k','rep','before','seed'))
            if mode=='sameB':assert sig(x)==sig(ref)
            if mode==a0:
                assert x['seed'] not in seen;seen.add(x['seed'])
            t,parent=ps[x['pid']];k=x['k'];idx=x['indices']
            assert len(idx)==len(set(idx))==k and all(0<=j<len(parent)for j in idx)
            assert len(parent)==x['before']
            v=x['result']
            if inc and v==-1:
                a=patch.pop(i)
                assert a['pid']==x['pid']and a['k']==k
                v=a['result']
                st['second_ns']+=a['elapsed_ns'];st['route_'+str(10*a['proj']+a['route'])]+=1
                win=patchwin
            else:win=origwin
            if v>=0:assert win.pop(i)==(x['pid'],idx,v)
            wide=x['ab']>13;at=len(parent)==dimensions[t][2]
            status='yes'if v>=0 else 'no'if v==-2 else 'unknown'
            for c in (st,typc[t]):
                c['count']+=1;c[status]+=1
                if wide:c['wide']+=1;c['wide_'+status]+=1
                if at:c['at_base']+=1;c['base_'+status]+=1
                if v>=0:
                    c['terms']+=k-v
                    c['restored']+=int(len(parent)+v-k==dimensions[t][2])
            if v==-1:missing.append((name,i,t,len(parent),k,idx))
            if mode=='sameB':
                if ref['result']>=0:
                    assert v>=0;st['retained']+=1
                elif v>=0:
                    assert ref['result']!=-2
                    st['extra']+=1;cases.add(x['pid'])
                    if wide:st['extra_wide']+=1;updates.add(x['pid'])
            st['selection_ns']+=x['selector_ns'];st['first_ns']+=x['elapsed_ns']
        assert next(paired,None)is None and not patch and not origwin and not patchwin
        st['new_parent_ids']=len(cases);st['new_wide_parent_ids']=len(updates)
        st['unique_outputs']=len(allchanges);st['unique_at_base']=len(atbase)
        report[mode]=dict(totals=dict(st),targets={t:dict(v)for t,v in typc.items()},geom42=rich(mulbase))
        print(key,mode,dict(st),report[mode]['geom42'],flush=True)
    return report,missing,seen
def main():
    tag=sys.argv[1]
    seals=verify_deps()
    assert seals==json.loads((res/'rescue_build.json').read_bytes())['front']
    assert sha(res/'chosen.json')==json.loads((res/'weighted.json').read_bytes())['chosen']
    a,u,s=collect('38100',tag);b,v,t=collect('38601',tag);assert not s&t
    pilot={};M={}
    for mode in (0,3):
        data=Counter();xx=[];bytype={}
        for typ in ('wr12','mul12','mul24'):
            path=res/'pilot'/f'{typ}_{mode}'
            j=json.loads((path/'closed.json').read_bytes())
            assert j['best']==j['base']==dimensions[typ][2] and not j['bad']
            assert j['accepted_sha']==sha(path/'accepted.dat')
            for z in ('local','universal','shorter','lift_shorter','accepted','restored','accepted_base','base_seen','capped','excluded','skipped','trials'):data[z]+=j[z]
            bytype[typ]=j
            if typ=='mul12':
                for line in (path/'accepted.dat').read_text().splitlines():
                    t0,n,*vals=line.split()
                    if int(n)==42:xx.append(terms(vals))
        pilot[mode]=dict(total=data,geom42=rich(xx),targets=bytype)
        print('pilot',mode,data,pilot[mode]['geom42'])
    doc=dict(prefix=tag,panels={'38100':a,'38601':b},unresolved=u+v,pilot=pilot,ref37_files=sealold())
    print('open',len(u+v),'R37',doc['ref37_files'])
    save(res/(tag+'aggregate.json'),doc)
if __name__=='__main__':main()
