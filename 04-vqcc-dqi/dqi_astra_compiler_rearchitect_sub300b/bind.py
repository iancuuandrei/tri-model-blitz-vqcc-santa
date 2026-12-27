# SPDX-License-Identifier: Apache-2.0
"""Align raw call sites with released T ordinals. No builder is loaded."""
from pathlib import Path
from array import array
import bisect,csv,collections,itertools,json
from collections import Counter
p=Path('evidence/release/stack')
def read(name):return json.loads((p/(name+'.json')).read_text())
def dump(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def runs(seq,fn):
    j=0
    for v,it in itertools.groupby(seq,fn):
        i=j;j+=sum(1 for _ in it)
        yield v,i,j
def main():
    c=read('calls');o=read('path_order')
    assert len(o)==327814 and Counter(o)=={i:r['static_T'] for i,r in enumerate(c)}
    raw=[r['path'] for r in c]
    ops=array('i');lt=array('i');wx=array('i');dup=[]
    with open('gates.csv') as f:
        for i,r in enumerate(csv.DictReader(f)):
            assert i==int(r['ordinal']);ops.append(int(r['op']));lt.append(int(r['L']));wx.append(int(r['witness_L']))
            if int(r['prev_global'])>=0 or int(r['prev_stage'])>=0:
                u,v=int(r['prev_stage']),int(r['prev_global'])
                assert u==v or u==-1
                s=r['stage']
                family='legacy915' if s in ('converter_return','synthesis_return','terminal_return') else 'cross' if u<0 else 'extract'
                dup.append(dict(id=1000+len(dup),kind=family,stage=s,t0=v,t1=i,op0=ops[v],op1=ops[i],L0=lt[v],C0=889-lt[v],L1=lt[i],C1=889-lt[i],w0=wx[v],w1=wx[i]))
    assert len(ops)==327469 and sum(r['kind']=='legacy915' for r in dup)==915
    dump('repeats.csv',dup)
    start={};end={};k=0
    for s in read('local/cached.resources')['stages']:
        start[s['stage']]=k;k+=s['static_T'];end[s['stage']]=k
        assert bisect.bisect_left(ops,s['stop'])==k
    # Each retained product changes one CCX to a CX at last+2 (after the first edit).
    removed=[]
    for i,r in enumerate(read('../cache11/certified')):
        last=r['last']+4*i+2
        k=bisect.bisect_left(ops,last)
        assert ops[k-1]<last<ops[k]
        removed.append(k)
    edit=read('jet-interfaces');jets=[];delta=8
    for a,z,key in read('jet')['bindings']:
        before,after=edit[key].values()
        assert z-a==before['ops']
        l=bisect.bisect_left(ops,a+delta);u=bisect.bisect_left(ops,a+delta+after['ops'])
        assert u-l==after['T']
        jets.append((l,u,before['T']))
        delta+=after['ops']-before['ops']
    print('postpass holes',removed,jets)
    positions=array('i',[-1])*len(o)
    for s,i,j in runs(o,lambda k:c[k]['stage']):
        a,b=start[s],end[s]
        if s=='terminal_return':continue
        mapping=list(range(a,b))
        for l,h,n in sorted([q for q in jets if a<=q[0]<b],reverse=True):
            mapping[l-a:h-a]=[-1]*n
        for k in sorted([q for q in removed if a<=q<b],reverse=True):mapping.insert(k-a,-1)
        assert j-i==len(mapping),(s,j-i,len(mapping))
        positions[i:j]=array('i',mapping)
    regions=[]; labels={}
    for token,name in [('/inverse_deferred >','gf24'),('quotient_phase84_mask_guard.py:','closed'),('phase6.py:','phase'),('/stream','stream'),('npclose.py','npclose'),('reverse_pair','reverse_pair'),('/inverse_twelve_deferred >','inv12')]:
        for ok,i,j in runs(o,lambda k:token in raw[k]):
            if not ok:continue
            if name=='closed':j-=76
            for k in range(i,j):
                if '/narrow19 >' in raw[o[k]]:labels.setdefault(k,(name if name!='closed' else 'gf24',i,j))
    for ok,i,j in runs(o,lambda k:'/narrow19 >' in raw[k]):
        if not ok:continue
        assert j-i==19
        name,a,b=labels[i]
        assert a<=i<j<=b and b-a in {'gf24':[189,190],'npclose':[338],'phase':[76],'stream':[218],'reverse_pair':[739],'inv12':[64]}[name]
        assert positions[b-1]-positions[a]==b-a-1 and min(positions[a:b])>=0
        extra={'gf24':12,'npclose':12,'phase':5,'stream':12,'reverse_pair':12,'inv12':10}[name]
        regions.append(dict(id=len(regions),kind=name,stage=c[o[i]]['stage'],raw_begin=a,raw_end=b,t0=positions[a],t1=positions[b-1],op0=ops[positions[a]],op1=ops[positions[b-1]],inv_first=ops[positions[i]],inv_last=ops[positions[j-1]],original_T=b-a,old_L=lt[positions[a]],inv_L=lt[positions[i]],inv_C=889-lt[positions[i]],inv_witness_L=wx[positions[i]],nominal_extra=extra))
    assert len(regions)==185
    print(Counter((r['kind'],r['old_L'],r['inv_L'],r['inv_witness_L'])for r in regions))
    dump('sites.csv',regions)
    print(Counter((r['kind'],r['C0'],r['C1']) for r in dup).most_common(20))
    with open('ranges.txt','w') as f:
        for r in regions+dup:print(r['id'],r['op0'],r['op1'],file=f)
        for r in regions:print(200+r['id'],r['inv_first'],r['inv_last'],file=f)
    # The complete T-order IR retains source indices for the raw call graph.
    calls=[]
    for k,i,j in runs(o,lambda x:x):
        s=c[k]['stage'];path=raw[k];n=j-i
        if not path.endswith('field_tensor.py:159/accumulate_product'):continue
        caller=path.split(' > ')[-3]
        if 'aligned_native' in caller:parts=[('paired62',62)]*2+[('K12',42)]
        elif 'rank_one_endpoint' in caller:parts=[('K12',42)]*2
        elif '_joint_half_jb186' in caller:parts=[('paired62',62)]*3
        elif 'modular_quadratic_direct' in caller:parts=[('L24',99)]
        elif ('tower_inverse' in caller or 'fused_crt_synthesis' in caller) and n%42==0:parts=[('K12',42)]
        else:continue
        while i<j:
            for name,size in parts:
                ii=i+size
                assert ii<=j
                z=positions[i:ii]
                calls.append(dict(id=len(calls),stage=s,kind=name,path_id=k,caller=caller,raw_lo=i,raw_hi=ii,t0=z[0],t1=z[-1],direct=int(min(z)>=0 and z[-1]-z[0]==size-1)))
                i=ii
    print('blocks',Counter(r['kind'] for r in calls),Counter((r['kind'],r['stage']) for r in calls if not r['direct']))
    assert Counter(r['kind'] for r in calls)==dict(K12=3373,L24=516,paired62=798)
    dump('callmap.csv',calls)
    with open('paths.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['path_id','stage','raw_start','raw_stop','release_first','release_last','path'])
        for k,i,j in runs(o,lambda x:x):w.writerow([k,c[k]['stage'],i,j,positions[i],positions[j-1],raw[k]])
if __name__=='__main__':main()

