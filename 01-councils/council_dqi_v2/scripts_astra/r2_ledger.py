"""Build a disjoint service ledger by event from the released dependency sequence.
Attach the three paired guard counts in archived execution order. Chien is residual.
"""
import release as rel
from r2_base import *
import numpy as np
from bisect import bisect_left
from collections import Counter,defaultdict
FAM={'gf24_inverse_deferred_169':'Wide reciprocals','gf24_inverse_closed_231':'Wide reciprocals',
     'old_double':'Double recurrence','hoist_block':'Cubic interpolation','hoist_block5':'Cubic interpolation',
     'carry_rebuild':'First carry','carry2':'Second carry','prev_flag':'Previous flag recovery',
     'erase_zero_flag':'Zero test or erasure','zero':'Zero test or erasure','update':'Chart exit',
     'single':'Single recurrence','divide_two_fused_chart16':'Final pivot with chart',
     'inverse_closed':'Narrow second reciprocals','inverse_deferred':'Narrow second reciprocals',
     'stream':'Carry quotient phases','emit_prefix':'Carry products including next inputs'}
s3={'source_return':'Return of source ratios','source_reentry':'Reentry of second ratio',
    'multi_div':'Lower three divisions and restore','restore':'Lower three divisions and restore',
    'restore_divide':'Upper payload restoration with first ratio',
    'restore_divide_fused0':'Upper payload restoration with first ratio',
    'source_to_payloads':'Upper payload division and ratio return',
    'divide_deferred':'First ratio','xform_gf16':'Scalar polynomial transforms',
    'xform3_polarized':'Three-row polarized transforms','cross':'Cross interpolation',
    'centre_outer154':'Central recurrence','single':'Final single return',
    'product':'Cell zero in walk','xor_product':'Cell zero in walk'}
symmetric={'Carry products including next inputs','Cubic interpolation','Double recurrence','Single recurrence','Swap',
           'Cross interpolation','Outer polynomial border','Scalar polynomial transforms',
           'Three-row polarized transforms','Point products'}
def t_positions():
    pos=np.empty(327469,dtype=np.int32);cond=np.empty(len(pos),dtype=np.bool_)
    kind=np.empty(len(pos),dtype=np.uint8)
    base=j=d=0
    for part in rel.released():
        v=np.frombuffer(part,dtype=np.uint32)
        h=v>>20
        ids=np.flatnonzero(h<3072)
        D=np.cumsum((h==rel.BEGIN).astype(np.int32)-(h==rel.END).astype(np.int32),dtype=np.int32)
        cond[j:j+len(ids)]=(D[ids]+d)>0;kind[j:j+len(ids)]=v[ids]>>30
        pos[j:j+len(ids)]=ids+base
        j+=len(ids);base+=len(v)
        if len(v):d+=int(D[-1])
        del v,h,D
        check()
    assert d==0 and base==37850547 and j==327469
    return pos,cond,kind
def costs(pos,cond,kind):
    bills=np.full((3,len(pos)),N,dtype=np.int32)
    with archive(EVID) as e:
        official=[json.loads(e.read(f'release/draws/official-{i}.json')) for i in range(3)]
        draw=list(csv.DictReader(io.StringIO(e.read('release/draws/official_stages.csv').decode())))
        for h in range(3):
            sets=defaultdict(list)
            for row in csv.reader(io.StringIO(e.read(f'release/detail/guard-{h}.csv').decode())):
                si,k0,count=map(int,row);sets[si].append((k0,count))
            for ix,(st,l,r,t,u,_) in enumerate(rel.release_stages()):
                assert np.searchsorted(pos,l)==t and np.searchsorted(pos,r)==u
                if st=='chien':continue
                idx=np.flatnonzero(cond[t:u])+t
                assert len(idx)==len(sets[ix]),(st,len(idx),len(sets[ix]))
                for i,(tag,c) in zip(idx,sets[ix]):
                    assert int(kind[i])==tag-8,(tag,kind[i])
                    bills[h,i]=c
                assert int(bills[h,t:u].sum())==round(float(draw[ix][f'official-{h}'])*N)
            i=next(i for i,row in enumerate(draw) if row['stage']=='chien')
            scan=round(float(draw[i][f'official-{h}'])*N)
            assert int(bills[h].sum())-44031*N+scan==round(official[h]['toffoli_count']*N)
    return bills
def ledger():
    pos,cond,kind=t_positions()
    print('clock reconstructed',check())
    bills=costs(pos,cond,kind)
    print('guard counts matched',check())
    calls={}
    for i,par,file,fn,line,l,r,tl,tr,en,stage in rel.getcalls():
        if stage in ('chien','registers','mask_restore','mask_projection','geometry'):continue
        L=rel.remap(l);H=rel.remap(r)
        if L is None or H is None:continue
        u,v=(int(x) for x in np.searchsorted(pos,[L,H]))
        if v>u:calls[i]=(par,file,fn,u,v,stage,en)
    for k,j in enumerate(readjson(R1/'rebindings.json')['jets']):
        u,v=np.searchsorted(pos,[rel.remap(j['begin']),rel.remap(j['end'])])
        calls[1000000+k]=(0,'jet_macros.py','joint' if k else 'border',int(u),int(v),'converter' if k else 'terminal',865)
    # Choose the high-level caller before its nested products. Split out only
    # children that the release actually assigns to a different accounting group.
    data=[];occ=defaultdict(int)
    stages={st:(a,b) for st,l,r,a,b,_ in rel.release_stages()}
    for st,(l,r) in stages.items():
        if st=='chien' or r==l:continue
        owners=[None]*(r-l)
        def setspan(a,b,group,op,ix,level=''):
            assert l<=a<b<=r,(st,a,b,group)
            owners[a-l:b-l]=[(group,op,ix,level)]*(b-a)
        if st.startswith('extract'):
            setspan(l,r,'Swap','stage swap',0)
            for i,(p,file,fn,a,b,s,en) in sorted(calls.items(),reverse=True):
                if s!=st:continue
                par=calls[p][2] if p in calls else ''
                if fn in ('gauge_prefix','gauge_return'):setspan(a,b,'Gauge',fn,i)
                if fn in FAM and par in ('prefix','closing'):
                    setspan(a,b,FAM[fn],fn,i)
                if fn=='restore' and st=='extract_return':setspan(a,b,'Final pivot with chart',fn,i)
                if file=='carry_flip.py' and fn in ('forward','reverse'):
                    setspan(a,b,'Carry products including next inputs',fn,i)
                    for x,(pid,g,h,ca,cb,cs,ce) in calls.items():
                        if cs==st and ca>=a and cb<=b:
                            if h=='inverse_deferred' and pid==i:setspan(ca,cb,'Carry pivot inverses',h,x)
                            if h=='stream':setspan(ca,cb,'Carry quotient phases',h,x)
        elif st.startswith('terminal'):
            setspan(l,r,'Terminal','terminal residual',0)
            for i,(p,file,fn,a,b,s,en) in sorted(calls.items(),reverse=True):
                if s!=st:continue
                if fn in ('deferred_scale','compact_inverse_twelve_61','zero_xor','head_ripple',
                          'divide_opt_retained','dependent_opt_w3','pa_forward','pa_reverse',
                          'erase_zero_flag','prev_flag','border','gauge_return','_quot') or file=='multi_qphase.py' and fn=='emit' or file=='terminal_guard.py' and fn=='apply':
                    setspan(a,b,'Terminal',fn,i)
        elif st.startswith('synthesis'):
            setspan(l,r,'Point products','point products',0)
            for i,(p,file,fn,a,b,s,en) in sorted(calls.items()):
                if s!=st:continue
                if file=='fused_crt_synthesis.py' and fn in ('emit_prefix','emit_closing'):
                    slot=(34-(b-a-84)//42) if fn=='emit_prefix' else (34-(b-a-338)//42)
                    if fn=='emit_prefix':
                        setspan(a,b-84,'Point products','point products',i,slot)
                        setspan(b-84,b,'Synthesis head','two extra evaluations',i,slot)
                    else:
                        setspan(a+338,b,'Point products','point products',i,slot)
                        setspan(a,a+338,'Synthesis head','npclose',i,slot)
        elif st.startswith('converter'):
            setspan(l,r,'Outer polynomial border','border',0)
            for i,(p,file,fn,a,b,s,en) in sorted(calls.items()):
                if s!=st:continue
                parent=calls[p][2] if p in calls else ''
                if parent=='finish_map' and fn in ('scalar','mul_keep'):setspan(a,b,'Outer scalar operations',fn,i)
                if parent=='fwalk_unified' and fn in s3:
                    depth=-1;cur=p
                    while cur in calls and calls[cur][2]=='fwalk_unified':
                        depth+=1;cur=calls[cur][0]
                    setspan(a,b,s3[fn],fn,i,depth)
                if parent=='final_cells_fused0' or fn=='joint' and i>=1000000:
                    setspan(a,b,'Hermite cells and top traces',fn,i)
        else:raise ValueError(st)
        start=l
        for key,seq in itertools.groupby(owners):
            length=sum(1 for _ in seq);end=start+length;group,fn,i,level=key
            num=[int(x) for x in bills[:,start:end].sum(axis=1)]
            data.append(dict(stage=st,group=group,event=fn,id=i,level=level,begin_T=start,end_T=end,
                    type='lift' if group in symmetric else 'service',static_T=length,guarded=int(cond[start:end].sum()),
                    default=num[0],A=num[1],B=num[2],mean_T=sum(num)/(3*N)))
            start=end
        assert start==r
    lookup=defaultdict(Counter)
    for r in data:lookup[r['stage']][r['group']]+=r['static_T']
    for st,x in lookup.items():print(st,x)
    with archive(EVID) as z:
        for st in ('extract','converter'):
            for row in csv.DictReader(io.StringIO(z.read('release/detail/'+st+'-asymmetry.csv').decode())):
                f=row['family']
                for s,c in ((st,'forward_static'),(st+'_return','return_static')):
                    assert lookup[s][f]==int(row[c]),(s,f,lookup[s][f],row[c])
        for r in csv.DictReader(io.StringIO(z.read('release/accounting/synthesis_slots.csv').decode())):
            for st,k in (('synthesis','forward'),('synthesis_return','return_total')):
                assert sum(x['static_T']for x in data if x['stage']==st and x['level']==int(r['return_slot']))==int(r[k])
    savecsv('events.csv',data)
    # Nested services for costing substitutions, do not add these to the parent ledger.
    nested=[]
    for i,(p,file,fn,a,b,s,en) in sorted(calls.items()):
        if fn in ('stream','_body','narrow19','source_return','source_reentry','reverse_pair','reverse_pair_fused0',
                  'old_double','phase','restore','multi_div','_adjoint_consume','_inverse_norm','_consume_halves',
                  'inverse_closed','inverse_deferred','fresh17','reduced17','inverse12','inverse_twelve_deferred',
                  'gf24_inverse_deferred_169','gf24_inverse_closed_231','phase_inverse_six','phase_inverse_twelve_polynomial',
                  'outer2x2_gf12_154','top_trace','cross','source_to_payloads','restore_divide','scalar','centre_outer154',
                  'emit_prefix','deferred_scale','compact_inverse_twelve_61','phase_inverse_trace_twelve','deferred','zero24'):
            nums=[int(x) for x in bills[:,a:b].sum(axis=1)]
            nested.append(dict(stage=s,id=i,parent=p,file=file,fn=fn,entry=en,begin_T=a,end_T=b,static_T=b-a,guarded=int(cond[a:b].sum()),
                default=nums[0],A=nums[1],B=nums[2],mean_T=sum(nums)/(3*N)))
    savecsv('nested.csv',nested)
    inv=[x for x in nested if x['fn']=='narrow19']
    wide=readcsv(S53/'wide.csv')
    assert len(inv)==len(wide)==185
    for rec,h in zip(sorted(inv,key=lambda x:x['begin_T']),wide):
        a,b=int(h['t0']),int(h['t1'])+1
        assert a<=rec['begin_T']<rec['end_T']<=b and int(h['inv_L'])==rec['entry'] and b-a==int(h['original_T'])
        h.update(child_id=rec['id'],charged_T=float(bills[:,a:b].sum()/(3*N)))
    savecsv('placements.csv',wide)
    tot=defaultdict(lambda:[0,0])
    for r in data:
        for k in (r['type'],r['stage']+'/'+r['type'],r['stage']+'/'+r['group']):
            tot[k][0]+=r['static_T'];tot[k][1]+=r['default']+r['A']+r['B']
    summary={k:dict(static=v[0],mean=v[1]/(3*N)) for k,v in tot.items()}
    for k,row in summary.items():
        if '/' not in k or k.endswith('service'):print(k,row)
    assert summary['lift']['static']==195344 and summary['service']['static']==88094
    assert len([r for r in nested if r['fn']=='_body'])==33
    assert len([r for r in nested if r['fn']=='stream'])==32
    dump('ledger.json',summary)
if __name__=='__main__':ledger()
