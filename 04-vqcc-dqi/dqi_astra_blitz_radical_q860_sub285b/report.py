# SPDX-License-Identifier: Apache-2.0
"""Aggregate immutable charge evidence and price structural counterfactuals."""
import collections,csv,hashlib,json,math,os,statistics
from pathlib import Path
w=Path(__file__).resolve().parent
os.chdir(w)
def read(x):return json.loads(Path(x).read_text())
def save(x,obj):Path(x).write_text(json.dumps(obj,indent=2))
def rows(x):
    with open(x,encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
p=read('wave3.json')
q=read('wave2.json')
charge=read('charged.json')
a={s['stage']:s['charged'] for s in charge['table']}
assert charge['digest']==p['sha256']
R=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
T=charge['total']
score=lambda n,t:T*0+R*n*n*t/1e9
cap=lambda n,c:c*1e9/(R*n*n)
base=score(889,T)
assert abs(base-310.8958300247844)<1e-8
pairs={}
by={}
for stage in ['extract','terminal','synthesis','converter']:
    pairs[stage]=dict(fwd=a[stage],rev=a[stage+'_return'],delta=a[stage+'_return']-a[stage])
data=[(a['extract']+a['terminal']+a['extract_return']+a['terminal_return'],122342),
      (a['synthesis']+a['synthesis_return'],67361),(a['converter']+a['converter_return'],82789),
      (a['chien'],44162.39)]
for i,(y,z) in enumerate(data):
    by['S'+str(i+1)]=dict(measured=y,reported=z,difference=y-z)
assert abs(sum(y for y,z in data)-T)<1e-8
asym=sum(v['delta'] for v in pairs.values())
gap=sum(y-z for y,z in (data[0],data[2]))
econ=[]
for n in [889,888,880,879,878,875,865,860,855,852,851,840]:
    econ.append(dict(Q=n,same_T_B=score(n,T),break_even_added_T=cap(n,base)-T,
                     delta_allowed_304_332=cap(n,304.332)-T,delta_allowed_290=cap(n,290)-T,
                     delta_allowed_285=cap(n,285)-T))
def histogram(tag):
    data=list(rows(tag+'_hist.csv'))
    return {str(q):{k:sum(int(d[k]) for d in data if int(d['width'])>q) for k in ('ops','static_T','guarded_T')} for q in (865,875,880,888)}
def check_runs(tag,meta):
    ends=0;charge=0
    for z in rows(tag+'_live.csv'):
        assert int(z['start'])==ends and int(z['stop'])>ends
        assert int(z['mask_q840_lsb'],16).bit_count()+840==int(z['width'])
        ends=int(z['stop']);charge+=int(z['static_T'])
    assert ends==meta['op_count'] and charge==meta['T']
    i=t=0;cut=None
    for row in rows(tag+'_gates.csv'):
        assert int(row['op'])>i
        i=int(row['op']);t+=1
        if row['opcode']=='48':assert row['guarded']=='1' or tag=='wave2'
    assert t==charge
check_runs('wave3',p);check_runs('wave2',q)
hists={x:histogram(x) for x in ('wave2','wave3')}
out=[]
for d in p['stages']:
    out.append(dict(stage=d['stage'],first=d['start'],end_exclusive=d['stop'],
                    emitter_peak=d['peak'],interval_peak=d['interval_peak'],static_T=d['static_T'],executed_T=a[d['stage']],
                    **{'T_gt_'+str(b):d['above'][str(b)]['static_T'] for b in (865,875,880,888)},
                    **{'T_touch_q'+str(b):sum(v for k,v in d['above'][str(b)]['operands'].items() if k.split('_')[0] in ('CCX','CCZ','CSWAP')) for b in (865,875,880)}))
with open('stage_cost.csv','w',newline='') as f:
    z=csv.DictWriter(f,fieldnames=list(out[0]));z.writeheader();z.writerows(out)
for tag,d in [('wave2',q),('wave3',p)]:
    x=collections.Counter()
    for r in rows(tag+'_gates.csv'):
        for b in (865,875,880):
            if max(int(r['q0']),int(r['q1']),int(r['q2']))>=b:x[int(r['stage']),b]+=1
    for i,stage in enumerate(d['stages']):
        for b in (865,875,880):
            assert x[i,b]==sum(v for k,v in stage['above'][str(b)]['operands'].items() if k.split('_')[0] in ('CCX','CCZ','CSWAP'))
g=list(rows('gauge.csv'))
assert len(g)==128 and all(int(v['difference_T'])==int(v['one_T'])-int(v['two_T']) for v in g)
gauge={k:statistics.mean(int(i[k]) for i in g) for k in ('one_T','two_T','difference_T')}
gauge.update(samples=len(g),max_observed_saving=max(int(i['difference_T']) for i in g))
# Upper bound Pr(any of 4096^d words cancels >=k random masks): union bound.
def bound(n,d,k):return d*12 + math.log2(math.comb(n,k))-12*k
for target in [40000,36000]:
    for free in [2,70]:
        size=4025+free;needed=size-target//11
        gauge[f'log2_upper_probability_{free}D_at_{target}']=bound(size,free,needed)
nwith=next(m for m in range(71,4095) if bound(4095,70,m)<-128)
m28=sum(z for y,z in data)
summary=dict(reference=dict(T=T,Q=889,default_B=base,default_R=R,
             local_sha=p['sha256'],total_ops=p['op_count'],gate_shot_balance=charge['shots']),
             thresholds=hists,returns=pairs,excess_return=asym,reported_groups=by,
             M28_mixed_ledger_sum=m28,M28_at_900_hypothetical_B=score(900,m28),
             M28_projected_not_measured_B=304.542759,M28_total_gap_to_projection=m28-cap(900,304.542759),
             economics=econ,first_zero_error_width_at_285=max(n for n in range(840,890) if score(n,T)<285),
             no_return_excess_B=score(889,T-asym),matching_reported_S1_and_S3_only_B=score(889,T-gap),
             only_36K_scan_B=score(889,T-a['chien']+36000),
             gauge=gauge,all_70_first_at_log2_minus128=nwith,
             naive_jet_forward_partial_T=(4415+1190)*99,
             jet_optimistic_with_free_power_transforms_T=1190*99)
save('results.json',summary)
print(json.dumps(summary['thresholds']))
print(json.dumps(gauge))
print('first at 2^-128',nwith,'mixed ledger gap',summary['M28_total_gap_to_projection'])
print('target Q max',summary['first_zero_error_width_at_285'])
print('hypothetical S1+S3',summary['matching_reported_S1_and_S3_only_B'],'scan only',summary['only_36K_scan_B'])