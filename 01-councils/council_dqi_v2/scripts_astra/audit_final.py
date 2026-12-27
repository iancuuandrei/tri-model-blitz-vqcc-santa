"""Independent consistency check for the saved ledgers. Rebuilds the concise tables."""
from common import *
import csv, gzip, math, collections, ast
from contract import score
def load(n):return json.loads((OUT/n).read_text(encoding='utf8'))
def csv_data(n):
    with (OUT/n).open(newline='',encoding='utf8') as f:yield from csv.DictReader(f)
def tsv(n):
    method=gzip.open if n.endswith('gz') else open
    with method(OUT/n,'rt',encoding='utf8') as f:yield from csv.DictReader(f,delimiter='\t')
def parse(s):
    v=0
    for part in s.split(','):
        if part=='-':continue
        a,*b=map(int,part.split('-'));b=b[0] if b else a
        v|=((1<<(b-a+1))-1)<<a
    return v
def main():
    for path in pins:assert sha(path)==pins[path]
    for name in BASE.glob('*.py'):ast.parse(name.read_text(encoding='utf8'))
    with archive(EVID) as e:
        before=json.loads(e.read('release/stack/full.resources.json'))
        after=json.loads(e.read('release/dqi.resources.json'))
        final=json.loads(e.read('release/draws/results.json'))
        meta=json.loads(e.read('release/stack/lowering.json'))
    assert meta['sha256']==after['sha256']==final['sha256']
    info=load('replay.json')
    assert before['static_T']==info['raw_T']
    state=load('liveness.json')
    raw=load('formal.json');post=load('release/formal.json')
    step=load('rebindings.json')
    assert step['retain']==meta['retain'] and step['merge']==meta['census']
    assert len(step['jets'])==8 and sum(j['before']-j['after'] for j in step['jets'])==315
    assert len(step['cache11'])==5
    output=[]
    names={}
    for t,x in zip(before['stages'],after['stages'],strict=True):
        s=x['stage']
        names[s]=x
        assert t['stage']==s and t['peak']==x['peak']==state[s]['peak_allocated']
        for d,r in [(t,raw[s]),(x,post[s])]:
            for op in ('CCX','CCZ','CSWAP','hmr'):assert d.get(op,0)==r.get(op,0)
            assert d['conditional_T']==r.get('guarded',0)
            assert d['static_T']==sum(r.get(k,0) for k in ('CCX','CCZ','CSWAP'))
        output.append([s,t['static_T'],x['static_T'],x['conditional_T'],x['hmr'],x['ops'],
                       final['official']['stage_means'][s],state[s]['peak_interval'],state[s]['with889T'],
                       raw[s].get('duplicates',0),post[s].get('duplicates',0),post[s].get('cross',0)])
    assert sum(x[5] for x in output)==67835041 and sum(x[2] for x in output)==327469
    with (OUT/'stages.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow('stage raw release guarded hmr ops official_T raw_interval_peak raw_T_at_889 raw_duplicates release_duplicates incoming_duplicates'.split())
        wr.writerows(output)
    a=load('release/flow.json')
    assert not a['phase']['candidates'] and not a['affine'] and sum(a['phase']['raw'].values())==320629
    assert load('flow.json')['capacity']['ceilings']['0']['maximum']==27
    assert not load('release/certificate.json')['fixed']
    for prefix,n in (('',1452),('release/',1422)):
        rows=list(csv_data(prefix+'certified.csv'))
        assert len(rows)==n and all(int(x['exact'])==1 for x in rows)
        assert sum(x['stage']!=x['first_stage'] for x in rows)==161
        a=load(prefix+'adjacent.json')['total']
        assert not a['cross_quadratic_dependencies'] and not a['duplicate_product']
    del rows
    group=collections.Counter()
    docs=load('release/skipped_calls.json')
    q=(1<<840)-1
    rids=set()
    for r in tsv('release/calls.tsv.gz'):
        i=int(r['id'])
        assert i not in rids
        rids.add(i)
        used=int(r['touched_hex'],16)
        st=r['stage']
        if st!='registers':assert parse(r['unused_S_ranges'])==q&~used
        assert parse(r['unused_stage_state_ranges'])==parse(state[st]['state_at_entry'])&~used
        if i>=2000000:assert int(r['charged_static'])==names[st]['static_T']
    assert len(rids)==docs['interval_count']
    original=set()
    for r in tsv('calls.tsv'):
        original.add(int(r['id']))
        if r['function']=='narrow19':
            group[r['stage'],int(r['allocated'])]+=1
    assert original-set(docs['inside_replaced_macros_or_deleted'])=={i for i in rids if i<1000000}
    assert sum(group.values())==185
    paired=load('release/adjacent.json')
    n=collections.Counter(int(r['rank']) for r in tsv('release/blocks.tsv'))
    assert sum(n.values())==3875 and n[166]*2+n[186]*3==798
    assert paired['total']['adjacencies']==3619 and paired['paired62']['edges']==1168
    c=load('contract.json')
    base=c['mean_T']
    stt=final['official']['stage_means']
    root=c['score_B']
    assert abs(root-final['official']['mean_cost']*1e-9)<1e-9
    sim=load('chien.json')['simulation'];delta=sim['means'][0]-sim['means'][1]
    proposed={n:score(889,base-d) for n,d in [('shorten',delta),('shorten_and_ripple',delta+4.5),
        ('plus_542',delta+4.5+542),('plus_601',delta+4.5+601),('minus_915',915),
        ('minus_1422',1422),('wide_discount',4547),
        ('all_218_and_338',32*218+33*338),('drop_synthesis_return_excess',stt['synthesis_return']-stt['synthesis'])]}
    reps=['project','liveness','algebra','certify','flow','lower','release','release/post_pairs','contract','borrow','direct','chien','cell']
    peaks={key:load(key+'.rss.json')['peak_rss_bytes'] for key in reps}
    assert max(peaks.values())<=200000000
    for f in ('borrow','direct','chien','cell'):
        assert load(f+'.json')
    data=dict(input_manifests={p.name:v for p,v in pins.items()},release_digest=meta['sha256'],projection=docs['projected_events'],
     raw_calls=len(original),replacement_omissions=len(docs['inside_replaced_macros_or_deleted']),
     release_invocations=len(rids)-13,peak_bytes=peaks,narrow19=[(*k,v) for k,v in group.items()],
     release_multipliers=n,component_delta=delta,projected_B=proposed)
    dump('checked.json',data)
    print(data)
if __name__=='__main__':main()
