# SPDX-License-Identifier: Apache-2.0
"""Derive the arithmetic ledger and cross-check measured full-circuit receipts."""
from pathlib import Path
import math, json, statistics, hashlib, csv
from collections import Counter
root=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def trace(p):
    charges=read(p/'stack/calls.json')
    def gates(token):return sum(r['static_T'] for r in charges if token in r['path'])
    def by_stage(token):
        t=Counter()
        for r in charges:
            if token in r['path']:t[r['stage']]+=r['static_T']
        return dict(t)
    info=read(p/'dqi.resources.json')
    assert gates('/inverse20 >')==20*185
    assert gates('/compact19 >')==0
    assert gates('/reduced17 >')==17*4
    assert gates('/fresh17 >')==17*11
    assert gates('/inverse12 >')==64*28
    assert gates('retire_child.py:')==2*16
    assert gates('/altered >')==166*360
    assert sum(r['static_T'] for r in charges if '/_joint_half_jb186 > instrumentation' in r['path'])==186*26
    assert info['static_T']==327673 and info['Q']==889
    parent=dict(extract=55648,terminal=6355,synthesis=27720,converter=42002,chien=44031,
            converter_return=47404,synthesis_return=36168,terminal_return=7757,extract_return=60833)
    new={s['stage']:s['static_T'] for s in info['stages'] if s['stage'] in parent}
    assert sum(new.values())==info['static_T'] and sum(parent.values())==327918
    delta={s:parent[s]-new[s] for s in parent}
    assert sum(delta.values())==245
    return dict(parent_static=parent,static=new,delta=delta,inv20_charges=by_stage('/inverse20 >'),
        new17_charges=by_stage('/reduced17 >'),wide17_charges=by_stage('/fresh17 >'),
        lifted=read(p/'stack/fusion_counts.json')['transformed_place'],paired_slots=360*2+26*3,
        direct_multiplications=read(p/'stack/terms_used.json')['google_products'],additional_embedded=360)
def inspect(directory,kind='engine'):
    p=root/directory
    info=read(p/'dqi.resources.json')
    r=p/'receipts'/info['sha256'][:16]
    assert info['sha256']==sha(p/'dqi.kmb')
    summary=r/(kind+'.json')
    if not summary.exists():return None
    d=read(summary)
    expected=['','wave10-kf-A','wave10-kf-B','wave10-kf-C','wave10-kf-D'][:5 if kind=='engine' else 3]
    assert [row['salt'] for row in d['draws']]==expected
    for j,row in enumerate(d['draws']):
        raw=read(r/f'{kind}-{j}.json')
        assert all(raw[k]==v for k,v in row.items())
        assert raw['num_qubits']==info['Q']==889 and raw['workers']==2
        assert raw['verified_shots']==102400 and raw['max_toffoli_count']==info['static_T']
        assert raw['circuit_sha256']==info['sha256']
        assert raw['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
        assert raw['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
        assert abs(raw['score']-raw['repetition_factor']*889**2*raw['toffoli_count'])<0.001
        if kind=='official':
            native=read(r/f'engine-{j}.json')
            assert all(native[k]==v for k,v in row.items())
            for key in ('num_ops','reaction_depth','max_toffoli_count'):assert native[key]==raw[key]
    assert d['mean_score']==statistics.mean(x['score'] for x in d['draws'])
    assert d['mean_T']==statistics.mean(x['toffoli_count'] for x in d['draws'])
    for k in ('verified_shots','value_errors','phase_errors'):
        assert d[k]==sum(x[k] for x in d['draws'])
    return dict(sha256=info['sha256'],Q=info['Q'],static_T=info['static_T'],bytes=(p/'dqi.kmb').stat().st_size,
        ops=info['ops'],**d)
def graphs():
    m={}
    for name in ['graph.csv','graph-extra.csv']:
        for row in csv.DictReader((root/'receipts'/name).read_text().splitlines(),delimiter=' '):
            k=('pair' if '/wr' in row['seedfile'] else 'single')+'-'+row['mode']
            a=m.setdefault(k,Counter());a['seeds']+=1
            for key in ('moves','flips','plus','merges','restarts','audits','mixed_terms_inserted','visits_at_best','lateral'):
                a[key]+=int(row[key])
            a['best']=min(a['best'] or 999,int(row['best']))
    assert all(a['moves']==a['flips']+a['plus']+a['merges'] for a in m.values())
    return m
def main():
    report=trace(root/'folded')
    g=graphs()
    save(root/'receipts/graph-summary.json',g)
    save(root/'receipts/charge-summary.json',report)
    print(report)
    records={p:inspect(p) for p in ['forge','adaptive','tight','lifted','integrated','folded']}
    records['official']=inspect('folded','official')
    if records['official']:
        d=records['folded']
        assert d['verified_shots']==512000 and not d['value_errors']+d['phase_errors'] and d['mean_score']<308412467306
    for name,item in records.items():
        if item:print(name,item['mean_T'],item['mean_score'],item['value_errors'],item['phase_errors'])
    save(root/'receipts/comparison.json',records)
if __name__=='__main__':main()