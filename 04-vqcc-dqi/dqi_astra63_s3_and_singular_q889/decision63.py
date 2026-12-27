# SPDX-License-Identifier: Apache-2.0
"""Reconcile build identities, prescreen draws, replay scopes and selected Google receipts."""
import hashlib,statistics,sys,json,zipfile
from pathlib import Path
from evidence63 import root,sha
def read(n):return json.loads((root/n).read_text(encoding="utf-8-sig"))
def store(n,x):(root/n).write_text(json.dumps(x,indent=2))
def errors(rows):
    return sum(len(e["failed_value_lanes"])+len(e["failed_phase_lanes"])for e in rows)
def collect(folder,label,isofile):
    src=root/folder
    ref=read(isofile+'.json')
    led=read(src/'receipts/resources55.json')
    dig=led['sha256'];tag=dig[:16]
    assert ref['byte_identical'] and ref['compared_bytes']==led['bytes'] and ref['sha256']==dig
    pkg=root/(label+'_source.zip')
    if not pkg.exists():pkg=root/'source.zip'
    assert sha(pkg)==ref['source_sha256'],pkg
    with zipfile.ZipFile(pkg)as z:
        for h,n in (ln.split('  ',1)for ln in z.read('SOURCES.sha256').decode().splitlines()):
            assert hashlib.sha256(z.read(n)).hexdigest()==sha(src/n)==h,n
        nfiles=len(z.namelist());assert len(set(z.namelist()))==nfiles
        assert 'LICENSE' in z.namelist() and 'NOTICE' in z.namelist()
    assert led['Q']==889 and led['Z_POW']==0
    data=read(src/'receipts'/tag/'engine.json')
    draws=data['draws']
    assert [r['salt']for r in draws]==['']+['council5-55-'+k for k in 'ABCD']
    assert all(r['circuit_sha256']==dig and r['num_qubits']==889 and r['verified_shots']==102400 for r in draws)
    assert data['verified_shots']==512000 and sum(r['value_errors']for r in draws)==data['value_errors']
    for i,r in enumerate(draws):
        raw=read(src/'receipts'/tag/f'engine-{i}.json')
        assert all(raw[k]==v for k,v in r.items())
        assert abs(raw['repetition_factor']*889**2*r['toffoli_count']-r['score'])<0.001
        assert r['max_toffoli_count']==led['static_T']
    replay=read(src/'receipts'/('replay-'+tag+'.json'))
    assert replay['target']==dig
    rows=replay['cases']
    assert all(not e["self_check"]for e in rows)
    cases=read(src/'cases63.json')
    required=[]
    for c in cases:
        row,=[e for e in rows if all(e[k]==v for k,v in c.items())]
        required.append(row)
    bad=[dict(origin=e["origin"],salt=e["salt"],batch=e["batch"],value=e["failed_value_lanes"],phase=e["failed_phase_lanes"])for e in rows if errors([e])]
    hist=dict(all_batches=len(rows),all_shots=replay['shots'],all_errors=errors(rows),all_bad=bad,
        required_batches=len(required),required_shots=256*len(required),required_batch_errors=errors(required),
        required_lane_errors=sum((e['lane']in(e['failed_value_lanes']+e['failed_phase_lanes'])) for e in required))
    assert hist['all_batches'] in (10,12,13,14) and hist["required_batches"]==5
    score=statistics.mean(r['score']for r in draws[:3])
    green=data['value_errors']==data['phase_errors']==hist['required_batch_errors']==0
    gate=(score<306.80e9 or green and score<=306.84e9)
    summary=dict(variant=label,archive_members=nfiles,isolated_rebuild=ref,resources=led,native=data,shared_native_score=score,
        shared_native_T=statistics.mean(r['toffoli_count']for r in draws[:3]),historical=hist,
        zero_native_and_five_historical_batches=green,qualifies_for_official=gate)
    if (src/'receipts'/tag/'results.json').exists():
        cert=read(src/'receipts'/tag/'results.json')
        assert cert['matched_salts']==3 and cert['unique_shots']==512000 and cert['official']['mean_cost']==score
        summary['google']=cert['official']
    return summary
def main():
    variants={f:collect(f,l,p)for f,l,p in [('src','first','isolated'),('sparse','sparse','sparse_iso'),('hoist','hoist','hoist_iso'),('chart','chart','chart_iso'),('pencil','pencil','pencil_iso')]}
    passing=[f for f,v in variants.items() if v['qualifies_for_official'] and v['historical']['required_batch_errors']==0]
    def priority(f):
        v=variants[f]
        return not v['zero_native_and_five_historical_batches'],v['shared_native_score']
    chosen=min(passing,key=priority)
    for f,r in variants.items():print(f,r['native']['value_errors'],r['native']['phase_errors'],r['shared_native_score'],r['historical']['required_batch_errors'],r['historical']['all_errors'])
    target=variants[chosen]
    store('decision63.json',dict(selected=chosen,variants=variants))
    store('history63.json',{f:r['historical']for f,r in variants.items()})
    print('Selected',chosen)
    if 'google' in target:
        assert target['google']['passes']==3
        assert target['google']['mean_cost']<306.80e9 or target['zero_native_and_five_historical_batches'] and target['google']['mean_cost']<=306.84e9
        print('Measured Google',target['google'])
if __name__=='__main__':main()
