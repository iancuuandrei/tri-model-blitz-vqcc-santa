# SPDX-License-Identifier: Apache-2.0
"""Verify domains, support pressure, boundary hashes and the exact sum of all measured operations."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def members():
    docs={};items={}
    for tag,a in read(ROOT/'COUNCIL.json').items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        hand=read(folder/'handoff.json')
        for d in (read(folder/'receipt.json')['PROJECTED'],hand):
            assert d['build'] is False and d['net_saving'] is None
        docs[tag]=hand;items[tag]=dict(report=tag+'/REPORT.md',handoff_sha256=digest(folder/'handoff.json'),**a)
    return docs,items

def collect():
    previous=read(ROOT.parent/'free_width_arch_24'/'RESULTS.json')
    cert=previous['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    files={x:ROOT/'receipts'/(x+'.json') for x in ('orientation','inverted','holdout','further','opposite','compact','repair','patterns','coordinates','three_scan')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={}
    for tag,f in files.items():
        doc=read(f);p=doc['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        assert p['upload'] is p['official_run'] is False
        data[tag]=doc['VERIFIED']
    orient=data['orientation']['cohorts']
    assert orient['directed']['direct_large']==610 and orient['directed']['reverse_large']==0
    assert orient['weighted']['reverse_events']==341 and orient['weighted']['reverse_large']==0
    inv=data['inverted'];co=inv['cohorts']
    assert inv['rows']==sum(v['rows'] for v in co.values())==103732
    assert sum(v['compared'] for v in co.values())==103078
    for name,v in co.items():
        assert v['hashes']['original']==v['hashes']['restored']==previous['VERIFIED']['cohorts'][name]['hashes']['raw']
        assert v['failed_values']==v['failed_roundtrip']==v['long']==0
    assert co['weighted']['doubles']==339 and co['weighted']['events']==341 and co['directed']['doubles']==6
    support=[data['holdout'],data['further']]
    assert support[0]['seed']!=support[1]['seed']
    assert support[0]['constructed_counterexample']['short_solver_jump']==15
    for r in support:
        assert sum(r['counts'])==sum(r['max_gap_histogram'].values())==r['n']
        assert len(r['examples'])==r['unsupported']==r['max_gap_histogram'].get('3',0)
    assert sum(x['n'] for x in support)==10240000 and sum(x['unsupported'] for x in support)==5
    def clean(x):
        assert x['failed_values']==x['failed_phases']==x['unclean_scratch']==0
        assert x['forward_T']==x['parts']['inlet']+x['parts']['common']+x['parts']['outlet']
        assert x['return_T']==x['parts']['undo_inlet']+x['parts']['undo_common']+x['parts']['undo_outlet']
        assert x['forward_T']==x['return_T'] and x['parts']['inlet']==858 and x['parts']['outlet']==8166
        assert x['total_T']==sum(x['parts'].values())==x['forward_T']+x['return_T']+x['scan_T']
        assert x['sign_lane_pairs']==x['rows']*(x['HMR_forward']+x['HMR_return']+x['scan_masks'])
        if x['scan_T']:
            assert x['scan_T']==4025*11-x['closures']
            assert x['failed_selectors']==x['failed_payload_coefficients']==0
            assert x['selector_lane_pairs']==4025*x['rows'] and x['payload_basis_lane_pairs']==4025*12*x['rows']
            assert x['scan_masks']==4025*11 and x['scan_ops']['CCX']==x['scan_T']
    anchor=data['opposite']['weighted'];result={}
    for tag,q,t in [('opposite',889,180546),('compact',881,181752),('repair',889,191136)]:
        batch=data[tag];w=batch['weighted'];extra=batch['other']
        clean(w);clean(extra)
        assert w['rows']==102400 and extra['rows']==1332
        assert w['peak_Q']==q and w['total_T']==t
        assert w['input_sha']==co['weighted']['hashes']['DP']
        assert w['total_T']==extra['total_T']+w['scan_T']
        for k in ('input_sha','output_sha','mask_sha','support_sha','phase_sha','opening','root_incidents'):
            assert w[k]==anchor[k],(tag,k)
        result[tag]=w
    rr=data['repair'];clean(rr['fresh'])
    assert rr['fresh']['rows']==5 and rr['repaired_degrees']==[9,5,16,11,14]
    b=data['patterns']['families'];assert len(b)==3
    for v in b:
        h=v['histories'];r=v['physical']
        assert h['patterns']==r['rows']==42762 and h['with_triples']==35998 and h['max_triples']==5
        assert r['forward_T']==r['return_T']==70122==sum(r['forward_ledger'].values())==sum(r['return_ledger'].values())
        assert r['peak_Q']==882 and r['sign_lane_pairs']==745769280
    full=data['three_scan'];w=full['physical'];clean(w)
    assert w['peak_Q']==882 and w['total_T']==202233 and w['parts']['common']==70122
    assert full['weighted']==102400 and full['extra_rows']==1337 and w['rows']==103737
    assert w['total_incidences']==anchor['total_incidences']+31544 and full['weighted_support']==anchor['support_sha']
    assert full['opening']['failed']==0 and full['opening']['T']==0
    v=data['coordinates']
    assert v['failed']==0 and v['explicit_pivot_basis']==840 and v['closures']==w['closures']
    assert v['classical_xors_each_way']==v['pivot_xors']+v['residual_xors']
    assert v['binary_dimension']==49140 and not v['extra_logical_classical_wires']
    result['three_scan']=w
    budgets={}
    for key,v in result.items():
        budgets[key]={str(b):{str(q):cert['charged_T']*(889/q)**2*b*1e9/cert['official_score']-v['total_T']
                          for q in sorted({v['peak_Q'],889})} for b in (300,290,285,280,275)}
    assert previous['VERIFIED']['shortened']['total_T']==219924
    return dict(schema='free_width_arch_25/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=co,orientation=orient,holdout=[dict(rows=doc['n'],unsupported_two=doc['unsupported'],
            support_hash=doc['label_sha']) for doc in support],witness_degrees=rr['repaired_degrees'],
            patterns=42762,synthetic_columns=3*42762,pattern_signs=sum(x['physical']['sign_lane_pairs'] for x in b),
            physical=result,coordinates=data['coordinates'],opening=full['opening'],
            receipts={x:digest(f) for x,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            missing=['raw-to-pair transformation and inverse with all controls and actual common peak',
                'degree drops beyond the tested family (a valid length 15 witness exists)',
                'full phase accounting, serialization, challenge verification and qualification'],
            budgets_after_measured_segment=budgets,official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
