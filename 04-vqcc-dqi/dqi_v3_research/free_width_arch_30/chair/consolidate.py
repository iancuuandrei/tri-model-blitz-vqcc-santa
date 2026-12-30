# SPDX-License-Identifier: Apache-2.0
"""Reconcile values, phase, simultaneous peak and exclusive input budgets."""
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
    from math import ceil
    from fractions import Fraction
    base=ROOT.parent/'free_width_arch_29'
    cert=read(base/'RESULTS.json')['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    def load(f):
        obj=read(f);p=obj['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        assert p['upload'] is p['official_run'] is False
        return obj['VERIFIED']
    files={t:ROOT/'receipts'/(t+'.json') for t in ('sparse30','triple30','source30','complete30','fusion30','linked30','projection30')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    v={k:load(f) for k,f in files.items()}
    for name in ('max_sparse','max_frontier'):
        assert digest(base/name/'check.py')==dict(
            max_sparse='7fd1c1579e2f2de2dc0459e83d5be37a74f9981b228f8e0f7d09ca2d0d5d9715',
            max_frontier='b74db623ede1fbb38922a9f3fea2d64379abed95c41cca13ed83a308403e414b')[name]
    col,mix,src,raw,fast,linked,projection=v.values()
    assert projection['generator']==2
    assert projection['cube_example']['binary_rank_first_powers_of_two']['4025']==1254
    assert [r['minimum_bits'] for r in projection['rank']]==[6,6,6,12,6,6]
    for r in projection['rank']:
        assert r['all_field_inputs']==4096 and r['exact_zero_mismatches']==0
        assert r['minimum_bits']==r['quadratic_rank']
        assert r['charged_units_fixed_ladder']['24']==4025*(2*r['minimum_bits']-1)-24*r['cuts']
    assert projection['rank'][0]['binary_masks']==[92,173,284,537,1076,2053]
    assert projection['rank'][0]['charged_units_fixed_ladder']['24']==43363
    for r in (col,src,fast):
        assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
        assert r['sign_lane_pairs']==r['rows']*(r['HMR_forward']+r['HMR_return'])
        assert r['total_T']==r['forward_T']+r['return_T']
        assert r['peak_Q']==880
        for direction in ('forward','return'):
            assert r[direction+'_ops']['CCX']==r[direction+'_T']
    assert col['total_T']==79598 and col['rows']==106348
    assert src['total_T']==931402 and src['rows']==3961
    assert src['negative_counts']==[3775,1095,3770,3761]
    assert fast['rows']==106361 and fast['structural_and_challenge']==3961
    for key,n in [('physical',102400),('challenge',13)]:
        a=mix[key];b=raw[key]
        c=linked[key]
        for r in (a,b,c):
            assert r['rows']==n and r['peak_Q']==880
            assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
            assert r['total_T']==sum(r['ledger'].values())
            assert r['sign_lane_pairs']==r['HMR']*n
            assert r['opening']['failed']==r['opening']['T']==0
            assert r['scan']['failed_selectors']==r['scan']['failed_payload_coefficients']==0
            assert r['scan']['nonzero_points']==4025
            assert r['scan']['selector_lane_pairs']==4025*n
            assert r['scan']['payload_basis_lane_pairs']==4025*12*n
            assert r['lifetimes']['undo_column']['live']==840
            assert r['lifetimes']['undo_column']['pending']==0
            assert r['lifetimes']['undo_column']['end']==r['HMR']
        assert a['prepared_q_digits']==31 and b['prepared_q_digits']==0
        assert a['total_T']==222923 and b['total_T']==1148017
        assert a['lifetimes']['scan']['pending']==3204 and b['lifetimes']['scan']['pending']==3012
        for k in ('reference_tape_sha','raw_sha','opening','scan','pair_sha','padded_sha','scan_sha'):
            assert a[k]==b[k],k
            assert c[k]==b[k],k
        assert c['raw_sha']==c['source_sha']==b['raw_sha']==b['source_sha']
        assert c['prepared_q_digits']==0 and c['total_T']==1100715
        assert c['total_T']==b['total_T']-fast['saved_T']
        assert c['source_forward']==fast['forward'] and c['source_return']==fast['backward']
        assert c['ops_f']==fast['forward_ops'] and c['ops_b']==fast['return_ops']
        assert c['suffix']==b['suffix'] and c['lifetimes']['scan']['pending']==3012
        assert c['ledger']['column']==fast['forward_T']+col['forward_T']
        assert c['ledger']['undo_column']==fast['return_T']+col['return_T']
        assert c['HMR']==b['HMR']-src['HMR_forward']-src['HMR_return']+fast['HMR_forward']+fast['HMR_return']
        assert b['ops_f']==src['forward_ops'] and b['ops_b']==src['return_ops']
        assert b['source_forward']==src['forward'] and b['source_return']==src['backward']
        assert b['suffix']['column']==col['forward_T'] and b['suffix']['undo_column']==col['return_T']
        assert b['total_T']==src['total_T']+sum(b['suffix'].values())
        assert b['ledger']['column']==src['forward_T']+col['forward_T']
        assert b['ledger']['undo_column']==src['return_T']+col['return_T']
    assert raw['challenge']['triple_count']==2
    measured=raw['physical'];suffix=sum(measured['suffix'].values())
    assert suffix==216615==mix['physical']['total_T']-6308
    for field in ('raw_sha','reference_tape_sha'):
        assert fast[field]==measured[field]
    assert fast['total_T']==src['total_T']-fast['saved_T']
    from ledger30 import audit
    counts=audit(src,fast)
    assert fast['saved_T']>0
    base_cost=Fraction(str(cert['charged_T']))
    score=Fraction(str(cert['official_score']))
    ratio=base_cost*889**2*10**9/(score*880**2)
    scales={}
    for goal in (275,280,285,290,300):
        k=ceil(ratio*goal)-1
        scales[str(goal)]=dict(total_T=k,room_from_raw_T=k-suffix,
                               room_mixed_T=k-222923,room_before_padded_pair_T=k-137017,
                               shortfall_fused_T=fast['total_T']+suffix-k)
    assert scales['285']['room_from_raw_T']==92324 and scales['285']['room_mixed_T']==86016
    return dict(schema='free_width_arch_30/1',CERTIFIED=cert,
        VERIFIED=dict(connected=linked['physical'],challenge=linked['challenge'],before_links=measured,
           projected_zero_test=projection,mixed=mix['physical'],jump_column=col,
           raw_uniform=src,raw_fused=fast,order=mix['order'],suffix_total_T=suffix,link_counts=counts,
           receipts={tag:digest(f) for tag,f in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            official_run=False,upload=False,scenarios_at_880=scales,
            missing=['No global saving. Longer odd jumps and singularities on earlier pivots remain open.',
                'Classical storage, contest integration, eligibility and independent qualification remain untested.']),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
