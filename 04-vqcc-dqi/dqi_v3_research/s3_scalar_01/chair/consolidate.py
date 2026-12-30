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
    from fractions import Fraction
    from math import ceil
    lab=ROOT.parent
    doc=read(lab.parent/'dqi_astra76_grandfusion_q889/RESULTS.json')
    cert=read(lab/'free_width_arch_30/RESULTS.json')['CERTIFIED']
    assert doc['build']==76 and doc['Q']==889==cert['Q'] and doc['status']=='PASS'
    assert doc['sha256']==cert['kmb_digest_archived'] and doc['official']['verified_shots']==307200
    assert doc['official']['value_errors']==doc['official']['phase_errors']==0
    assert doc['native']['verified_shots']==512000 and doc['historical']['verified_shots']==4352
    assert doc['num_bits']==97517 and doc['Z_POW']==0
    assert doc['official_mean_score']==cert['official_score']
    first=doc['official']['stage_means']
    s3=Fraction(str(first['converter']))+Fraction(str(first['converter_return']))
    assert abs(float(s3)-88926.76374349)<1e-6
    base=Fraction(99921998959,307200)
    score=Fraction(str(cert['official_score']))
    assert abs(float(base)-doc['official_mean_T'])<1e-8
    assert [r['entry'] for r in read(lab/'audit/budget.json')['VERIFIED']['stages'] if r['stage']=='converter']==[865]
    tags=['front','scalar','fused_s17','patterns','controls','bounds','scan','fused_scan']
    files={t:ROOT/'receipts'/(t+'.json') for t in tags}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    v={}
    for tag,p in files.items():
        z=read(p);k=z['PROJECTED']
        assert k['build'] is k['upload'] is k['official_run'] is False
        assert k['net_saving'] is k['full_T'] is k['full_Q'] is k['new_score'] is None
        v[tag]=z['VERIFIED']
    docs,items=members()
    assert set(items)=={'max_carry','max_euclid'}
    f=v['front']['groups'];a=v['scalar'];b=v['fused_s17'];q=v['patterns'];h=v['controls']
    r=v['scan'];c=v['fused_scan']['connected'];opening=v['fused_scan']['opening']
    assert list(map(int,v['front']['order']))==list(map(int,doc['extract_order']))
    euc=read(ROOT/'max_euclid/receipt.json')['VERIFIED']
    for group,y in f.items():
        o=euc['cohorts'][group]
        assert o['output_K_le16_sha256']==y['digests']['K']
        assert o['moments_le16_sha256']==y['digests']['raw']
        assert o['accepted']==y['passed_S1_S2']
    assert sum(o['passed_S1_S2'] for o in f.values())==103004
    assert f['weighted']['scalar_jump_rows']==409 and f['weighted']['passed_S1_S2']==102400
    assert f['directed']['scalar_jump_rows']==320 and sum(f['directed']['failures'].values())==74
    assert q['patterns']==2584 and q['rows']==7752 and sum(map(len,q['first_zero']['weighted'].values()))==409
    assert h['bad_payment_detected'] and h['gap13']['directed_index']==496
    assert h['gap13']['status']=='failed on unsupported jump' and h['gap13']['word_identity_passed']
    assert h['additional']==dict(historical=14,directed=270)
    for t in (a,b,q,h['measured']):
        assert t['peak_Q']==889 and t['failed_values']==t['failed_phases']==t['unclean_scratch']==0
        assert sum(t['forward'].values())==t['forward_T']
        assert sum(t['backward'].values())==t['return_T']
        assert t['total_T']==t['forward_T']+t['return_T']
        assert t['sign_lane_pairs']==(t['HMR_forward']+t['HMR_return'])*t['rows']
    assert b['total_T']==q['total_T']==h['measured']['total_T']==155252
    assert b['saved_T']==a['total_T']-b['total_T']==1200
    assert a['rows']==b['rows']==r['rows']==c['rows']==102400
    for target,isolated in ((r,a),(c,b)):
        assert target['S3_T']==isolated['total_T'] and target['peak_Q']==889
        assert target['input_sha']==isolated['source_sha'] and target['output_sha']==isolated['result_sha']
        assert target['failed_values']==target['failed_phases']==target['unclean_scratch']==0
        assert target['total_T']==target['S3_T']+target['scan']['T']
        assert target['sign_lane_pairs']==target['hmr']*102400==isolated['sign_lane_pairs']+40260*102400
        assert target['ops']['CCX']+target['ops']['CCZ']==target['total_T']
    assert opening['failed_phases']==opening['T']==0 and opening['points']==69
    assert c['scan']==r['scan'] and c['scan']['support_sha']==opening['support_sha']
    assert c['scan']['selector_lane_pairs']==4026*102400 and c['scan']['basis_lane_pairs']==4026*102400*12
    assert c['scan']['failed_phase']==c['scan']['failed_selectors']==c['scan']['failed_coefficients']==0
    assert c['scan']['closures']==259 and c['scan']['T']==44027
    assert v['bounds']['rest_if_all_row_products_free']==110756
    prices=read(files['bounds'])['PROJECTED']['modes']
    assert prices['paired']['T_with_zero_controls_inverse_center']==92712
    assert docs['max_euclid']['projected_generic_T_both_floor']==98532
    assert docs['max_carry']['screened_family_T_floor']==123284
    assert docs['max_carry']['affine_cut_Q']==888
    assert docs['max_carry']['word_totals']['all_rows']==103078
    # Fixed zero-error reference. The official total is certified, the
    # stage attribution is used only for conditional substitutions.
    table={}
    for qbits in (865,876,880,888,889,900):
        price=score*Fraction(qbits*qbits,889**2)/base/10**9
        def bscore(T):return float(T*price)
        goals={}
        for goal in (280,285,290,298,299,300,Fraction(304332,1000)):
            delta=goal/price-base
            goals[str(float(goal))]=dict(delta_T_exclusive=float(delta),
               S3_exclusive=float(delta+s3),max_integer_S3=ceil(delta+s3)-1)
        table[str(qbits)]=dict(budget=goals,unchanged_T_B=bscore(base),
              plus5000_B=bscore(base+5000),plus8100_B=bscore(base+8100),
              if_only_S3_changed={str(t):bscore(base-s3+t) for t in [86900,82789,82500,82307,a['total_T'],b['total_T']]})
    assert table['889']['budget']['300.0']['max_integer_S3']==82307
    assert table['876']['budget']['300.0']['delta_T_exclusive']<2909
    return dict(schema='s3_scalar_01/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=f,original_S3_mean_T=float(s3),raw_scalar=a,paired_scalar=b,
           connected=c,opening=opening,patterns=q['patterns'],synthetic_rows=q['rows'],
           additional=h['additional'],negative=h['gap13'],counts=v['bounds'],
           receipts={tag:digest(p) for tag,p in files.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            official_run=False,upload=False,projections=table,regular_block_prices=prices,
            limits=['The 82789 figure is an unverified scenario, not comparable external measurements.',
                    'The scalar gate prototype covers drops one and two. The word test covers larger drops.',
                    'No cost credit for externally supplied stages or for standalone carry cells.']),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
