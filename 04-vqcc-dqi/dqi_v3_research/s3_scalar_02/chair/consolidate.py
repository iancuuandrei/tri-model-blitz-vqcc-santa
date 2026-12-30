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
    ref=read(lab/'s3_scalar_01/RESULTS.json')
    assert digest(lab/'s3_scalar_01/RESULTS.json')=='c8f8bb9c765a30abfbac081714a7f95bb0007e8bc32a4094846d85dd9e8bb61c'
    assert ref['CERTIFIED']==cert
    raw=ref['VERIFIED']['raw_scalar']
    checks=['joint','controls','scan','delay','delay_controls','delay_scan','basis',
            'chart','triple','patterns','limits','budget','triple_scan','covariance','fresh','edge','edge_controls','edge_scan','combined','prefix','pole','stress','transport','echo','response']
    scripts=['joint33','controls33','scan33','delay33','delay_controls33','delay_scan33','basis33',
             'chart33','all33','patterns33','limits33','budget33','triple_scan33','covariance33','fresh33','edge33','edge_controls33','edge_scan33','combined33','prefix33','pole33','stress33','transport33','echo33','response33']
    paths={t:ROOT/'receipts'/(t+'.json') for t in checks}
    assert sorted(paths.values())==sorted((ROOT/'receipts').glob('*.json'))
    v={}
    for t,p in paths.items():
        d=read(p)
        assert not d['PROJECTED']['build'] and d['PROJECTED']['net_saving'] is None
        v[t]=d['VERIFIED']
    docs,items=members()
    def physical(a,n,c):
        assert a['rows']==n and a['peak_Q']==889
        assert a['failed_values']==a['failed_phases']==a['unclean_scratch']==0
        assert a['total_T']==a['forward_T']+a['return_T']==c
        assert sum(a['forward'].values())==a['forward_T']==a['forward_ops']['CCX']
        assert sum(a['backward'].values())==a['return_T']==a['return_ops']['CCX']
        assert n*(a['HMR_forward']+a['HMR_return'])==a['sign_lane_pairs']
        assert a['HMR_forward']==a['forward_ops']['HMR'] and a['HMR_return']==a['return_ops']['HMR']
    for tag,amount in [('joint',148992),('delay',146592)]:
        x=v[tag]
        physical(x,102400,amount)
        assert x['source_sha']==raw['source_sha'] and x['result_sha']==raw['result_sha']
        assert raw['total_T']-amount==sum(x['decomposition'].values())==x['delta_from_scalar']
        y=v['controls' if tag=='joint' else 'delay_controls']
        physical(y['measured'],8036,amount)
        assert y['additional']==dict(historical=14,directed=270,synthetic=7752,patterns=2584)
        assert y['bad_payment_detected'] and y['excluded_directed']==320
        assert y['gap13']['directed_index']==496 and 'mid=307' in y['gap13']['diagnostic']
    e=v['edge'];physical(e,102400,145764)
    assert e['source_sha']==raw['source_sha'] and e['result_sha']==raw['result_sha']
    assert v['delay']['total_T']-e['total_T']==e['relative_to_delay_T']==828
    ec=v['edge_controls'];physical(ec['measured'],8036,145764)
    assert ec['additional']==v['controls']['additional']
    assert ec['bad_payment_detected'] and ec['excluded_directed']==320 and 'mid=253' in ec['gap13']['diagnostic']
    assert ec['gap13']['directed_index']==496
    assert v['covariance']['field_entries']==2*324*17*17 and v['covariance']['per_call_T']==430
    assert not v['covariance']['matrix_failures']
    fresh=v['fresh']
    assert fresh['admitted']==fresh['rows']==102400 and not fresh['upstream_failures']
    assert fresh['seed']==0xD017BEEF and sum(fresh['weights'])==102400
    assert fresh['tested_roots']==sum(k*a for k,a in enumerate(fresh['weights']))==3180348
    assert not fresh['failed_word_values'] and fresh['gaps_after']=={'1':1739994,'2':403}
    assert fresh['gates']['source_sha']!=e['source_sha']
    physical(fresh['gates'],102400,173904)
    assert fresh['gates']['forward']==v['triple']['forward'] and fresh['gates']['backward']==v['triple']['backward']
    assert docs['max_panel']['verified']['word_rows']==103004
    group=read(paths['combined'])['PROJECTED']['models']
    assert v['combined']['previous_tariffs_recomputed']==4
    for name,p in group.items():
        assert docs['max_panel']['projected_T'][name]==p['prior']
        assert p['prior']-p['edge_saving']-p['transfer_saving']==p['with_prefix']
        assert p['total_with_simple_center']==p['with_prefix']+2856
        assert p['excess_with_center_T']>0
    assert group['two_primal_bit_rank']['with_prefix']==81679
    prefix=v['prefix']
    assert prefix['dimension_triples']==len(prefix['records'])==10 and prefix['basis_entries']==152206
    for test in prefix['records']:
        assert test['failed_values']==test['failed_phases']==test['HMR']==0
        assert test['peak_Q']==865 and test['extra_probes']==102400
        assert test['nominal_contraction_T']+42==test['measured_T']
    leaf=docs['neon_leaf']
    assert leaf['receipt_sha256']==hashlib.sha256((ROOT/'neon_leaf/receipt.json').read_text(encoding='utf-8').encode('utf-8')).hexdigest()
    a0=leaf['gate_verified_primitives_at_Q889']
    assert a0['L1_root_rho']['weighted_zero_pivot_failures']==43
    assert a0['L1_hybrid_scalar_c']['weighted_zero_pivot_failures']==28
    assert a0['L1_hybrid_scalar_c']['both_T']==2242
    pole=v['pole'];stress=v['stress']
    assert pole['groups']['weighted']['zero_slope']==28 and pole['negative']
    assert sum(r['passed'] for r in pole['groups'].values())==103004
    assert sum(r['signed'] for r in pole['groups'].values())==551*103004
    assert pole['ledger']['peak_Q']==889 and pole['ledger']['both_inner_T']==2726
    assert pole['ledger']['both_inner_T']==pole['displaced_T']+132==pole['regular_hybrid_T']+484
    assert stress['rows']==102400 and stress['forced_infinity']==25600 and stress['hmr_bit_lanes']==551*102400
    assert all(stress['ledger_block'][key]==cost for key,cost in pole['ledger'].items())
    b=v['basis']
    assert b['tests']==205696 and b['failures']==b['HMR']==b['extra_Q']==0
    for m,r in enumerate(b['rows'],1):
        dim=12*(4+m)
        assert r['m']==m and r['variables']==dim
        assert 1+dim*(dim+1)//2==r['degree_two_tests']
        assert r['three_row_T']==(None if m<4 else 95*m+120)
    data=v['chart'];assert data['shift']==2
    assert data['failed_words']==data['failed_return']==0
    w=data['groups']['weighted'];a=data['groups']['directed']
    assert a['loaded']==664 and a['passed']==590 and a['after']=={'1':10030}
    assert w['passed']==102400 and w['before']['2']==409 and w['fixed_chart']==25
    assert w['after']=={'1':1739971,'2':413,'3':1}
    t=v['triple']
    physical(t,103004,173904)
    assert t['weighted_src_sha']==raw['source_sha'] and t['weighted_result_sha']==raw['result_sha']
    assert t['weighted']==102400 and t['historical']==14 and t['directed']==590
    assert t['upstream_failures']==74 and t['original_gap13_included']
    assert t['forward']['chart']==t['backward']['chart']==860
    physical(v['patterns'],58539,172184)
    assert v['patterns']['patterns']==19513
    u=v['limits'];assert u['shifted_weighted']['gap']==3
    assert u['synthetic_gap4']['first_gap']==4 and u['synthetic_gap4']['scalar_identity']
    assert u['synthetic_gap4']['limited_solver'] and u['shifted_weighted']['diag2']
    for tag,probe in [('joint','scan'),('delay','delay_scan'),('triple','triple_scan'),('edge','edge_scan')]:
        x=v[tag];y=v[probe]
        assert y['rows']==102400 and y['input_sha']==raw['source_sha'] and y['output_sha']==raw['result_sha']
        assert y['peak_Q']==889 and y['forward']==x['forward'] and y['backward']==x['backward']
        assert y['S3_T']==x['total_T'] and y['total_T']==y['S3_T']+44027
        assert y['failed_values']==y['failed_phases']==y['unclean_scratch']==0
        assert y['scan']==ref['VERIFIED']['connected']['scan']
        assert y['sign_lane_pairs']==y['hmr']*102400==(x['HMR_forward']+x['HMR_return']+40260)*102400
        assert y['ops']['CCX']+y['ops']['CCZ']==y['total_T']
    import budget33
    assert json.loads(json.dumps(budget33.budget()))==read(paths['budget'])
    limits=read(paths['budget'])['PROJECTED']
    cap=limits['targets_T']['300']
    assert abs(cap-float(s3+base*(300*10**9/score-1)))<1e-6
    assert int(cap)==82307 and int(limits['targets_T']['290'])==71686
    assert all(v[tag]['total_T']>=86900 for tag in ('joint','delay','triple','edge'))
    # The next records describe a different boundary. Never deduct the
    # gross savings in one interpolation from the cost of the scalar branch.
    ap=read(ROOT/'max_pencil'/'receipt.json')
    apv,app=ap['VERIFIED'],ap['PROJECTED'];pencil=docs['max_pencil']
    assert apv['check_sha256']==items['max_pencil']['script_sha256']
    assert pencil['accepted']==apv['accepted_S3']==103004
    assert pencil['omitted_carry_detected']==102975 and not pencil['masks_verified']
    assert pencil['barrier_Q_for_unsplit_public_V']=={'3':913,'4':937}
    assert [app['all_blocks_per_row_direction'][k]['gross_four'] for k in ('3','4')]==[672,828]
    assert app['four_frame_packet_tariff']['upper_difference_two_rows_both_ways_before_HMR']==96
    assert app['narrow_reduction_model']['regression_four_equally_restricted']==36
    tr,op,reply=v['transport'],v['echo'],v['response']
    assert tr['anchor']==[2974,2543,1694,3417] and tr['basis_pairs']==5184
    for name,n in (('weighted',102400),('historical',14),('directed',590)):
        u1=apv['groups'][name]
        assert u1['S3_out']==n==tr['groups'][name]['admitted']==op['groups'][name]['admitted']
        for k,rkey in (('D','D'),('N','N'),('moments','raw')):
            assert u1['digest_u16le_by_row'][k]==ref['VERIFIED']['cohorts'][name]['digests'][rkey]
        assert not any(u1[key] for key in ('transfer_errors','polynomial_errors','return_errors'))
        assert tr['groups'][name]['leading_zeros']==op['groups'][name]['leading_zeros']==(364 if name=='weighted' else 0)
        e1=reply['groups'][name]
        for field in ('action','suffix','with_anchor'):assert e1[field]=={'6':n}
        assert e1['materialized']=={'10':n}
    assert reply['rank_of_stacked_differences']==11
    for test,t0,t1,h in ((tr,2673,2946,63965484),(op,12081,12354,103519020)):
        p=test['gate'];assert p['rows']==103004 and p['peak_Q']==889
        assert p['sign_lane_pairs']==h==(p['HMR_forward']+p['HMR_return'])*103004
        assert p['pending_at_probe']==24 and p['untouched_spectators']==13
        assert p['failed_values']==p['failed_phases']==p['unclean_scratch']==0
        assert p['forward_T']==t0==p['forward_ops']['CCX']==sum(p['forward'].values())
        assert p['return_T']==t1==p['return_ops']['CCX']==sum(p['backward'].values())
        assert p['charged_local_T']==t0+t1
    assert tr['gate']['source_sha']==op['gate']['source_sha']
    assert op['gate']['missing_echo_rows']==103004
    assert op['gate']['charged_local_T']-op['source_test_T']==op['measured_cross_T']==23964
    assert op['replaced_cross_T']==9648 and op['delta_cross_T']==14316
    assert 'mid=72' in tr['gate']['missing_uninject']
    screen=read(paths['response'])['PROJECTED']['arithmetic_only']
    assert [x['credit_before_storage'] for x in screen.values()]==[-2424,-288,792,468,-516,-2568]
    return dict(schema='s3_scalar_02/2',CERTIFIED=cert,
        VERIFIED=dict(pencil=pencil,transport=tr,echo=op,projection_ranks=reply['groups'],original_S3_mean_T=float(s3),isolated={k:v[k] for k in ('joint','delay','triple','edge')},
            fresh=fresh,covariance=v['covariance'],combined_checks=v['combined'],prefix=prefix,guarded_leaf=pole,leaf_test=stress,independent_leaves=a0,degree_profile=data['groups'],quadratic_tests=b['tests'],synthetic_rows=v['patterns']['rows'],
            synthetic_profiles=v['patterns']['patterns'],limits=u,negative_controls=v['controls']['gap13'],
            connected={k:v[k] for k in ('scan','delay_scan','triple_scan','edge_scan')},
            receipts={f:digest(paths[t]) for t,f in zip(checks,scripts,strict=True)}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            official_run=False,upload=False,pencil_scenarios=app,projection_screen=screen,panel_models=group,scalar_models=limits['models'],target_S3=limits['targets_T'],
            limits=['Static gate probes from original D,N. Only #76 has a certified score.',
            'The transformed circuit assumes no jump beyond three. The model of prior stages rejects 74 directed cases.',
            'The independent investigations receive no credit against #76 without a matched and verified implementation.']),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
