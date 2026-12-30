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
    ref=read(lab/'s3_transport_01/RESULTS.json')
    assert digest(lab/'s3_transport_01/RESULTS.json')=='b55fc0edc7149f146597a71668cc88ca58d89cd623ef58648fd261650f4f276d'
    assert cert==ref['CERTIFIED']
    checks={'domain35':'domain','open35':'opening','frontier35':'frontier',
            'series35':'series','middle35':'grouped','active35':'active','span35':'span',
            'tree35':'tree','orbit35':'orbits','completion35':'completion','dual35':'dual'}
    paths={t:ROOT/'receipts'/(t+'.json') for t in checks.values()}
    assert sorted(paths.values())==sorted((ROOT/'receipts').glob('*.json'))
    v={k:read(p)['VERIFIED'] for k,p in paths.items()}
    hyp={k:read(p)['PROJECTED'] for k,p in paths.items()}
    assert all(not x['build'] and x['net_saving'] is None for x in hyp.values())
    a=v['domain'];b=v['opening'];z=v['active']
    assert a['weighted']['rows']==b['checks']['weighted']==z['word_oracle']['weighted']==102400
    assert a['weighted']['root_count']==z['word_oracle']['root_count']==3178965
    assert a['weighted']['padded']==99582 and a['weighted']['phase_ones']==51082
    assert a['dense_coeff_tests']==4131*81 and b['checks']['split_dots']==81*13
    assert a['dot_sha']==b['field_result_sha']==z['full_field_sha']
    assert z['word_oracle']['all_tail_matches']==102400*32
    assert digest(ROOT/'chair/tail35.cpp')==z['word_program_sha']
    assert v['frontier']['cuts'][3]['for_every_moment_correction_at_least']==280
    assert v['tree']['binary_trees']==945 and len(v['tree']['proof'])==35
    assert v['orbits']['tree_source']==digest(paths['tree'])
    assert v['orbits']['required_affine_bits']==1680 and sum(v['orbits']['all'].values())==4480
    assert v['span']['certificates'][0]['independent']==1120
    assert hyp['span']['floors'][0]['conditional_cost_once']==126380
    c=v['completion'];groups=v['grouped']['groups']
    assert c['program_sha']==digest(ROOT/'chair/rank35.cpp')
    assert c['weighted']['8']['completion_loss']==1
    assert all(q['rank']==34 and q['same_native_D'] and q['distinct_input'] for q in c['collision'])
    assert sum(o['admitted'] for o in groups.values())==103004 and groups['weighted']['zero_D0']==51635
    def gates(q,n):
        assert q['rows']==n and q['peak_Q']==889 and q['hmr']*n==q['sign_lane_pairs']
        assert q['failed_phases']==q['failed_values']==q['unclean_scratch']==q['open_end']==0
        assert sum(q['stages_T'].values())==q['gate_T']
    for i,(l,r) in enumerate([(562,562),(1982,1898),(7844,6182),(32926,18860)]):
        p=v['series']['weighted_ports'][i];q=v['grouped']['weighted_ports'][i];s=z['ports'][i]
        gates(p,103004);gates(q,103004);gates(s,102400)
        assert p['gate_T']==l and s['gate_T']==q['gate_T']==r and q['delta_T']==l-r
        assert p['source_sha']==q['source_sha'] and p['parity_sha']==q['parity_sha']
    assert len({q['dot_sha'] for q in z['ports']})==1
    assert 'HMR sign mismatch' in v['grouped']['negative']
    du=v['dual']['ports']
    assert [q['T_probes_only'] for q in du]==[1124,688,3796,2192,12364,6812]
    assert len({q['combined_phase_sha'] for q in du})==1
    for q in du:
        assert q['rows']==103012 and q['peak_Q']==889 and q['HMR']*q['rows']==q['sign_lane_pairs']
        assert q['residual_signs']==q['probe_mismatches']==0 and q['wrong_bits_without_one_linear_tap']>0
    m,items=members()
    assert {'max_block','max_cartier','max_shear'}<=set(m) and all(q['byte_identical'] for q in items.values())
    assert m['max_shear']['VERIFIED']['degree7_rank_floor']==1085
    assert m['max_cartier']['weighted_passed']==102400
    assert m['max_block']['verified']['counts']['weighted']['root_incidents']==3178965
    w=read(ROOT/'max_cartier/receipt.json')['PROJECTED']['prices']['alternatives'][0]
    assert w['block_T_envelope']==50148 and w['retained_Q']==9578
    return dict(schema='phase_direct_01/1',CERTIFIED=cert,
      VERIFIED=dict(rational=a,opening=b,cuts=v['frontier']['cuts'],tree_certificate=v['orbits']['all'],
         support_rank=c['weighted'],terminal=z,paired_probes=du,previous_series_T=[q['gate_T'] for q in v['series']['weighted_ports']],
         groups=groups,receipts={f:digest(paths[t]) for f,t in checks.items()}),
      PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
          official_run=False,upload=False,tariffs=hyp['span'],max_Q=hyp['tree']['max_Q_at_zero_T'],
          cartier_persistent=w,limits=[
          'Gate probes use supplied projected input. No gate cost assigned to the required reversible D,N to Z producer.',
          'Dual tests have two algebraic XOR interfaces and physical phase probes only.',
          'Tree bounds cover complete affine readout of one side on the stated domain.',
          'No guarantee on private salts or upstream directed failures.']),
      replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
