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
    ref=read(lab/'s3_scalar_02/RESULTS.json')
    assert digest(lab/'s3_scalar_02/RESULTS.json')=='27e813cf15a0714baa27a6ba499b230df7fe24de5c266ed56cf888f9c7a48897'
    assert cert==ref['CERTIFIED']
    checks={'coords':'coordinates','kernel34':'kernel','supplement':'supplement','fan34':'fan',
            'select34':'select','fused34':'fused','slices34':'slices','joint_bound34':'joint_bound'}
    paths={t:ROOT/'receipts'/(t+'.json') for t in checks.values()}
    assert sorted(paths.values())==sorted((ROOT/'receipts').glob('*.json'))
    v={k:read(p)['VERIFIED'] for k,p in paths.items()}
    hyp={k:read(p)['PROJECTED'] for k,p in paths.items()}
    assert all(not x['build'] and x['net_saving'] is None for x in hyp.values())
    g=v['coordinates']['groups']
    assert [g[k]['passed'] for k in ('weighted','directed','historical')]==[102400,590,14]
    assert g['directed']['loaded']==664
    assert min(g['weighted']['drop_fails'])==16 and max(g['weighted']['drop_fails'])==32
    assert sum(g['weighted']['drop_fails'])==268
    assert v['kernel']['rank']==9 and v['kernel']['distinct_K']
    assert not v['kernel']['distribution_membership_claim']
    witnesses=v['supplement']['witnesses']
    assert [w['rank'] for w in witnesses]==list(range(5,11))
    for w in witnesses:
        assert w['rank_plus_five']==w['final_output_rank_after_root']==10
        assert w['rank_congruence']+1==w['rank'] and w['all_pivots_pass']
    assert witnesses[0]['rank_plus_four']==9 and not witnesses[1]['zero_r']
    def inspect(a,n,T):
        assert a['rows']==n and a['peak_Q']==889
        assert a['failed_values']==a['failed_phases']==a['unclean_scratch']==0
        assert (a['HMR_forward']+a['HMR_return'])*n==a['sign_lane_pairs']
        assert a['forward_T']+a['return_T']==a['charged_local_T']==T
    for name,n in [('gate',103004),('synthetic',212)]:inspect(v['fan'][name],n,5619)
    assert v['fan']['extra_T']==0
    assert v['fan']['gate']['source_sha']==ref['VERIFIED']['transport']['gate']['source_sha']
    for name,n in [('gate',103004),('synthetic',102400)]:
        u=v['select'][name]
        inspect(u,n,3387)
        t=v['fused']['real' if name=='gate' else name]
        assert t['patterns']==u['forced_patterns'] and t['unguarded_loss']==u['unguarded_loss']
        z=t['programs']
        for k,m in [('separate',4575),('eager',3468),('chain',3180)]:
            inspect(z[k],n,m)
            assert z[k]['source_sha']==u['source_sha']
        assert z['eager']['result_sha']==z['separate']['result_sha']!=z['chain']['result_sha']
        assert t['matched_delta']==1107
        if name=='synthetic':
            assert t['patterns']==[12800]*8 and t['unguarded_loss']==89600
            assert z['eager']['skip_failed_lanes']==z['chain']['skip_failed_lanes']==56
    m,items=members()
    assert set(m)=={'max_seam','max_inplace'} and all(a['byte_identical'] for a in items.values())
    ci=m['max_inplace'];cl=m['max_seam']
    assert ci['local_pair_old']==5151 and ci['local_pair_new']==5058 and ci['peak_Q_local']==889
    assert ci['local_delta_static_T']==-93 and ci['HMR_open_end']==0
    assert cl['matched_both_legs']==824032 and cl['different_original_heads']==8
    assert cl['with_controls_static_maxima']['common_with_controls_native_services']==-656
    assert cl['with_controls_static_maxima']['common_with_controls_free_services']==4559
    assert not any(read(ROOT/'max_inplace/receipt.json')['VERIFIED']['error_counts'].values())
    assert v['joint_bound']['distinct_CRT_restrictions']==247
    block=hyp['joint_bound']['models']
    assert block['base']['best']['both']==ci['extended_local_pairs']['best']==28752
    assert block['base']['all_streamed']['both']==ci['extended_local_pairs']['all']==32808
    assert [d['best']['saving_ceiling_T'] for d in block.values()]==[93,4597,6456]
    assert block['joint']['best_conditional_score_floor_B']>300
    # Insertion cost of the new computed projection into the R33 optimistic
    # arithmetic only. Deduct the three replaced B calls, not the A or r calls.
    before=read(lab/'s3_scalar_02/receipts/response.json')['PROJECTED']['arithmetic_only']['4']
    assert before['credit_before_storage']==792
    others=4*before['arithmetic']-3*99*4
    scenarios={key:dict(cost_without_other_storage_T=others+x['charged_local_T'],
                        delta_vs_original_T=others+x['charged_local_T']-4*before['base_per_row_direction'])
               for key,x in v['fused']['real']['programs'].items()}
    assert scenarios['eager']['delta_vs_original_T']==1488 and scenarios['chain']['delta_vs_original_T']==1200
    return dict(schema='s3_transport_01/1',CERTIFIED=cert,
        VERIFIED=dict(coordinates=g,kernel=v['kernel'],rank_witnesses=witnesses,
            additional_word=v['fan'],in_place=v['select'],fused=v['fused'],
            binary_rank=v['joint_bound']['rank_floor_two'],inplace_member=ci,
            seam_words=dict(both=cl['matched_both_legs'],exceptions=cl['different_original_heads']),
            receipts={f:digest(paths[t]) for f,t in checks.items()}),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
            official_run=False,upload=False,subfields=hyp['slices']['menus'],models=block,
            insertion=scenarios,static_ceiling_seam=cl['with_controls_static_maxima'],
            target_S3=ref['PROJECTED']['target_S3'],limits=[
            'Insertion grants all other storage and assumes no recovery elsewhere. No matched saving for the full program.',
            'The 93 T local change is the earlier BRIDGE column with a new return test. Count it once.',
            'The binary bound assumes depth-one independent stage outputs and the entire local input space.',
            'The full weighted cohort reached this interface. The upstream model rejects 74 directed cases.']),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
