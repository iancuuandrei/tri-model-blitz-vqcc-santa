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
    ref=read(lab/'phase_direct_01/RESULTS.json')
    assert digest(lab/'phase_direct_01/RESULTS.json')=='95b909d75e715be8044f0509ab728488db860e6c899fe303d81c06502c5ab161'
    assert cert==ref['CERTIFIED']
    checks=dict(archive36='census',geometry36='geometry',site36='sites',cyclic36='cyclic',
        cascade36='cascade',logical36='logical',short36='shortened',live36='live',wide36='wide',
        edges36='edges',join36='join',tail36='tail',planes36='planes',anchor36='anchor',
        delayed36='delayed',narrow36='narrow',chain36='chain',synth36='synthesis',reverse36='reverse',
        routes36='routes',abi36='abi',gate36='gate',rechart36='chart',orbit13='orbit13',slices13='slices13',
        pivot36='pivot36',transpose36='transpose36',forced36='forced36',pairs36='pairs36',dual36='dual36',witness36='witness36',bridge36='bridge36',collision36='collision36',sentinel36='sentinel36',paired36='paired36',fixed36='fixed36',frob36='frob36',frobdetail36='frobdetail36',
        frobex36='frobex36',folded36='folded36',lifts36='lifts36',control36='control36',asym36='asym36')
    paths={k:ROOT/'receipts'/(k+'.json') for k in checks.values()}
    assert sorted(paths.values())==sorted((ROOT/'receipts').glob('*.json'))
    v={k:read(p)['VERIFIED'] for k,p in paths.items()}
    hyp={k:read(p)['PROJECTED'] for k,p in paths.items()}
    assert all(not w['build'] and not w['upload'] and w['net_saving'] is None for w in hyp.values())
    mem,replayed=members()
    assert len(mem)==5 and all(x['byte_identical'] and x['executed_model']=='gemini-4-neon-xhigh' for x in replayed.values())
    m12=mem['neon_mul12'];m24=mem['neon_mul24']['verified'];mp=mem['neon_phase']['verified']
    assert m12['best_rank_achieved']==42 and m12['best_certificate_144_checks']==144
    assert m24['best_rank']==99 and m24['basis_pairs_checked']==576 and m24['mismatches']==0
    assert (mp['pair25_best_ccz_norm15'],mp['paired62_best_ccz'],mp['pair70_best_ccz'])==(25,62,70)
    for k,file in [('neon_mul12','mul12_search.cpp'),('neon_mul24','mul24_meta.cpp'),('neon_phase','cubic_cp_search.cpp')]:
        h=digest(ROOT/k/file)
        assert h in (ROOT/k/'receipt.json').read_text() or h in (ROOT/k/'handoff.json').read_text()
        replayed[k]['compiled_source_sha256']=h
    b=mem['neon_decode'];a=mem['neon_weights']
    assert b['word_verified_rows']==103078 and b['weighted_rows_bm_ok']==102400
    assert a['weighted_roots_verified']==3178965 and a['track6_deriv_free_weighted_shot_failures']==102400
    assert v['census']['active_after_jet12']==2931 and v['census']['active_after_jet24']==523
    assert v['geometry']['strict_improvement_minimum_quotient_rank']==5
    assert v['geometry']['strict_improvement_minimum_outside_terms']==11
    assert v['logical']['verified_witnesses']==2048 and v['logical']['failures']==0
    assert [t['ix'] for t in v['shortened']['candidates']]==[39,304]
    assert v['join']['live']['(15, 12)']==3 and v['join']['tested']==4911
    assert v['delayed']['best']['late_dimension']==4
    W=v['wide'];H=v['narrow'];E=v['reverse'];J=v['chain']
    assert W['core']['peak']==16 and W['full']['T']==54 and W['port']['errors']==0
    assert W['port']['rows']==H['port']['inputs']==J['observed']['inputs']==103004
    assert H['port']['output']==H['reference_port']['output']==E['slots'][0]['output_sha256']
    assert H['port']['T']==109 and H['reference_port']['T']==113 and H['core']['T']==15
    assert H['core']['peak']==12 and J['universal']['truth_rank']==63
    assert H['port']['errors']==0 and len(H['negative'])==len(J['negative'])==2
    assert v['synthesis']['invalid']==42419 and E['invalid']==0 and E['heads']==3399132
    assert E['zero']==131317 and E['local_static_saving']==132
    assert all(t['errors']==0 and t['T']==109 and t['peak']==48 for t in E['slots'])
    R=v['routes'];G=v['gate'];A=v['abi']
    assert all(t['unmatched']==0 for t in R['groups'].values()) and len(R['routes'])==147
    assert G['peak']==889 and G['subprograms']==166
    assert G['change']==A['local_savings'] and G['raw']-G['new_raw']==sum(G['change'].values())==664
    assert hyp['gate']['emission_threshold_met'] and hyp['gate']['isolated_margin_after_guard_and_lost_cache']==654.5
    assert all(t['peak']<=889 for t in G['stages'])
    q=ROOT/'QUALIFICATION.json'
    result=read(q) if q.exists() else None
    if result:
        assert result['upload'] is False
        assert result['source_sha256']==digest(ROOT/'source36b.zip')
    chart=v['chart']
    assert chart['groups']['weighted']['sign_checks']==177049600
    assert chart['groups']['weighted']['s3_singular']==0
    assert chart['proof']['power']==9 and all(f['fixed'] for f in chart['proof']['regressions'])
    p=ROOT/'QUALIFICATION_C.json'
    corrected=read(p) if p.exists() else None
    if corrected:
        assert corrected['upload'] is False
        assert corrected['source_sha256']==digest(ROOT/'source36c.zip')
        assert corrected['result']['Q']==889
    o,l=v['orbit13'],v['slices13']
    assert o['witness']==[] and o['checked_basis_pairs']==1584 and len(o['rows'])==3
    assert all(t['pairs']==1289925 and t['separating_signatures']==0 for t in o['rows'])
    assert (l['survivors'],l['selector'],l['second_min'])==([530],2567,32760)
    pvt=v['pivot36']; tr=v['transpose36'];forced=v['forced36'];pair=v['pairs36'];dual=v['dual36'];obs=v['witness36']
    assert pvt['flags']==[25] and pvt['full_ratio'] and not any(pvt[k] for k in ('original_ratio','only_synthesis','only_prefix_and_terminal'))
    assert pvt['restored_heads']==33 and pvt['conversion']=='ok'
    assert tr['groups']['weighted']['new_ok']==102400 and tr['groups']['directed']['new_ok']==662
    assert all(not x['new_identity_errors'] for x in tr['groups'].values())
    assert forced['trials']==forced['old_orientation_rejected']==forced['converted']==forced['exact_restoration']==128
    assert all(sum(x['slot']==s for x in forced['witnesses'])==8 for s in range(1,33,2))
    assert pair['inputs']==103206 and pair['extra_T_both']==14592 and pair['head_mask_bit_checks']==79262208
    assert pair['probe']['deferred_heads']==42419 and pair['isolated_inverse_signs']==994080192
    assert pair['probe']['oriented_nonzero']==130 and pair['all_head_masks_equal'] and pair['clean_local_return']
    assert dual['total']==103208 and dual['transposed']=={'4':1,'6':1}
    assert obs['amplitude_checks']==16380 and obs['phase_errors']==obs['amplitude_errors']==0
    assert all(x['old_phase']==x['fixed_phase']!=x['changed_mask'] for x in obs['observed'])
    clash=v['collision36']['all_words'];coded=v['sentinel36'];extra=v['bridge36']
    assert extra['tested']==1664 and len(extra['rows'])==13
    assert clash['heads_equal']==3 and clash['suffix_equal']==64 and clash['carry_equal']
    assert clash['checked_output_amplitudes']==8190 and clash['minimum_control_bits']==1
    assert coded['total']['rows']==1651360 and coded['total']['tested']==103210
    assert coded['first_pair'][0][1]==[0,0] and coded['first_pair'][1][1]==[1,0]
    pairs13=v['paired36'];fixed13=v['fixed36']
    assert not pairs13['witnesses'] and not fixed13['witnesses']
    assert [r['r'] for r in pairs13['rows']]==[r['r'] for r in fixed13['rows']]==list(range(1,11))
    assert all(r['first_pairs']==r['first_quartets']==0 and r['intersections']==17033 for r in pairs13['rows'])
    assert all(r['hit2']==r['hit4']==0 and r['lines']==81478 for r in fixed13['rows'])
    assert pairs13['cpp_sha']==fixed13['shared']==digest(ROOT/'chair/paired36.cpp')
    assert fixed13['cpp_sha']==digest(ROOT/'chair/fixed36.cpp')
    fr,fd,fe,fold=[v[t] for t in ['frob36','frobdetail36','frobex36','folded36']]
    assert not fr['witness'] and len(fd['witness'])==45 and not fe['witness']
    assert [r['sets'] for r in fr['rows']]==[1,335,55945,6209895]
    assert [r['relaxed'] for r in fr['rows']]==[0,0,0,22]
    assert [r['count'] for r in fe['rows']]==[0,0,0,0,0,2,14,6209879]
    assert all(r['extra']==0 for r in fe['small']) and len(fe['small'])==2
    assert fold['inputs']==pair['inputs'] and fold['probe']==pair['probe']
    assert fold['isolated_inverse_signs']==pair['isolated_inverse_signs']
    assert fold['wrong_if_ordinary_head']==130 and fold['extra_T_both']==3312
    assert fold['held_control_peak']==890 and fold['oriented_flags']==1651296
    followup=read(ROOT/'FOLLOWUP.json')
    assert len(followup)==4 and all(r['executedModel']=='gemini-4-neon-xhigh' and r['status']=='completed' for r in followup)
    field=v['lifts36'];positive=v['control36'];asym=v['asym36']
    assert field['counts']['completions']==181723476 and not field['witnesses']
    assert field['counts']['families']==2712 and positive['basis']==144 and positive['positive_length']==45
    assert asym['counts']['tested']==1250823488 and not asym['witnesses'] and asym['counts']['filtered']==0
    assert all(digest(ROOT/'chair'/k)==s for k,s in field['dependencies'].items())
    audits={}
    for folder,label in [('candidate','b'),('cmain','c')]:
        root=ROOT/folder
        meta=read(root/'receipts/resources55.json')
        assert meta['static_T']==325132 and meta['Q']==889 and meta['num_bits']==97517
        assert meta['highest_index']==97516 and not meta['Z_POW'] and meta['disjoint']
        path=root/'receipts'/meta['sha256'][:16]
        eng=read(path/'engine.json')
        assert eng['verified_shots']==512000 and not eng['phase_errors'] and eng['value_errors']==(3 if label=='b' else 1)
        assert all(e['circuit_sha256']==meta['sha256'] and e['verified_shots']==102400 for e in eng['draws'])
        old=read(root/'receipts'/('replay-'+meta['sha256'][:16]+'.json'))
        assert old['target']==meta['sha256'] and old['shots']==4352
        assert not any(x['failed_phase_lanes'] or x['failed_value_lanes'] for x in old['cases'])
        all_bad=[]
        for i in range(5):
            data=read(path/('engine-'+str(i)+'.json'))
            assert data['workers']==2 and all(data[k]==v0 for k,v0 in eng['draws'][i].items())
            for f in data.get('failed_batches',[]):
                for lane in f['value']+f['phase']:all_bad.append((f['index'],lane))
        assert sorted(all_bad)==sorted((x['batch'],x['lane']) for x in obs['observed'] if x['source']==meta['sha256'])
        audits[label]=dict(resources=meta,native=eng,historical=old['shots'],zero_error_qualified=False,upload=False)
    reg=read(ROOT/'cmain/receipts/regressions36.json')
    assert reg['trials']==768 and reg['failed']==0 and reg['new_digest']==audits['c']['resources']['sha256']
    audits['c']['new_regression']=reg
    recap=ROOT/'RECONCILE.json'
    measured=read(recap) if recap.exists() else None
    if measured:
        for tag,item in [('b',result),('c',corrected)]:
            check=measured[tag]['VERIFIED']
            assert item and check['score']==item['official']['mean_score']
            assert check['mean_T']==item['official']['mean_T']
            assert check['binary_sha256']==item['result']['sha256']
            assert check['status']==item['status']=='REJECTED'
    return dict(schema='binary_divsteps_01/4',CERTIFIED=cert,measurement=measured,
      VERIFIED=dict(chart=chart,builds=audits,followup=followup,
        frobenius=dict(sets=fr['representative_sets'],min_stable=45,minimum_witness=fd['witness'],deficits=fe['rows'],fourth_power=field['counts'],control=positive,asymmetric=asym['counts']),
        cyclic_13=dict(representatives=o['classes'],tested=o['rows'],residual_classes=l['scaled_classes'],minimum_with_two_orbits=42,paired_four_orbits=[pairs13,fixed13]),
        local_repair=dict(pivot=pvt,transpose=tr['groups'],forced=forced['trials'],interface=pair,pack=dual,actual_errors=obs,further_cases=extra,collision=clash,sentinel=coded,folded=fold),
        chart_source_sha256=digest(ROOT/'source36c.zip'),receipts={f:digest(paths[t])for f,t in checks.items()},source_sha256=digest(ROOT/'source36b.zip'),
        multiplier_sites=[2931,523],min_symmetric_outside=[11,5],candidate_basis_tests=[144,576],
        order_three_extensions=v['edges']['levels'],fixed_dags=v['join']['live'],
        wide=dict(AND=14,core=W['core'],parent=W['port']),inplace=dict(AND=15,core=H['core'],parent=H['port'],universal=J['universal']),
        S2_return=dict(groups=E['accepted'],rows=E['heads'],zeros=E['zero'],sign_checks=E['phase_checks'],
                       invalid=E['invalid'],saving=E['local_static_saving']),
        routes=dict(groups=R['groups'],sign_checks=R['sign_checks'],controller_records=A['controller']['records']),
        emitted_to_counter_only=dict(raw=G['new_raw'],peak=G['peak'],saving=G['change'],changed=G['subprograms'],
             old_raw=G['raw'],mask_groups=G['controller']['peak_seven_mask_groups']),
        independent=dict(distinct_42=m12['distinct_42_vertices'],rank24=m24['best_rank'],phase=mp,
          branch_recovery=b['word_verified_rows'],branch_counts=b['gate_verified_total_hmr_pairs'],
          no_derivative_failures=a['track6_deriv_free_weighted_shot_failures'])),
      PROJECTED=dict(pre_emission=hyp['gate'],unchanged_circuit_alternatives=hyp['census']['hypotheses'],
        fixed_BM_profile=[b['freeze35_brbm_mcap2_peak_Q'],b['freeze35_brbm_mcap2_70step_both_T']],
        upload=False,assumptions=['Each new circuit is tested on its own digest-derived samples.',
          'Discarded the forward-only S2 sampling proxy. Used the reverse direction.',
          'Only the 166 selected calls are replaced. No stacking with other ranks.',
          'The public change of chart moves, but does not shrink, the exceptional set.']),
      qualification_R36b=result,qualification_R36c=corrected,replayed=replayed)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
