# SPDX-License-Identifier: Apache-2.0
"""Join only matching interfaces. Read local receipts, never a submission or a verifier."""
from pathlib import Path
import hashlib,json,sys
home=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def zero(x):
    for k in ('value_errors','phase_errors','restoration_errors','unpaid_HMR','bit_value_errors','unrestored_clean_wires','unpaid','errors'):
        if k in x:assert x[k]==0,(k,x[k])
    if 'peak_RSS_bytes' in x:assert 0<x['peak_RSS_bytes']<400_000_000
def check_cost(p):
    o=p.get('ops',p.get('quantum_ops'))
    assert p['T']==sum(o.get(k,0) for k in ('CCX','CCZ','CSWAP'))
    assert 0<p.get('Q',p.get('peak_Q'))<=876
    zero(p)
def make():
    old=read(home.parent.parent/'dqi_astra76_grandfusion_q889'/'RESULTS.json')
    r6=home.parent/'pair_council_06'
    previous=read(r6/'RESULTS.json')
    certified=previous['CERTIFIED']
    assert old['status']=='PASS' and old['Q']==certified['Q']==889 and old['static_T']==325796
    assert old['official_mean_T']==certified['charged_mean_T']
    assert round(old['official_mean_score']/1e9,9)==certified['score_B']==306.231705418
    assert old['official']['verified_shots']==307200 and old['official']['passes']==3
    assert old['sha256']==certified['sha256']=='cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6'
    rate=previous['PROJECTED']['R0'];cap=290e9/(876**2*rate)
    assert abs(cap-317236.4320781094)<1e-6
    tower=read(r6/'receipts'/'tower.json')['VERIFIED']
    names='pencil phase unit transpose close fused weighted series7 combined radical tag_witness compact thin sites locator9 packed6 stairs monic7'.split()
    members='astra_h astra_crt astra_tower astra_joint neon_h neon_tower neon_joint gemini_workspace gemini_projection gemini_dual synthesis'.split()
    files=[home/'receipts'/f'{n}.json' for n in names]+[home/n/'receipt.json' for n in members]
    hashes={p.relative_to(home).as_posix():digest(p) for p in files}
    tests={n:read(home/'receipts'/f'{n}.json')['VERIFIED'] for n in names}
    raw={n:read(home/n/'receipt.json') for n in members}
    m={n:t.get("VERIFIED",t) for n,t in raw.items()}
    for n,z in tests.items():
        zero(z)
        if n!='tag_witness':assert z['weighted']==102400
    for n in members:
        assert (home/n/'handoff.json').is_file() and (home/n/'REPORT.md').is_file()
        zero(raw[n]);zero(m[n])
    for n,h in m['synthesis']['accounting']['chair_receipt_sha256'].items():assert h==hashes[f'receipts/{n}.json']
    for n,h in raw['neon_h']['file_sha256'].items():
        assert n.endswith('.py') and Path(n).name==n and h==digest(home/'neon_h'/n)
    p=tests['pencil'];st=tests['stairs'];mono=tests['monic7'];ni=m['neon_h'];neon=m['neon_tower']
    assert p['sha_pairs']==tower['sha_pairs']==neon['reference_hashes']['sha_pairs']
    assert p['sha_input']==st['sha_input']==mono['sha_input']==tests['close']['moments_sha']==tests['transpose']['moments_sha']
    for key in ['sha_h6','sha_h9']:
        assert tower[key]==neon['reference_hashes'][key]==m['astra_tower'][key]==m['neon_joint']['hankel_spectral_and_direct_h9'][key+'_ref']
    assert tower['sha_h9']==st['sha_h9']==p['sha_h9']==tests['thin']['ports'][0]['output_sha']
    for a,b in zip(st['hist'],p['hist'],strict=True):
        assert a['samples']==b['shots']==sum(a['tests'].values())==sum(a['missing_scalars'].values())
        assert a['zero_sums']==b['groups_with_zero_sum'] and a['groups']==b['groups_by_real_degree']
        assert max(map(int,a['tests']))<=43 and max(map(int,a['missing_scalars']))<=26
    assert m['synthesis']['staircase']['max_column_tests']==43 and m['synthesis']['staircase']['errors']==0
    assert m['synthesis']['parity_pair']['witness_sha256']==m['gemini_projection']['theorem1_deg35_witness_q64']['witness_sha256']
    assert m['gemini_dual']['cases_tested']['errors']==0 and m['gemini_dual']['cases_tested']['total_h6_instances']==818
    assert m['astra_joint']['odd_gate']['T_forward']==1470 and m['astra_joint']['odd_gate']['value_or_restore_errors']==0
    assert m['gemini_workspace']['suite3_gate_verified_r35_Q876']['forward']['T']==305493
    assert m['astra_crt']['hybrid_forward_inverse_errors']==0
    assert len(set(m['astra_crt']['quadratic_constants']))==35
    assert m['astra_crt']['quadratic_constants'][:4]==tests['unit']['quadratic_constants']==tests['close']['quadratic_constants']
    nd=tests['unit']['sha_input']
    assert nd==tests['thin']['ports'][0]['input_sha']==tests['sites']['sha_input']==tests['locator9']['sha_input']==mono['sha_output']
    assert tests['unit']['sha_output']==tests['close']['pair_sha']==tests['fused']['sha_output']==tests['thin']['ports'][1]['input_sha']
    assert tests['thin']['per_input_products']==sum(tests['thin']['split_grid_products'])==595
    for n in ['unit','transpose','fused','radical','compact','locator9']:
        z=tests[n];N=z['weighted']+z['directed']
        for k in ['forward','inverse']+(['expand','contract'] if n=='compact' else []):
            q=z[k];check_cost(q)
            assert q['HMR_lanes_checked']==q['ops']['HMR']*N
        assert z['T_both']==z['forward']['T']+z['inverse']['T']
    check_cost(tests['sites']['operations'])
    assert tests['tag_witness']['ordered_collisions']==tests['compact']['ordered_collisions_separated']==240
    assert tests['fused']['local_difference_T']==tests['fused']['separate_T_both']-tests['fused']['T_both']==7896
    ah=tests['series7'];h=ah['program_each'];check_cost(h)
    assert h['T']==753334 and h['ops']['HMR']==h['ops']['signs_checked']==69930
    assert ah['common']==m['astra_h']['cohorts']['shared']
    for k,v in ah['common'].items():assert v==ni['common_cohort'][k]
    assert ah['old_T_each']==m['astra_h']['ND_each_direction']['T']==780350
    assert ah['saved_T_both']==2*(ah['old_T_each']-h['T'])==54032
    assert 42*sum(g['shared'] for g in ah['field_products'])==h['categories']['series.rank']['CCX']==488796
    assert 2*(ah['weighted']+ah['directed'])*h['ops']['HMR']==ah['HMR_both_all_samples']
    bits=ni['bit_level_circuits'];merge=bits['horner_merge_monic_bit'];zero(merge)
    assert merge['cases_verified']==102616 and bits['dc_series_inv_bit_root']['cases_verified']==176
    assert ni['word_level_end_to_end_BlockH']['history_free_inverse_errors']==ni['word_level_end_to_end_BlockH']['forward_errors']==0
    assert mono['root_cut']==8 and mono['sha_common_cf']==ni['common_cohort']['cf_sha256']
    for d in ['forward','inverse']:
        o=merge['ops_'+d]
        assert o['CCX']+o['CSWAP']==merge['T_'+d]
    assert (merge['HMR_forward']+merge['HMR_inverse'])*102400==merge['weighted_HMR_signs_checked']
    model=raw['neon_h']['PROJECTED']['BlockH_monic_SPLIT_MONIC_Q876']
    assert model['series_T']==sum(v for k,v in model['series_breakdown'].items() if k!='total')
    cost=merge['T_forward']+merge['T_inverse']
    alt=model['total_ND_T_fwd']+model['total_ND_T_inv']
    assert alt==cost+2*model['series_T']==991302
    ast=m['astra_tower']['combined'];sc=ast['scope']['weighted']
    assert sc['full_h9_matches']+sc['partial_only']==102400 and sc['partial_only']==8138
    for d in ['forward','inverse']:zero(ast[d]);check_cost(ast[d])
    via=tests['combined'];direct=tests['packed6'];ph=tests['phase']
    assert ph['sha_common']==tower['sha_common']==ah['common']['pair_sha256']==neon['suite4_phase_e2e']['sha_common']
    assert via['nd_common_sha']==direct['nd_common_sha']==mono['sha_common_nd']
    assert via['h6_common_sha']==direct['h6_common_sha']
    assert via['sha_subset_h9']==ph['sha_subset_h9']==direct['sha_subset_h9']!=tests['weighted']['sha_subset_h9']
    assert ph['ledger']==via['ledger']==tests['weighted']['ledger']
    for name in ['phase','weighted','combined','packed6']:
        t=tests[name];l=t['ledger'];check_cost(l)
        assert t['sha_moments']==ah['common']['initial_sha256'] and t['sha_common']==tower['sha_common']
        assert t['cohorts']==ph['cohorts'] and t['negative_phase_shots']==51168 and t['directed']==40
        assert t['HMR_coefficients_weighted']==l['HMR_per_shot']*102400==l['quantum_ops']['HMR']*102400
        if name in ['combined','packed6']:
            assert t['known_both_T']==2*h['T']+l['T']
            assert t['HMR_all_priced_weighted']==102400*(2*h['ops']['HMR']+l['HMR_per_shot'])
    a=neon['suite4_phase_e2e'];zero(a);ov=a['ledger']
    assert neon['suite3_full35']['rows_verified']==116993
    l=direct['ledger'];tail6=l['T'];tail9=ph['ledger']['T']
    assert tail6==sum(l[k] for k in ['down_T','rebuild_T','phase_T','up_T'])==269718
    assert ov['T_total']==272365 and ov['T_total']-tail6==997+1031+1722-1103==2647
    assert l['phase_T']==ov['T_phase']==ph['ledger']['phase_T'] and l['delayed_across_phase']==34
    assert l['packing_boundary']==750 and l['Q']==ph['ledger']['Q']==876 and tail9==65381
    assert cost+tail9==366283 and cost+tail9>cap
    def budget(t):return dict(known_T=t,strict_remaining_T=cap-t,integer_room_T=int(cap-t) if t<cap else None)
    v=dict(scope="Local field references and reversible gate fragments only. Separate compatible paths, shared samples counted once.",
        weighted=102400,directed_phase=40,directed_word=14593,negative_weighted=51168,
        matched=dict(S=via['sha_moments'],ND=via['nd_common_sha'],CF=mono['sha_common_cf'],h6=via['h6_common_sha'],h9=via['sha_subset_h9']),
        whole_word_cohort=dict(count=116993,S=p['sha_input'],ND=nd,h9=st['sha_h9'],peak_tests=[max(map(int,a['tests'])) for a in st['hist']],
            peak_missing=[max(map(int,a['missing_scalars'])) for a in st['hist']],cancellations=[a['zero_sums'] for a in st['hist']],
            split_at=mono['root_cut'],value_errors=0,restoration_errors=0),
        H_astra=dict(T_each=h['T'],Q=h['peak_Q'],old_T_each=ah['old_T_each'],saved_T_both=ah['saved_T_both'],HMR_each=h['ops']['HMR']),
        H_neon_monic_merge_only=dict(T_forward=merge['T_forward'],T_inverse=merge['T_inverse'],Q=merge['peak_Q'],samples=merge['cases_verified'],with_h9_tail_T=cost+tail9),
        h6_direct=dict(T_both=tail6,Q=l['Q'],initial_T=ov['T_total'],saved_T=ov['T_total']-tail6,HMR_each=l['HMR_per_shot'],classical_bits_during_phase=l['phase_classical_bits_with_held']),
        h6_partial=dict(T_forward=ast['forward']['T'],T_inverse=ast['inverse']['T'],partial_only=sc['partial_only']),
        H_and_h9=dict(priced_T=via['known_both_T'],HMR_weighted=via['HMR_all_priced_weighted'],missing='ND to h9 and inverse'),
        H_and_h6=dict(priced_T=direct['known_both_T'],HMR_weighted=direct['HMR_all_priced_weighted'],missing='ND to h6 and inverse'),
        adapters={k:dict(T_each=tests[k]['forward']['T'],Q=tests[k]['forward']['Q']) for k in ['compact','radical','unit','transpose','fused','locator9']},
        tag_pairs=240,compact_expansion_T_each=tests['compact']['expand']['T'],first_fold_probes_T=tests['sites']['operations']['T'],
        receipt_sha256=hashes,chair_receipt_RSS_max_bytes=max(z['peak_RSS_bytes'] for z in tests.values()))
    proj=dict(goal_B=290,R0=rate,Q_if_held=876,strict_cap_T=cap,full_T=None,full_peak_Q=None,full_score_B=None,
        for_S_to_h9_and_inverse=budget(tail9),for_S_to_h6_and_inverse=budget(tail6),
        blockH_model=dict(T_forward=model['total_ND_T_fwd'],T_inverse=model['total_ND_T_inv'],H_total=alt,
            with_h9_tail_missing_transfer=alt+tail9,with_packed_h6_tail_missing_transfer=alt+tail6),
        thin_arithmetic_only_T_forward=595*42,verified_net_saving_vs_76=None,build=False,official_run=False,upload=False)
    return dict(CERTIFIED=certified,VERIFIED=v,PROJECTED=proj)
if __name__=="__main__":
    report=make();path=home/'RESULTS.json'
    if '--check' in sys.argv:assert read(path)==report
    else:path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print("VERIFIED joined receipts",len(report['VERIFIED']['receipt_sha256']),"h6 and h9",report['VERIFIED']['H_and_h6']['priced_T'],report['VERIFIED']['H_and_h9']['priced_T'])
