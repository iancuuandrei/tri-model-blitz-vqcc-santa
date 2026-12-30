# SPDX-License-Identifier: Apache-2.0
"""Create or verify an immutable snapshot of the measured chair programs."""
from local8 import *
def collect():
    check7()
    cert=read(OLD7/'RESULTS.json')['CERTIFIED']
    gate=rec8('handoff_budget')
    tests=gate['VERIFIED']['mixed_gate_sections']
    projected=gate['PROJECTED']
    rows=rec8('remask')['VERIFIED']
    assert [tests[k]['total_T'] for k in ('routed','units','remask')]==[167578,148078,146232]
    assert rows['summary']['signs']==1720577976 and rows['summary']['all_local_closed_T']==146232
    assert cert['official_score']==306231705417.759
    assert tests['remask']['local_peak']==889
    assert projected['build'] is False and projected['net_saving'] is None
    assert abs(projected['limits']['285']['all_missing_with_Chien_kept']-112518.4250819399)<1e-8
    costs=read(HERE8/'max_cost'/'receipt.json')
    assert costs['PROJECTED']['control_models']['controller_extra_raw_joined_to_entry_chart_both']==5153
    assert gate['VERIFIED']['same_ports']['unjoined_local_drop_T']==6916
    support=rec8('aliases')['VERIFIED']
    assert support['stress']['degree_scale_pairs']==2542995
    assert [t['old_equal'] for t in support['valid_witnesses']]==[True]*5+[False]
    assert all(t['different_slots'] for t in support['valid_witnesses'])
    jump=rec8('jump2')['VERIFIED']
    for name,r in jump['cohorts'].items():
        assert r['hashes']['pk']==rows['terminal'][name]['pk']
        assert r['failed']==0
    assert jump['cohorts']['weighted']['stats']['block_jump_2']==254
    assert jump['cohorts']['weighted']['stats']['jump_2']==731
    for name,t in rows['sites'].items():
        assert t['proj_f']['input_sha']==t['proj_b']['output_sha']
        assert t['piv_f']['control_sha']==t['piv_b']['control_sha'] if 'control_sha' in t['piv_f'] else all(t['piv_f']['steps'][k]['control_sha']==t['piv_b']['steps'][k]['control_sha'] for k in t['piv_f']['steps'])
        for key in ('proj_f','proj_b','piv_f','piv_b'):
            row=t[key]
            assert row['HMR']*103078==row['sign_lane_pairs'] and row['peak_Q']<=889
            assert not (row['failed_values'] or row['failed_phases'] or row['unclean_scratch'])
    names='pool64 padded routed units remask aliases jump2 budget handoff_budget'.split()
    proofs={}
    for k in names:
        pp=rec8(k)['PROJECTED']
        assert pp['build'] is False and pp['net_saving'] is None
        proofs[k]=digest(HERE8/'receipts'/(k+'.json'))
    members=read(HERE8/'COUNCIL.json')
    reports={}
    for tag,r in members.items():
        if not r['replayed']:continue
        assert r['status']=='delivered'
        assert (r['executed_model'],r['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=HERE8/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==r[key]
        for x in [read(folder/'receipt.json')['PROJECTED'],read(folder/'handoff.json')]:
            assert x['build'] is False and x['net_saving'] is None
        reports[tag]=dict(report=tag+'/REPORT.md',**r)
    return dict(schema='free_width_arch_08/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=dict(weighted=102400,historical=14,directed=664),
            local_programs=tests,local_comparison=gate['VERIFIED']['same_ports'],selected=rows['summary'],
            word_recurrence=jump,degree_code_stress=support['stress'],checksums=proofs),
        PROJECTED=projected,replayed=reports,
        decision=dict(competition_build=False,official_reverification=False,upload=False,net_saving=None,new_score=None))
if __name__=='__main__':
    dest=HERE8/'RESULTS.json'
    doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['checksums']),'central programs,',len(doc['replayed']),'member replays',flush=True)
