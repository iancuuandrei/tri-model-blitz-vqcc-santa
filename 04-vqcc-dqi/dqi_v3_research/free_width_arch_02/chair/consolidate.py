# SPDX-License-Identifier: Apache-2.0
"""Freeze disjoint numerical claims and the actually returned council work."""
from base import *
from budget import archive
from assembly import verify_extra,EXTRA
from price2 import audit as prices
def council():
    roster=read(ROUND/'COUNCIL.json');assert len(roster)==8
    reports={};replayed=[];pending=[];unavailable=[]
    for name,v in roster.items():
        assert name.isidentifier()
        if v['status']=='pending':
            pending.append(name);continue
        if v['status']!='delivered':
            unavailable.append(name);continue
        f=ROUND/name
        assert (f/'REPORT.md').is_file()
        for item in ('receipt.json','handoff.json'):read(f/item)
        if v['replayed']:replayed.append(name)
        reports[name]=dict(scope=v['scope'],model=v['executed_model'],setting=v['setting'],
             script_sha256=digest(f/'check.py'),receipt_sha256=digest(f/'receipt.json'),
             report=name+'/REPORT.md',summary=v['summary'])
    return dict(requested=len(roster),delivered=list(reports),pending=pending,unavailable=unavailable,replayed=replayed,reports=reports)
def verify():
    receipt=ROUND/'receipts'
    old=archive();src=source();old_num=read(OLD/'RESULTS.json')
    assert old_num['CERTIFIED']==cert and cert['archive']==76
    root='sweep window compact unit pair adaptive hybrid price'.split()
    trials={tag:read(receipt/(tag+'.json')) for tag in root}
    ver={tag:x['VERIFIED'] for tag,x in trials.items()}
    est={tag:x['PROJECTED'] for tag,x in trials.items()}
    src_sha=sha(src)
    for k in root:
        a,b=ver[k],est[k]
        assert b['net_saving'] is None and b['build'] is False
        assert 0<a['peak_RSS_bytes']<400_000_000
        if k!='price':assert a['source_hash']==src_sha and (a['weighted'],a['historical'])==(102400,14)
    sw,win,comp,unit,pair,ad,hy=(ver[k] for k in root[:-1])
    for key,n in (('local',102414),('designed',664)):
        s,w,c,x=sw[key],win[key],comp[key],hy['trials'][key]
        assert n==s['rows']==w['rows']==c['rows']==x['rows']
        assert s['frame_sha']==w['frame_sha'] and s['final_DQ_sha']==w['final_DQ_sha']
        assert x['child_padded_sha']==c['child_padded_sha']==w['child_padded_sha']
        assert s['right_jumps']==w['right_jumps'] and s['cuts']==c['cuts']
        assert s['output_errors']==s['reverse_cut_errors']==s['restored_moment_errors']==0
        assert w['original_frame_errors']==w['child_pair_errors']==c['frame_errors']==c['child_pair_errors']==0
        assert x['phase_errors']==x['value_errors']==x['dirty_scratch']==x['inverse_word_errors']==0
        assert sum(x['degree_0_1_2'])==n
        a,b=x['start_gate'],x['end_gate']
        assert a['Q']==884 and b['Q']==875
        assert a['T_each']==1027 and b['T_each']==137 and x['total_isolated_T']==2328
        assert (a['HMR_both']+b['HMR_both'])*n==x['HMR_checks']==640*n
    assert hy['HMR_all']==(102414+664)*640
    assert sw['local']['padded_ND_sha']==read(OLD/'receipts'/'lifting.json')['VERIFIED']['merged_sha256']
    assert sw['local']['cuts']=={'18':102376,'17':38} and len(sw['designed']['cuts'])==19
    assert sw['local']['right_jumps']=={'1':1335387,'2':302}
    assert win['rank_witnesses'][-1]['truncated_current_rank']==1200
    assert win['rank_witnesses'][-1]['triple_rank']==1224
    for v in win['rank_witnesses']:assert v['triple_word_bits']==v['triple_rank']
    for z in [*unit['local'].values(),*unit['directed'].values(),*unit['synthetic']]:
        assert z['phase_errors']==z['value_errors']==z['dirty_scratch']==0
        assert z['forward_T']==z['return_T'] and z['peak_Q']==883 and z['HMR_coefficients']==z['HMR_both']*z['rows']
    assert unit['local']['18']['forward_T']==16426
    assert unit['local']['18']['larger_jump']+unit['local']['17']['larger_jump']==57
    assert est['unit']['cost_regular_path_separate_T']==305848
    for name,z in ad['trials'].items():
        y=pair['trials'][name]
        assert z['input_sha']==y['sha_in']
        assert y['T_each']==974 and z['T_each']==1333 and y['peak_Q']==z['peak_Q']==884
        assert y['classification']['deferred']==sum(z['degrees'][:2])
        for r in y,z:
            assert r['phase_errors']==r['value_errors']==r['dirty_scratch']==0 and r['HMR_checks']==r['HMR_both']*r['rows']
    assert ad['trials']['local']['degrees']==hy['trials']['local']['degree_0_1_2']==[0,14,102400]
    assert hy['trials']['local']['jump_two']==57 and hy['trials']['designed']['degree_0_1_2']==[408,32,224]
    assert digest(receipt/'width.csv')==ver['price']['sheet_hash']
    assert ver['price']['widths']==262
    assert est['price']['A']['T_full_ordinary_update']==est['unit']['cost_regular_path_separate_T']
    assert est['price']['C']['remaining_T']<0
    recap=council()
    for name in EXTRA:
        trial=read(receipt/(name+'.json'))
        ver[name],est[name]=trial['VERIFIED'],trial['PROJECTED']
    assembled=verify_extra(src_sha,sw,win,ver,est,recap)
    return dict(schema='free_width_arch_02/2',CERTIFIED=cert,
        VERIFIED=dict(previous_manifest_sha256=old,source_hash=src_sha,weighted=102400,historical=14,
            directed=664,programs={k:'receipts/'+k+'.json' for k in root+EXTRA},assembled=assembled,
            output_DQ=sw['local']['final_DQ_sha'],output_right=comp['local']['child_padded_sha'],
            right_jumps=sw['local']['right_jumps'],terminal_nonzero=comp['local']['counters']['terminal_prediction_nonzero'],
            no_F_word_errors=0,affine_witnesses=win['rank_witnesses'],
            hybrid=hy,largest_receipt_RSS=max(r['peak_RSS_bytes'] for r in ver.values())),
        PROJECTED=dict(est['price'],blocked=est['blocks']['best'],full_normal=est['blocks']['full_normal_optimum'],
            substituted=est['reprice'],conditional_frontier=est['frontier']),council=recap,
        decision=dict(keep=76,eligibility=False,credited_saving_T=0,build=False,official_reverification=False,upload=False))
if __name__=='__main__':
    dest=ROUND/'RESULTS.json'
    sys.argv.append('--replay')
    a,b=prices()
    recorded=read(ROUND/'receipts'/'price.json')
    assert b==recorded['PROJECTED'] and all(recorded['VERIFIED'][k]==v for k,v in a.items())
    z=verify()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    else:assert read(dest)==z
    print('VERIFIED',len(z['VERIFIED']['programs']),'chair checks, member receipts',len(z['council']['delivered']),
        'replayed',len(z['council']['replayed']),z['decision'])
