# SPDX-License-Identifier: Apache-2.0
"""Join only matching tested boundaries and account for all replaced gates exactly once."""
from consolidate import all_json,read,R0
from anchors import BASE,inputs,sha,vmul,np
import json,hashlib
from pathlib import Path

home=BASE
rd=lambda stem:read(home/'receipts'/(stem+'.json'))
def main():
    first=all_json(home/'RESULTS.json')
    ref=first['VERIFIED']['layouts']
    ar=rd('compatible_chain')
    h=rd('linked_H')
    ast=all_json(home/'astra_selector/receipt.json')
    a=ast['VERIFIED']
    for src,digest in ast['sources'].items():
        assert hashlib.sha256((home/'astra_selector'/src).read_bytes()).hexdigest()==digest
    x=inputs()
    assert h["weighted"]==a["weighted"]==102400 and h['directed']==a['common_directed']==40
    assert a['pair_sha256_102440']==h['pair_sha256']==sha(x[:102440])
    assert sha(x)==a['fixture_sha256']
    for key in ["pair_sha256","numerator_sha256","locator_sha256","initial_sha256"]:assert ar[key]==h[key]
    assert a['values_errors']==a['phase_errors']==a['restoration_errors']==h['value_errors']==h['restoration_errors']==0
    assert a['Q']==876
    q5=rd('quintic');c=rd('council_chain');suf=rd('suffix');block=rd('block_bound')
    assert q5['cohort_sha256']==suf['cohort']==ar['pair_sha256']
    assert q5['unpaid_HMR']==q5['errors']==suf['unpaid_HMR']==suf['errors']==0
    assert len(suf['rows'])==14 and suf["T_both"]==109696
    trace=[]
    for r in range(35,4,-2):
        i=35-r
        v=a["levels"][str(r)]
        assert v["D_sha256_102440"]==ar["cuts"][str(r)][0]
        goal=x[:,i:i+2].copy()
        if r<=7:
            u,w=goal.T.copy()
            goal[:,0]=u^w;goal[:,1]=vmul(u,w)
        assert v['target_sha256']==sha(goal)
        if r>=9:
            t=next(z for z in suf["rows"] if z['r']==r)
            assert t['locator_hash']==v["D_sha256_102440"]
            assert t['known_prefix_bits']==18 and t['Q']<=876 and t["cohort"]==len(x)
        else:t=None
        trace.append(dict(r=r,locator_sha256=v['D_sha256_102440'],xor_sha256_all=v['target_sha256'],Astra_T=v['T'],
            replacement_T_if_prefix_supplied=t['T_each'] if t else None,used_Astra_in_joint_run=r!=5))
    assert sum(t['Astra_T'] for t in trace)==a['forward_T']==a['inverse_T']==1349664
    q5p=q5['layouts']['one']
    assert q5p["forward"]["T"]==11223 and q5p["inverse"]["T"]==11210
    # Ensure unweighted and reweighted N interfaces pay identical arithmetic and selector prices.
    for slot in ('forward','inverse'):
        assert q5p[slot]==q5['layouts']['AB'][slot]
    base=ref['compatible']['ab']['known_T']-ar['layouts']['ab']['adapters_both_T']
    assert base==ref['numerator']['ab']['known_T']==166618
    added=0
    for side in ('forward','inverse'):
        old=next(t for t in ar['levels'] if t['reverse']==(side=='inverse') and t['r']==5)
        added+=q5p[side]['T']-old['ab']['T']
    assert added==q5p['net_added_T']==19792
    assert len(c['levels'])==len(ar['levels'])==34
    for row,v in zip(c['levels'],ar['levels'],strict=True):
        r=row['r'];side='inverse' if row['back'] else 'forward'
        assert (r,row['back'])==(v['r'],v['reverse'])
        assert row['full_arithmetic_T']==(q5p[side]['T'] if r==5 else v['ab']['T'])
        assert row['additional_selector_T']==(a['levels'][str(r)]['T'] if r>5 else 0)
    noH=base+added+2*sum(t["Astra_T"] for t in trace if t['r']>5)
    assert c["T_excluding_H"]==noH==2656074 and c["errors"]==c["unpaid_HMR"]==0
    atom=read(home/'astra_link/receipt.json')['H']['joint_per_direction']
    tf=atom['T']
    assert tf==3215440 and atom['HMR']==0 and atom['peak_Q']==876
    hank=read(home/'gemini_hankel/receipt.json')
    assert hank["cohort_pair_sha256"]==ar["pair_sha256"]
    assert hank['suite1_tellegen_gate']['forward']['T']==ar['bridge_forward']['T']==6174
    cap=290e9/R0/876**2
    b=2*sum((4096-r)//8+(4097-r)//8-26 for r in range(9,36,2))
    assert b==27768
    total=base+added+suf['T_both']+b
    assert cap<total and block['consecutive']['6']['both']+base>cap
    assert c["directed"]==114 and c["weighted"]==128
    report=dict(VERIFIED=dict(
        scope="Common input and output hashes for H, both numerator paths, all D, all selector XOR values and both integrated F5 calls. Separate full joined run includes word-level H.",
        weighted=102400,directed=40,cohort=ar['pair_sha256'],H_word_errors=0,all_joined_cuts=trace,
        selector_T_per_direction=a["forward_T"],F5_T_integrated_both=22433,F5_added_after_overlap=added,
        direct_N_unweighted_with_F5=base+added,known_T_with_all_selectors_before_H=noH,
        additional_Astra_calls=30,Astra_remaining_T=2*sum(t['Astra_T'] for t in trace if t['r']>5),
        single_process_test=dict(weighted=128,directed=114,word_H=True,errors=0,unpaid_HMR=0,peak_local_Q=876),
        suffix_known_prefix_bits_per_root=9,suffix_T_both=suf['T_both'],separate_prefix_output_lower_bound=b),
        PROJECTED=dict(conditional_remaining_after_F5_876=cap-base-added,conditional_remaining_after_suffixes=cap-base-added-suf["T_both"],
        before_H_F7_for_direct_prefixes=total,direct_prefix_excess_over_290B_cap_T=total-cap,
        H_Astra_T_one_direction=tf,all_T_with_word_model=noH+2*tf,score=None,build=False,
        scope="No bit-level implementation of H verified. No complete competitive selector. Prefix bound only for direct disjoint per-prefix updates."))
    assert report['PROJECTED']['all_T_with_word_model']==9086954
    (home/'receipts'/'join.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    first['VERIFIED']['joined_reference']={k:v for k,v in report['VERIFIED'].items() if k!='all_joined_cuts'}
    low=rd('projector')['rows']
    assert [r['n'] for r in low]==[102400,154]
    assert low[0]['input_sha256']==sha(x[:102400]) and low[1]['input_sha256']==sha(x[102400:])
    for r in low:assert r['weighted_mask_errors']==r['cofactor_identity_errors']==r['rank_classification_errors']==0
    first['VERIFIED']['masked_numerator_values_only']=low
    tree=rd('tree')
    assert tree['fixed_packet_bits']==851 and tree['weighted']==102400 and tree['directed']==154
    assert tree['errors']==tree['leaf_pair_mismatches']==tree['reverse_parent_mismatches']==0
    assert tree['samples'][0]['pair_sha256']==sha(x[:102400]) and tree['samples'][1]['pair_sha256']==sha(x[102400:])
    first['VERIFIED']['prefix_tree']={k:v for k,v in tree.items() if k!='samples'}
    tw=rd('tree_witt')
    assert [row['input_sha256'] for row in tw['samples']]==[t['pair_sha256'] for t in tree['samples']]
    assert tw['errors']==tw['reverse_errors']==0 and tw['decoder_cases']==131328
    first['VERIFIED']['Witt_from_serialized_tree']=tw
    first['PROJECTED']['prefix_tree']=dict(peak_Q=None,charged_T=None,score=None,build=False,
          scope="Data storage bound only, including the 11-bit excess for metadata. No gate or temporary scratch pricing.")
    first['PROJECTED']['joined_reference']=report['PROJECTED']
    (home/'RESULTS.json').write_text(json.dumps(first,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print("VERIFIED crosschecks",len(trace),"selectors",noH,"T before H",b,"T direct prefix bound")
if __name__=="__main__":main()
