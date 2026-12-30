# SPDX-License-Identifier: Apache-2.0
"""Only arithmetic with the two unpriced functions separated. No extrapolation of a whole score."""
from pathlib import Path
import json,csv,hashlib
from collections import Counter
home=Path(__file__).resolve().parents[1]
r4=home.parent/'pair_council_04'
r2=home.parent/'pair_council_02'
receipts=home/'receipts'
R0=1.1912604648115832
def all_json(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def read(p):return all_json(p)["VERIFIED"]
def count(o):return sum(o.get(g,0) for g in ("CCX","CSWAP","CCZ"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def policy(x,name):
    if name in ("sp","ab"):return name
    if name=="same":
        return 'ab' if 9<=x["r"]<=25 else 'sp'
    if name=="independent":
        return 'ab' if x["r"]>=9 and (not x['reverse'] or x["r"]<=25) else 'sp'
    raise ValueError(name)
def check():
    prior=read(r4/'receipts/q2chain.json')
    old=all_json(r4/'RESULTS.json')
    assert old["CERTIFIED"]["Q"]==889 and old["CERTIFIED"]["score_B"]==306.231705418
    assert sha(r4/'RESEARCH.sha256')=="215b1cff59c6a686aa47599e06d2244069bf10b2219f813bab223f6265be2e48"
    for line in (r4/'RESEARCH.sha256').read_text(encoding='utf-8-sig').splitlines():
        h,f=line.split("  ",1)
        assert not f.lower().endswith('.kmb') and (r4/f).resolve().is_relative_to(r4)
        assert sha(r4/f)==h
    anchor=read(receipts/'anchors.json')
    confluent=read(receipts/'confluent.json')
    assert anchor["all_mismatches"]==0 and confluent['rank_or_denominator_errors']==confluent['restoration_errors']==0
    assert [r["n"] for r in anchor["count_by_sample"]]==[102400,40,114,234]
    for a,c in zip(anchor["count_by_sample"],confluent["cohorts"],strict=True):
        assert a["moments_sha256"]==c["input_sha256"] and c["mismatches"]==0
        assert a["forward_locator_mismatch"]==a["rank_mismatch"]==a["invalid_denominators"]==0
    standard=read(r2/'receipts/phase16.json')
    layers={}
    for name in ['anchor','numerator','compatible']:
        c=read(receipts/(name+'_chain.json'))
        phase=standard if name=='compatible' else read(receipts/('phaseU.json' if name=='anchor' else 'phaseN.json'))
        assert phase['cohorts']==standard['cohorts'] and phase["phase_errors"]==phase["unpaid_HMR"]==phase["restoration_errors"]==0
        assert phase["ledger"]["T"]==19215 and phase["ledger"]["peak_Q"]==876 and phase["ledger"]["boundary_Q"]==750
        assert count(phase['ledger']['ops'])==19215 and phase["ledger"]["ops"]["HMR"]==18705
        assert phase['weighted']==102400 and phase['directed']==40
        assert c["shared_weighted"]==102400 and c["directed"]==40
        assert c["scaled_boundary_sha256"]==(prior['pair_sha256'] if name=='compatible' else phase["weighted_pair_sha256_including_directed"])
        for k in ('pair_sha256','initial_sha256','locator_sha256','cuts'):
            assert c[k]==prior[k]
        assert c["peak_RSS_bytes"]<400000000 and phase["peak_RSS_bytes"]<400000000
        assert len(c['levels'])==34
        for r,v in zip(prior['levels'],c['levels'],strict=True):
            for k in ['r','live','reverse']:assert r[k]==v[k]
            for key in ('sp','ab'):
                assert v[key]["T"]==count(v[key]['ops']) and v[key]['Q']<=876
                if name=='anchor':assert v[key]['T']==r[key]['T']
                if name=='compatible':
                    prev=direct['levels']
                    same=next(t for t in prev if (t['r'],t['reverse'])==(v['r'],v['reverse']))
                    assert same[key]==v[key]
        if name=='numerator':direct=c
        bridge=Counter()
        if name=='compatible':
            for key in ('bridge_forward','bridge_reverse'):
                w=c[key]
                assert w["Q"]==840 and w["T"]==count(w["ops"])==6174 and not w["ops"].get("HMR")
                bridge.update(w['ops'])
        packing=None
        for key in ('sp','ab'):
            d=c['layouts'][key]
            assert d['partial_peak_Q']==876 and d['unpaid_HMR']==d['restoration_errors']==0
            combined=Counter(d['ops_excluding_phase'])
            assert d['known_T']==count(combined)+19215
            assert d['weighted_HMR_coefficients_replayed']==102400*combined["HMR"]
            combined.subtract(bridge)
            for x in c["levels"]:combined.subtract(x[key]['ops'])
            assert min(combined.values())>=0 and count(combined)==1722
            if packing is None:packing=+combined
            else:assert packing==+combined
        variants={}
        for name_mode in (('sp','ab') if name=='anchor' else ('sp','ab','same','independent')):
            steps=[x[policy(x,name_mode)] for x in c['levels']]
            fwd=sum(z['T'] for z in steps[:17])+861+count(bridge)//2
            ret=sum(z['T'] for z in steps[17:])+861+count(bridge)//2
            bill=packing+bridge+Counter(phase['ledger']['ops'])
            for z in steps:bill.update(z['ops'])
            total=count(bill)
            assert total==fwd+ret+19215 and max(z['Q'] for z in steps)==876
            if name_mode in ('sp','ab'):
                assert total==c['layouts'][name_mode]['known_T']
            else:
                if name_mode=='same':
                    low=sum(min(c['levels'][i][key]['T']+c['levels'][33-i][key]['T'] for key in ('sp','ab')) for i in range(17))
                else:low=sum(min(t['sp']['T'],t['ab']['T']) for t in c['levels'])
                assert total==low+count(bridge)+20937
            variants[name_mode]=dict(known_T=total,fwd_T_including_pack=fwd,ret_T_including_pack=ret,phase_T=19215,
                 bridge_T_both=count(bridge),local_peak_Q=876,ops=bill,weighted_HMR_coefficients_including_phase=102400*bill['HMR'],
                 comparison=('whole local replay' if name_mode in ('sp','ab') else 'composition of verified equal cuts, arithmetic only'))
            if name=='compatible' and name_mode in ('sp','ab'):
                variants[name_mode]['saved_vs_same_R4_interface']=prior['layouts'][name_mode]['known_T']-total
        layers[name]=variants
    assert [layers['numerator'][k]['known_T'] for k in ['sp','ab','same','independent']]==[168102,166618,166233,165798]
    assert [layers['compatible'][k]['known_T'] for k in ['sp','ab','same','independent']]==[180450,178966,178581,178146]
    with (receipts/'selector_budget.csv').open('w',encoding='utf-8',newline='') as fp:
        out=csv.writer(fp)
        out.writerow(['r','direction','known_SP_T','known_AB_T','break_even_delta_selector_AB_minus_SP_T','free_after_target_bits','lower_known_T_mode'])
        for t in direct['levels']:
            if t['r']==3:continue
            allowed=t['r']>=9
            out.writerow([t['r'],'inverse' if t['reverse'] else 'forward',t['sp']['T'],t['ab']['T'] if allowed else '',
               (t['sp']['T']-t['ab']['T']) if allowed else '',876-t['live']-24,policy(t,'independent')])
    budgets={method:{mode:{q:290e9/R0/q**2-z['known_T'] for q in (876,877,889)} for mode,z in v.items()} for method,v in layers.items()}
    text=dict(CERTIFIED=old["CERTIFIED"],VERIFIED=dict(
        scope="Partial circuits only. All H and selector calls above r=3 are CPU references. Per-shot comparisons exclude the cost of those calls.",
        weighted=102400,common_directed=40,cohort_pair_sha256=prior['pair_sha256'],old_manifest_sha256=sha(r4/'RESEARCH.sha256'),
        anchor_algebra_samples=[102400,40,114,234],confluent_inverse_value_only=True,layouts=layers,
        joint_value_errors=0,unpaid_HMR_in_implemented_blocks=0,cohorts_overlap=True),
        PROJECTED=dict(R0=R0,goal_B=290,strict_remaining_T_H_and_selectors_both_directions=budgets,
        missing="H and inverse for its chosen boundary plus 16 XOR root selections and their inverses. Recompute the bound for any change of total Q.",
        score=None,overall_T=None,overall_Q=None,build_allowed=False))
    (home/'RESULTS.json').write_text(json.dumps(text,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    for key,v in layers.items():print("VERIFIED",key,{k:h['known_T'] for k,h in v.items()})
if __name__=="__main__":check()
