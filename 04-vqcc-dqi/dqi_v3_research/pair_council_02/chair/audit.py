# SPDX-License-Identifier: Apache-2.0
"""Reconcile only finished receipts and explicitly selected round files."""
import ast, hashlib, json, os, re
from collections import Counter
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
root=Path(__file__).resolve().parents[1]
old=root.parent/'clean_sheet_290'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_text(encoding="utf-8-sig"))
old_manifest=(old/'RESEARCH.sha256').read_text(encoding='utf-8').splitlines()
for line in old_manifest:
    h,f=line.split('  ',1)
    assert sha(old/f)==h
def read(n):return get(root/'receipts'/(n+'.json'))
receipts={n:read(n)['VERIFIED'] for n in ('e2_powers','e2','tree','linked','e3','e3_algebra','chain','chain_space','e4_algebra','fusion_early','fusion_neon')}
v=receipts['fusion_early']
pr=read("fusion_early")["PROJECTED"]
fixed=get(old/'RESULTS.json')
assert v['same_weighted_n']==102400 and v['shared_directed']==40
assert receipts['tree']['pair_sha256']==v['pair_sha256']==receipts['linked']['pair_sha256']
assert receipts['e2_powers']['lane_sha256']==receipts['e2']['lane_sha256']
assert v["HMR_unpaid"]==v["restoration_errors"]==v["unexpected_singularities_in_implemented_modules"]==0
assert v["partial_peak_Q"]==876 and v['peak_classical_bits_with_masks']<699050
assert v['HMR_coefficients_weighted']==v['ops']['HMR']*102400
assert v['known_exchanges']['E3']['Q']==875
for module in ("e2","e3"):
    one=receipts[module]
    for label,side in (("forward",""),("inverse","_return")):
        data=one[label]
        assert data["HMR_coefficient_errors"]==0 and data['Q']<=877
        assert data["ledger_sha256"]==v['known_exchanges'][module.upper()+side]["ledger_sha256"]
for name in ("e3_algebra","e4_algebra"):
    assert not receipts[name]['unexpected_singularities']
assert receipts["e4_algebra"]["forward_errors"]==receipts["e4_algebra"]["reverse_errors"]==0
assert receipts["e4_algebra"]["root_set_errors"]==0
terms=v["cost_by_stage"]
actual=sum(terms.values())
baseline=fixed['VERIFIED']['partial_T']
for variant,price in (("neon",41637),("early",40212)):
    report=read("fusion_"+variant)
    check=report["VERIFIED"]
    update=report["fusion"]
    assert check['same_weighted_n']==102400 and check['shared_directed']==40
    assert check['HMR_unpaid']==check['restoration_errors']==check['unexpected_singularities_in_implemented_modules']==0
    assert check['known_exchanges']==receipts['chain_space']['known_exchanges']
    assert check['pair_sha256']==receipts['chain_space']['pair_sha256']
    assert check['proven_components_T']==133777-98700+2*price
    assert check['partial_peak_Q']==update['update_peak']==876
    assert update['per_direction_ops']['CCX']==price
    assert update['schedule_sha256']==sha(root/'receipts'/'fusion_graphs.json')
    assert [level["r"] for level in update["levels"]]==list(range(35,1,-1))
    assert sum(level['ops']['CCX'] for level in update['levels'])==price
    for level in update["levels"]:
        i=35-level['r']
        expected=840 if i<check["first_pack_count"] else 871-4*min(i,32)
        assert level["start_Q"]==expected and level["peak"]==expected+level["work_Q"]<=876
    assert update['aggregate_shape_counts']['outputs']==1156
    assert update['basis_pairs_per_pattern']==144 and update['dirty_lanes_per_pattern']==4096
    for group in ('pack','unpack','diagonal_from_verified_field_scan','E1','E1_return','E2','E2_return','E3','E3_return'):
        assert check["cost_by_stage"][group]==receipts["chain_space"]["cost_by_stage"][group]
    assert check["ops"]["HMR"]==receipts["chain_space"]["ops"]["HMR"]-2*4656+2*update["per_direction_ops"]["HMR"]
assert read("fusion_graphs")["VERIFIED"]["compiler_sha256"]==sha(root/'neon_fusion'/'check.py')
best36=0
for opts in read("fusion_graphs")["options"].values():
    best36+=min(o["T"] for o in opts if o["scratch"]<=36)
assert best36==41013
assert read("fusion_limits")["VERIFIED"]["old_full_rank_fails_at"]==18
assert read("fusion_limits")["VERIFIED"]["newton_second_output_for_fixed_terminal_3"]==[2089,0]
difference=(194208-80424)+(756-234)-2*(1112+4245)+2*(2644-2002)
assert receipts["chain"]["proven_components_T"]-2*(2644-2002)==133777
assert v["dynamic_packing"] and v["pair_sha256"]==receipts["chain"]["pair_sha256"]
assert actual==v["ops"]["CCX"]+v["ops"]["CSWAP"]==115501==baseline-difference
assert terms['prefix_updates']==terms['prefix_updates_return']==40212
assert v["ops"]["HMR"]==34202
assert v["ops"].get("Z_POW",0)==0
assert terms['diagonal_from_verified_field_scan']==20125
assert terms['pack']==terms['unpack']==2002
assert not pr['submission_eligible'] and pr['global_Q'] is None
rate=get(old/'receipts'/'obstructions.json')['VERIFIED']['R0']
for q,left in pr['combined_remaining_T_exclusive'].items():
    assert abs(left-(290e9/rate/int(q)**2-actual))<1e-8
peaks={n:d.get("peak_RSS_bytes",d.get("RSS_peak_bytes")) for n,d in receipts.items()}
assert all(0<a<400000000 for a in peaks.values())
bound=sum(r*r for r in range(4,36))
out={"CERTIFIED":fixed["CERTIFIED"],"VERIFIED":v|dict(
    scope="Conditional modules only. Phase is from a matched prior receipt. E4 through E35 and their inverses are unpriced.",
    previous_partial_T=baseline,partial_difference_T=actual-baseline,old_hashes_verified=len(old_manifest),
    case_counts={"E2":receipts['e2']['cases'],"E3":receipts['e3']['cases'],"E4_algebra_only":receipts['e4_algebra']['cases']},
    peak_RSS_bytes_by_test=peaks,known_HMR_coefficients_weighted=v['ops']['HMR']*102400,
    direct_full_dense_matrix_vector_products_forward=bound),
    "PROJECTED":pr|dict(dense_unshared_forward_T_for_matrix_vector_only=42*bound,missing_count_each_direction=32)}
ro=read('return_ro')
rc=ro['VERIFIED']
assert rc['weighted']==102400 and rc['n']==102476 and rc['value_mismatches']==rc['inner_HMR_errors']==0
assert rc['T_per_direction']==(1751+561)*42+34*117==101082
assert rc['weighted_inner_HMR_coefficients_both_directions']==rc['ops_each_direction']['HMR']*2*102400
assert rc['local_Q_if_position_supplied_or_left_live']==876
assert rc['peak_RSS_bytes']<400_000_000 and rc['pending_position_bits_per_level']==12
assert ro['PROJECTED']['combined_alternative_subtotal_without_position_and_representation_conversions']==2*101082+24129
assert read('degree_ro')['VERIFIED']['fixed_support_families']==408
out['alternative_rational']=ro
out['VERIFIED']['fusion_comparison_T']={"pre_fusion_partial":133777,"same_layout_neon_partial":118351,
    "early_packing_partial":actual,"incremental_vs_pre_fusion":actual-133777,
    "update_cost_both_directions":terms['prefix_updates']+terms['prefix_updates_return']}
group=read("fusion_group16")
best=group["VERIFIED"]
p16=read("phase16")["VERIFIED"]
prefix=group["fusion"]
compact=read("e3_group16")["VERIFIED"]
scan=get(old/'receipts'/'scan_field.json')['VERIFIED']
assert p16['weighted']==102400 and p16['directed']==40
assert p16['cohorts']==scan['cohorts'] and p16['negative_signs']==scan['negative_target_signs_random']
assert p16['unpaid_HMR']==p16['phase_errors']==p16['restoration_errors']==0
assert p16['ledger']['T']==19215 and p16['ledger']['peak_Q']==876 and p16['ledger']['classical_bits']==49154
assert p16['ledger']['ops']['HMR']==18705 and p16['ledger']['delayed_HMR']==70
assert best["first_pack_count"]==5 and best["partial_peak_Q"]==876 and best["peak_classical_bits_with_masks"]==49154
assert best["before_E3_Q"]==759 and best["at_phase_entry_Q"]==750
assert best["pair_sha256"]==v["pair_sha256"] and best["same_weighted_n"]==102400 and best["shared_directed"]==40
assert best["restoration_errors"]==best["HMR_unpaid"]==best["unexpected_singularities_in_implemented_modules"]==0
assert compact["cases"]==110628 and compact["value_errors"]==compact["restoration_errors"]==compact["unpaid_HMR"]==0
for field in ("input_sha256","output_sha256","case_counts"):
    assert compact[field]==receipts["e3"][field]
for side,key in (("forward","E3"),("inverse","E3_return")):
    assert compact[side]["ledger_sha256"]==best["known_exchanges"][key]["ledger_sha256"]
    assert compact[side]["Q"]==873 and compact[side]["T"]==4341
    assert compact[side]['ops']==group['raw_component_ledgers'][key]
for key in ("E1","E2","E1_return","E2_return"):
    assert best['known_exchanges'][key]['ledger_sha256']==v['known_exchanges'][key]['ledger_sha256']
assert prefix["schedule_sha256"]==sha(root/'receipts'/'fusion_graphs.json')
assert sum(l["ops"]["CCX"] for l in prefix["levels"])==40140
assert [l["r"] for l in prefix["levels"]]==list(range(35,1,-1))
for level in prefix["levels"]:
    i=35-level["r"]
    live=840 if i<5 else 855-3*min(32,i)
    assert level["start_Q"]==live and level["peak"]==live+level["work_Q"]<=876
assert group["raw_component_ledgers"]["diagonal_from_verified_field_scan"]==p16["ledger"]["ops"]
total16=Counter()
for label,ops in group["raw_component_ledgers"].items():
    assert sum(ops.get(k,0) for k in ("CCX","CCZ","CSWAP"))==best["cost_by_stage"][label]
    for name,value in ops.items():
        total16["CZ_IF" if name.startswith("CZ_IF") else "Z_IF" if name.startswith("Z_IF") else name]+=value
assert total16==best["ops"] and total16['HMR']==31745
assert best["HMR_coefficients_weighted"]==total16['HMR']*102400
newT=2*(40140+4341+1112+117+861)+19215
assert newT==best["proven_components_T"]==sum(best["cost_by_stage"].values())==112357
assert actual-newT==3144
for q,amount in group["PROJECTED"]["combined_remaining_T_exclusive"].items():
    assert abs(290e9/rate/int(q)**2-newT-amount)<1e-8
assert not group["PROJECTED"]["submission_eligible"] and group["PROJECTED"]["global_Q"] is None
dyad=read("dyadic")["VERIFIED"]
assert dyad["weighted_n"]==102400 and dyad["shared_directed"]==40
assert dyad["rejoin_mismatches"]==dyad["value_reset_errors"]==dyad["local_unpaid_HMR"]==0
assert dyad["known_Q"]==876 and dyad["conditional_components_T"]==newT+1632
peaks.update({k:read(k)["VERIFIED"]["peak_RSS_bytes"] for k in ("phase16","e3_group16","fusion_group16","dyadic","return_ro")})
assert max(peaks.values())<400000000
out["previous_32_bin_ledger"]={"VERIFIED":v,"PROJECTED":pr}
out["alternative_dyadic"]=dyad
out["VERIFIED"]=best|dict(scope="16 bins with E1 to E3 and their inverses. E4 to E35 both ways are supplied by test fixtures. The scan was independently rerun on identical masks.",
    previous_partial_T=baseline,partial_difference_T=newT-baseline,old_hashes_verified=len(old_manifest),
    case_counts=out["VERIFIED"]["case_counts"],peak_RSS_bytes_by_test=peaks,
    known_HMR_coefficients_weighted=total16["HMR"]*102400,direct_full_dense_matrix_vector_products_forward=bound,
    fusion_comparison_T=out["VERIFIED"]["fusion_comparison_T"]|dict(group16_partial=newT,incremental_vs_32_bins=newT-actual))
out["PROJECTED"]=group["PROJECTED"]|dict(missing_count_each_direction=32,dense_unshared_forward_T_for_matrix_vector_only=42*bound)
(root/"RESULTS.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
files=[root/f for f in ('BRIEF.md','LICENSE','NOTICE','guard.py','limit.py','replay.ps1','RESULTS.json','RESULTS.md') if (root/f).is_file()]
for name in ['chair','receipts','astra','neon_order','neon_return','neon_split','neon_fusion']:
    folder=root/name
    if name.startswith('neon_') and not (root/"RESULTS.md").is_file():continue
    if name.startswith('neon_') and (name+"/REPORT.md") not in (root/"RESULTS.md").read_text(encoding="utf-8"):continue
    files+=[f for f in folder.iterdir() if f.is_file() and f.suffix in ('.md','.py','.json','.txt')]
for f in files:
    if f.suffix=='.py':
        src=f.read_text(encoding='utf-8-sig')
        ast.parse(src)
        if f.parent.name=='chair':assert 'SPDX-License-Identifier: Apache-2.0' in src
    if f.suffix=='.md' and (f.name in ('RESULTS.md','DERIVATION.md','UPDATE.md','RETURN.md','FILTERS.md','FUSION.md','ORDER.md')):
        for href in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
            if href.startswith("https://"):continue
            t=(f.parent/href.split("#")[0]).resolve()
            assert t.is_relative_to(Path("D:/tri-model-blitz")) and t.is_file(),(f,href)
items=sorted(files,key=lambda x:x.as_posix())
(root/'RESEARCH.sha256').write_text(''.join(sha(f)+'  '+f.relative_to(root).as_posix()+'\n' for f in items),encoding='utf-8',newline='\n')
print("VERIFIED",len(items),"hashes, prior files",len(old_manifest),"T",newT,"delta",newT-baseline,"RSS",max(peaks.values()),"dense baseline",bound)
