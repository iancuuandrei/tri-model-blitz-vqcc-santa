# SPDX-License-Identifier: Apache-2.0
"""Consolidate disjoint component charges and attest read-only dependencies."""
from pathlib import Path
from decimal import Decimal as D
import hashlib,json
here=Path(__file__).resolve().parents[1]
old=here.parent/"pair_council_02"
def read(file):return json.loads(file.read_text(encoding="utf-8-sig"))
def ver(name):return read(here/"receipts"/(name+".json"))["VERIFIED"]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(65536),b''):h.update(chunk)
    return h.hexdigest()
def check_old():
    lines=(old/"RESEARCH.sha256").read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        s,name=line.split("  ",1);path=(old/name).resolve(strict=True)
        assert path.is_relative_to(old) and path.suffix.lower()!=".kmb" and digest(path)==s,name
    assert len(lines)==73
    return dict(previous_local_directory=old.name,files=len(lines),manifest_sha256=digest(old/"RESEARCH.sha256"))
def run():
    prev=read(old/"RESULTS.json");verified=prev["VERIFIED"]
    assert verified["proven_components_T"]==112357
    common=verified["pair_sha256"]
    dual,bridge,f,stress,degree,spectrum=[ver(n) for n in ("dual","bridge","interval","stress","degree","spectrum")]
    assert dual["common_shots_sha256"]==f["pair_sha256"]==bridge["pair_sha256"]==common
    assert dual["parts"][0]["pairs_0_1_2"]==[90193,9351,2856]
    assert sum(x["n"] for x in dual["parts"])==102554 and not dual["algebraic_errors"]
    assert bridge["top7_sha256"]==dual["all_words_sha256"]["top7"]
    assert bridge["joint_both_senses_T"]==3754 and not bridge["value_errors"] and not bridge["phase_coefficient_errors"]
    assert f['weighted']==102400 and f['directed']==40 and f['restoration_errors']==f['unpaid_known_HMR']==0
    assert stress["conditional_rows"]==102400 and stress["rank_family_rows"]==5676
    assert all(not x["value_or_reset_errors"] and not x["local_unpaid_HMR"] for x in stress["tested"])
    assert [a['projective_locator_rank'] for a in degree["rank_checks"]]==[110,201]
    assert [a['full_residual_field_rank'] for a in degree["rank_checks"]]==[66,66]
    assert [a['surviving_after_intersection'] for a in spectrum["certificate"]]==[67,41,26,15,9,3,0]
    assert spectrum["identity_checks_in_certificate"]==117*595*7
    levels=[r for r in range(35,4,-2)]
    def bill(r):
        pair=[u for u in f['stages'] if u["r"]==r]
        assert [u["reverse"] for u in pair]==[False,True]
        assert pair[0]["T"]==pair[1]["T"]==(1307 if r>=31 else 1271)
        assert pair[0]["Q"]==pair[1]["Q"]<=876
        return sum(u["T"] for u in pair)
    components={"16_pair_terminations_both_directions":sum(map(bill,levels)),
                "E3_E2_E1_both_directions":2*(4341+1112+117),
                "small_updates_both_directions":2*(126+42),"pack_and_unpack":2*861,
                "phase_previously_verified_same_boundary":19215}
    known=sum(components.values())
    assert known==73301==f["current_partial_T"]==sum(f["known_stage_T"].values())
    assert sum(f["known_ops"].get(op,0) for op in ("CCX","CCZ","CSWAP"))==known
    assert f["partial_peak_Q"]==876 and f["phase_boundary_Q"]==750
    assert f["new_run_HMR_coefficients_weighted"]==1916518400
    assert sum(x[1] for x in degree["affine_lower_bound_each_way_by_level"])==6912
    R0=D('1.1912604648115832')
    rows=[]
    for q in (876,877,889):
        cap=D(290000000000)/R0/(q*q)
        residual=cap-known
        rows.append(dict(Q=q,total_exclusive=float(cap),remaining_exclusive=float(residual),
                         integral_fixed_remaining_max=int(residual),average_per_P_call=float(residual/32)))
    first_original=(D(290000000000)/R0/876**2-112357)/16+9216
    first_budget=first_original-bill(35)
    d=dict(CERTIFIED=prev["CERTIFIED"],VERIFIED=dict(
        scope="New local conditional circuit components. P_r and inverse are classical value references only. The prior 16-group phase test is reused on the same boundary.",
        archive=check_old(),pair_sha256=common,weighted_cases=102400,common_directed=40,
        first_two_joint_slots_weighted=dual["parts"][0]["pairs_0_1_2"],
        independent_conditional_cases=stress["conditional_rows"],separate_rank_family_test_rows=stress["rank_family_rows"],
        disjoint_components_T=components,known_T=known,partial_peak_Q=876,
        rechecked_HMR_coefficients_on_weighted=f["new_run_HMR_coefficients_weighted"],
        inherited_phase_HMR_per_input=f["inherited_phase_HMR_per_row"],value_and_HMR_errors_tested=0,
        first_block_termination_T_both=bill(35),alternative_seven_coefficients_T_both=3754,
        spectrum_moments=[c["moment"] for c in spectrum["certificate"]],degree_rank_binary=[792,792],
        first_block_missing_lower_bound_per_direction_if_separate=792,
        lower_bound_all_P_and_inverses_if_separate=13824),
        PROJECTED=dict(target_score_exclusive=290000000000,R0=str(R0),
        missing="P_r and inverse for r=35,33,...,5. Includes all residual extraction and prefix updates.",
        caps=rows,diagnostic_allowance_P35_both_if_retaining_old_allocation=float(first_budget),
        total_T=None,global_Q=None,score=None,net_saving=None,build_allowed=False))
    sym,conv,ranks=ver("quad_interval"),ver("quad"),ver("quad_rank")
    assert sym["match_all_original_input_boundaries"] and sym["pair_sha256"]==common==conv["cohort_sha256"]
    assert not sym["restoration_errors"] and not sym["unpaid_known_HMR"]
    assert not conv["value_reset_errors"] and not conv["unpaid_HMR"]
    assert sym["partial_peak_Q"]==conv["peak_Q"]==876
    assert (conv["forward"]["T"],conv["reverse"]["T"])==(288,289)
    assert [a["residual_plus_SP_witness_rank"] for a in ranks["ranks"]]==[803,815]
    assert len(sym['stages'])==32
    for stage in sym["stages"]:
        stage_ref=conv["reverse" if stage["reverse"] else "forward"]
        assert stage["T"]==stage_ref["T"] and stage["HMR"]==83
        assert stage["digests"]==[stage_ref["ledger_sha256"]]
    scomp=dict(components)
    scomp["16_pair_terminations_both_directions"]=16*conv["new_ordered_both_T"]
    st=sum(scomp.values())
    assert st==41645==sym["current_partial_T"]==sum(sym["known_stage_T"].values())
    assert sum(sym["known_ops"].get(op,0) for op in ("CCX","CCZ","CSWAP"))==st
    assert sym["new_run_HMR_coefficients_weighted"]==759398400
    sr=[]
    for q in (876,877,889):
        cap=D(290000000000)/R0/(q*q)
        residual=cap-st
        sr.append(dict(Q=q,total_exclusive=float(cap),remaining_exclusive=float(residual),
                         integral_fixed_remaining_max=int(residual),average_per_J_call=float(residual/32)))
    four=d["VERIFIED"];four["representation"]="P preserves S0,S1,S2,S3 and emits residual moments"
    four_plan=d["PROJECTED"]
    d=dict(CERTIFIED=d["CERTIFIED"],VERIFIED=dict(
        scope="J emits all residual moments plus s,p,S0,S1. Only terminal conversion, E3..E1, final updates, packing and the earlier identical phase boundary are costed.",
        weighted=102400,directed=40,pair_sha256=common,known_T=st,partial_peak_Q=876,
        disjoint_components_T=scomp,first_block_conversion_T_each_way=[288,289],
        prior_sorted_converter_same_input_T_each_way=[338,338],
        savings_if_J_available_for_all_16=(conv["old_ordered_both_T"]-conv["new_ordered_both_T"])*16,
        value_errors=0,unpaid_known_HMR=0,rechecked_HMR_coefficients_on_weighted=sym["new_run_HMR_coefficients_weighted"],
        inherited_phase_HMR_per_input=sym["inherited_phase_HMR_per_row"],first_input_unchanged_files=four["archive"],
        isolated_quad_tests=conv["extra"],witness_lower_bound_binary_mod_quadratic_suffix=[803,815],
        first_block_missing_lower_bound_per_direction_if_separate=816,
        lower_bound_all_J_and_inverses_if_separate=14592),
        PROJECTED=dict(missing="J_35..J_5 step -2 and their inverses. Includes selection and residual update.",
        caps=sr,target_score_exclusive=290000000000,R0=str(R0),
        diagnostic_allowance_J35_both_if_retaining_old_allocation=float(first_original-577),
        total_T=None,global_Q=None,score=None,net_saving=None,build_allowed=False),
        alternative_four_moments={"VERIFIED":four,"PROJECTED":four_plan})
    mixed=ver("locator");local=ver("complement")
    assert mixed["pair_sha256"]==common and mixed["initial_sha256"]==f["initial_sha256"]
    assert mixed["shared_weighted"]==102400 and mixed["directed"]==40
    assert mixed["HMR_errors"]==mixed["restoration_errors"]==0 and mixed["partial_peak_Q"]==876
    assert mixed["phase_boundary_Q"]==750 and mixed["old_phase_HMR_per_input"]==18705
    assert len(mixed['cost_per_stage'])==34
    mlist=range(33,0,-2)
    a=42*sum(m+1 for m in mlist)
    b=sum(168*(m-1)+234 for m in mlist)
    c=sum(84*(m-1) if m<33 else 2328 for m in mlist)
    assert (a,b,c)==(12852,49674,22488)
    for sign in [False,True]:
        costs=[h for h in mixed["cost_per_stage"] if h["reverse"]==sign]
        assert sorted(h["r"] for h in costs)==list(range(3,36,2))
        assert sum(h['T'] for h in costs)==a+b+c+17*(288+int(sign))
        assert all(h['Q']<=876 and h['T']==h['ops']['CCX']+h['ops'].get('CSWAP',0) for h in costs)
    assert mixed["prices_per_half"]==[89910,89927]
    assert mixed['weighted_HMR_coefficients_replayed']==12560*102400
    assert local["expanded_sha256"]==dual["all_words_sha256"]["joint"]
    proto=local["protocols"]
    assert proto["symmetric"]["both_T"]==19309 and proto["cofactor_only"]["both_T"]==21682
    assert all(v["Q"]==876 and v['value_reset_errors']==v['unpaid_HMR']==0 for v in proto.values())
    cost=dict(contractions_both=2*a,sorted_pair_conversions=17*577,
              polynomial_evaluation_and_unscaling_both=2*b,prefix_updates_both=2*c,
              packing_both=1722,prior_phase=19215)
    full=sum(cost.values())
    assert full==mixed["known_T"]==200774
    caps=[]
    for q in (876,877,889):
        cap=D(290000000000)/R0/(q*q)
        left=cap-full
        caps.append(dict(Q=q,total_exclusive=float(cap),remaining_exclusive=float(left),
                     integral_fixed_remaining_max=int(left)))
    d=dict(CERTIFIED=d["CERTIFIED"],VERIFIED=dict(
        scope="17 levels with first r moments plus monic locator. Source conversion H and factorizations F_r executed as classical value functions. Phase imported from the previous verified cohort. No total T or Q.",
        prior_read_only=four["archive"],shared_fixture_sha256=common,
        weighted=102400,directed=40,first_pair_counts_0_1_2=dual["parts"][0]["pairs_0_1_2"],
        known_T=full,partial_peak_Q=876,disjoint_components_T=cost,
        cofactor_gates_each_way_E35_E34=[9654,9655],sorted_subroutine_each_way=[288,289],
        reduction_vs_identical_Neon_sorted_input_for_17_pairs=(676-577)*17,
        known_HMR_replayed_weighted=12560*102400,prior_phase_HMR_per_input=18705,
        value_errors=0,unpaid_known_HMR=0,official_verifier_run=False),
        PROJECTED=dict(missing="H: 70 moments to 35 moments and locator. F_35 through F_3: 17 polynomial factorizations. Also every inverse.",
            R0=str(R0),target_score_exclusive=290000000000,caps=caps,
            total_T=None,global_Q=None,score=None,net_saving=None,build_allowed=False),
        alternative_symmetric_moments={"VERIFIED":d["VERIFIED"],"PROJECTED":d["PROJECTED"]},
        alternative_four_moments=d["alternative_four_moments"])
    (here/'RESULTS.json').write_text(json.dumps(d,indent=2)+"\n",encoding='utf-8')
    print("VERIFIED prior files, subtotal, phase boundary",four['archive']['files'],[known,st,full],750)
    print("PROJECTED",d['PROJECTED'])
if __name__=="__main__":run()
