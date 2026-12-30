# SPDX-License-Identifier: Apache-2.0
"""Combine non-overlapping DQI component receipts with the actual prior 17 boundaries."""
from pathlib import Path
import hashlib,json
from decimal import Decimal as D
base=Path(__file__).resolve().parents[1]
old=base.parent/"pair_council_03"
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def ver(name):return read(base/"receipts"/(name+".json"))["VERIFIED"]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(65536),b''):h.update(chunk)
    return h.hexdigest()
def archive():
    fn=old/"RESEARCH.sha256"
    assert digest(fn)=="0d19b51392b08b49e21a7f2991ae2122d4375ba58967f4e8efc3db1d946c096a"
    lines=fn.read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        sha,name=line.split("  ",1)
        p=(old/name).resolve(strict=True)
        assert p.is_relative_to(old) and p.suffix.lower()!=".kmb" and digest(p)==sha,name
    assert len(lines)==63
    return dict(files=len(lines),manifest_sha256=digest(fn))
def count(v):return sum(v.get(op,0) for op in ('CCX','CCZ','CSWAP'))
def main():
    dep=archive()
    prior=read(old/'RESULTS.json')
    ref=read(old/'receipts'/'locator.json')['VERIFIED']
    f3=ver("three_factor")
    assert f3['rows']==118821 and f3["value_or_reset_errors"]==f3["unpaid_HMR"]==0
    assert f3["T_both"]==1750 and f3["peak_Q"]==876
    assert ver("degree11")["hyperplane_rank"]["35"]==398 and ver("degree11")["affine_quotient_rank"]["35"]==408
    assert ver("transpose")["errors"]==0
    states=[]
    for index,name in enumerate(["chain4","chain_transposed","chain_selector","chain_remainder","chain_wide"]):
        v=ver(name)
        assert v["shared_weighted"]==102400 and v["directed"]==40
        for key in ["pair_sha256","initial_sha256","locator_sha256","cut_hashes","phase_boundary_Q","previous_phase_T","pack_T_each"]:
            assert v[key]==ref[key],(name,key)
        assert v['HMR_errors']==v['restoration_errors']==0
        assert v['direct_F3']=={k:f3[k] for k in ["forward","reverse"]}
        assert v["partial_peak_Q"]==876 and v['phase_boundary_Q']==750 and v['previous_phase_T']==19215
        assert v["ops_replayed"]["HMR"]*102400==v["weighted_HMR_coefficients_replayed"]
        assert v['peak_RSS_bytes']<400_000_000
        assert v["known_T"]==count(v["ops_replayed"])+19215
        assert v["known_T"]==[202524,183396,219684,213540,204510][index]
        assert v["known_T"]==sum(v["prices_per_half_including_F3"])+2*v["pack_T_each"]+19215
        for rev in (False,True):
            block=[z for z in v["cost_per_stage"] if z['reverse']==rev]
            assert sorted(z["r"] for z in block)==list(range(3,36,2))
            assert all(z["T"]==count(z["ops"]) and z["Q"]<=876 for z in block)
            pieces=[z for z in v.get("divide_merge",[]) if z["back"]==rev]
            if index>=2:
                assert sorted(z['r'] for z in pieces)==list(range(5,36,2))
                for z in pieces:
                    r=z["r"];m=r-2;i=35-r
                    free=(876-(840 if i<6 else 855-3*i))//12
                    B=max(3,free-1)
                    fee=42*(m+(m+B-1)//B) if rev and index==4 else 42*(3*((r-3)//2)+3*int(rev))
                    assert z["T"]==count(z["ops"])==fee and z["Q"]<=876
                    if index==4 and rev:
                        blocks=[min(B,m-k) for k in range(0,m,B)]
                        assert z["ops"].get("HMR",0)==12*sum((b-1 if b>=4 else int(b==3)) for b in blocks)
                if index!=4 or not rev:assert all(z["Q"]<=864 and z["ops"].get("HMR",0)==24*int(not rev) for z in pieces)
            parts=sum(z["T"] for z in pieces+block)+f3["reverse" if rev else "forward"]["T"]
            assert parts==v["prices_per_half_including_F3"][int(rev)]
        states.append(v)
    one,two,three,rem,last=states
    assert one["known_T"]-two["known_T"]==19128
    assert three["known_T"]-rem["known_T"]==6144 and rem["known_T"]-last["known_T"]==9030
    assert three["divide_merge"]==rem["divide_merge"]
    fixed=sum(rem['divide_merge_T'])
    assert fixed==36288
    evals=2*sum(234+(42*(3*m-1) if m>1 else 0) for m in range(1,34,2))
    assert evals==79188
    evals=0
    for m in range(1,34,2):
        i=33-m
        cap=(876-(840 if i<6 else 855-3*i))//12
        for rev in (0,1):
            B=max(3,cap+rev)
            g=(3*m-5)//2+4+(m-2)+(m-2+B-1)//B if m>=3 else 0
            evals+=234+42*g
    assert evals==73518
    bill=dict(F3_complete=1750,F35_through_F5_division=17136,F35_through_F5_merge=15792,
        contractions=25704,ordered_quadratic_conversions=9809,cofactor_evaluation_and_scaling=evals,
        updates=39864,packing=1722,phase_inherited=19215)
    assert sum(bill.values())==last["known_T"]
    assert last["weighted_HMR_coefficients_replayed"]==18776*102400
    same=one["known_T"]+fixed
    assert same-last["known_T"]==34302
    R0=D(prior["PROJECTED"]["R0"]);caps=[]
    for q in [876,877,889]:
        cap=D(290000000000)/R0/(q*q)
        left=cap-last["known_T"]
        caps.append(dict(Q=q,total_exclusive=float(cap),remaining_exclusive=float(left),
                         largest_integer_remaining=int(left),per_selector_if_H_were_free=float(left/32)))
    out=dict(CERTIFIED=prior["CERTIFIED"],VERIFIED=dict(
        scope="F3, quotient, merge, all amplitude components and packing. The R2 phase is imported on exactly the same boundary. H and the XOR selectors for r >=5 and their inverses are classical references without gate costs.",
        prior=dep,weighted=102400,directed=40,cohort_sha256=last['pair_sha256'],matched_boundary_pairs=len(last["cut_hashes"]),
        peak_Q_implemented=last["partial_peak_Q"],peak_RSS_max_replay_bytes=max(z['peak_RSS_bytes'] for z in states),
        disjoint_charges_T=bill,known_T=last["known_T"],
        F3_T=[f3[k]["T"] for k in ("forward","reverse")],F3_test_rows=f3["rows"],
        rechecked_HMR_weighted=last["weighted_HMR_coefficients_replayed"],prior_phase_HMR_per_row=last["old_phase_HMR_per_input"],
        value_errors=0,unpaid_HMR=0,
        like_for_like=dict(initial_arithmetic_plus_identical_split_T=same,
          transposed_evaluations_gain=14016,shorter_updates_gain=5112,common_remainder_incremental_gain=6144,
          longer_blocks_cofactor_gain=5670,longer_blocks_merge_gain=3360,net_component_saving_T=34302,full_program_net_saving_T=None),
        paired_ordered_F35_apart_from_selector_T=[last["cost_per_stage"][i]["T"]+last["divide_merge"][j]["T"] for i,j in [(0,0),(-1,-1)]],
        replay_T={k:z["known_T"] for k,z in zip(["old_with_F3","transposed_with_F3","transposed_including_divisions","shared_remainder_including_divisions","variable_length_including_divisions"],states)},
        remaining_first_selector_scratch_bits=12),PROJECTED=dict(
        R0=str(R0),target_score_exclusive=290000000000,caps=caps,
        missing="H and inverse plus 16 two-word XOR selectors for odd r=35 through 5, forward and reverse.",
        full_T=None,full_Q=None,score=None,build_allowed=False))
    joined=ver("q2chain")
    assert joined["shared_weighted"]==102400 and joined["directed"]==40
    assert all(joined[k]==ref[k] for k in ("pair_sha256","initial_sha256","locator_sha256","phase_boundary_Q"))
    assert joined["cuts"]==ref["cut_hashes"] and joined["peak_RSS_bytes"]<400_000_000
    domain=read(base/"astra_domain"/"receipt.json")["VERIFIED"]
    assert domain["interpolation"]["rank"]==12951
    assert domain["F3"]["x_sha256"]==f3["x_sha256"] and domain["F3"]["T_both"]==1636
    assert domain["F3"]["weighted_HMR_coefficients"]==50790400
    assert ver("raise_degree")[0]["powers_sha256"]==domain["interpolation"]["powers_sha256"]
    assert ver("planes64")["tests"][-1]["rank"]==12
    budgets={};layouts={}
    for key in ["sp","ab"]:
        report=joined["layouts"][key]
        assert report["partial_peak_Q"]==876 and report["unpaid_HMR"]==report["restoration_errors"]==0
        assert report["phase_T_imported"]==19215 and report["packing_T_both"]==1722
        total=report["known_T"]
        assert total==count(report["ops_excluding_phase"])+19215
        assert report["weighted_HMR_coefficients_replayed"]==report["ops_excluding_phase"]["HMR"]*102400
        assert len(joined["levels"])==34 and total==sum(z[key]["T"] for z in joined["levels"])+19215+1722
        for z in joined["levels"]:
            assert z[key]["T"]==count(z[key]["ops"]) and z[key]["Q"]<=876
            if z["r"]==3:assert z[key]["T"]==(1446 if z["reverse"] else 1403)
        assert total==(184614 if key=="sp" else 182794)
        halves=[sum(z[key]["T"] for z in joined["levels"] if z["reverse"]==rev) for rev in [False,True]]
        layouts[key]=dict(selector="s,p all r>=5" if key=="sp" else "a,b for r>=9 and s,p for 7 and 5",
            known_T=total,level_sums_forward_return=halves,packing_both=1722,prior_phase=19215,
            selector_scratch_initial=12,price_F35_without_selection_T=[z[key]["T"] for z in joined["levels"] if z["r"]==35],
            weighted_HMR_coefficients_replayed=report["weighted_HMR_coefficients_replayed"])
        budgets[key]=[]
        for q in (876,877,889):
            cap=D(290000000000)/R0/(q*q)
            left=cap-total
            budgets[key].append(dict(Q=q,total_exclusive=float(cap),remaining_exclusive=float(left),
                                 largest_integer_remaining=int(left)))
    sp=layouts["sp"]["known_T"];ab=layouts["ab"]["known_T"]
    assert same-sp==54198 and sp-ab==1820
    out=dict(CERTIFIED=prior["CERTIFIED"],VERIFIED=dict(
        scope="F3 and the full arithmetic around the two selector interfaces. H and the XOR selectors r>=5 remain CPU-only. Previous phase already tested on identical packed state.",
        previous_archive=dep,weighted=102400,directed=40,cohort_sha256=joined["pair_sha256"],matched_boundaries=17,
        partial_peak_Q=876,max_replay_RSS_bytes=max(joined["peak_RSS_bytes"],out["VERIFIED"]["peak_RSS_max_replay_bytes"]),
        layouts=layouts,F3_T=[797,839],F3_test_rows=118821,zero_value_or_HMR_errors=True,
        initial_arithmetic_with_same_split_T=same,SP_like_for_like_component_gain_T=same-sp,
        SP_intermediate_T=[238812,219684,213540,204510,sp],
        additional_AB_difference_unpriced_selector_change_T=sp-ab,phase_HMR_inherited_per_input=18705),
        PROJECTED=dict(R0=str(R0),target_score_exclusive=290000000000,caps=budgets,
        missing="H, selectors at odd r=35 through 5, plus all inverses",full_Q=None,full_T=None,
        net_gain_against_76=None,score=None,build_allowed=False),
        prior_evaluations={"VERIFIED":out["VERIFIED"],"PROJECTED":out["PROJECTED"]})
    (base/'RESULTS.json').write_text(json.dumps(out,indent=2)+"\n",encoding='utf-8')
    print("VERIFIED",layouts)
    print("PROJECTED",budgets)
if __name__=="__main__":main()
