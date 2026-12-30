# SPDX-License-Identifier: Apache-2.0
"""Combine independent isolated tests with a conditional, disjoint ledger."""
from field import HERE,load,sha

def combine(rows,anchor):
    cert=load(HERE/"certificate.json")["VERIFIED"]
    assert cert["anchor"]==anchor
    weighted=load(HERE/"weighted.json")["VERIFIED"]
    history=load(HERE/"historical.json")["VERIFIED"]
    assert weighted["range"]==[0,102400] and history["range"]==[102400,102414]
    for q in (weighted,history):
        c=q["counts"]
        assert c["rows"]*33==c["steps"] and c["rows"]*32==c["edges"]
        assert q["value_or_outer_coefficient_errors"]==0
        assert c["nonzero_unpaid_half_coeffs"] and c["nonzero_unpaid_C_coeffs"]
    assert weighted["counts"]["zero"]==128753 and weighted["counts"]["changed"]==42131
    assert history["counts"]["zero"]==14 and history["counts"]["changed"]==5
    # All helpers start and end at zero. 'free' after HMR records a
    # physical release, not forgiveness of the classical sign debt.
    plan=[
      ("adjoint K, swap and HMR a",24,0,99),
      ("n, kept",12,12,42),
      ("conjugate scale both halves, HMR Y",24,12,84),
      ("C, then HMR n and pay on d",18,6,15),
      ("fresh17, keep inverse and w3",19,15,17),
      ("scale four quarters, HMR, pay on C",21,15,60),
      ("HMR inverse on C,w3 and retire w3",15,6,2),
      ("HMR C, two external debts remain",6,0,0)]
    fallback=[("rebuild n, pay C and Y, HMR n on d",12,0,42)]
    def total(steps):
        live=peak=t=0
        for label,local_peak,out,cost in steps:
            assert max(live,out)<=local_peak
            peak=max(peak,local_peak)
            live=out
            t+=cost
        assert not live
        return t,peak+anchor["synthesis_return"]["entry"]
    assert total(plan)==(319,889) and total(plan+fallback)==(361,889)
    assert sum(42*r+338 for _,r,_,_ in rows)==anchor["synthesis_return"]["static_T"]
    assert sum(42*r for _,r,_,_ in rows)==24948
    assert 865+12+21==898
    proof=cert["proof"]["aggregate"]
    n=len(rows)
    base=n*338
    delta=base-n*319
    assert delta==627 and n-1==proof["boundaries"]
    prob=(2**24-1)/2**24
    forecast={
      "point_return_T":24948,
      "unpaid_closing_body_T":319,
      "rebuild_closing_T":361,
      "rebuild_stage_return_T":24948+n*361,
      "rebuild_both_T":27720+24948+n*361,
      "rebuild_static_extra_T":n*(361-338),
      "peak_Q":889,
      "unreleased_n_peak_Q":898,
      "adaptive_grid_upper_saving_uniform_masks":delta-(n-1)*prob*proof["mask_adaptive_grid_extra_CCZ"],
      "fixed_grid_upper_saving_uniform_masks":{k:delta-(n-1)*(4095/4096)*v["arbitrary_affine_CCZ"]
          for k,v in proof["extra_CCZ"].items()},
      "scope":"Optimistic upper bounds only for a local affine-CCZ repair after the stated norm release. Child payment and final edge granted free. No new score.",
      "build":False,"net_saving":None}
    assert forecast["adaptive_grid_upper_saving_uniform_masks"]<500
    assert all(v<500 for v in forecast["fixed_grid_upper_saving_uniform_masks"].values())
    return {"VERIFIED":{"scope":"Isolated algebra, binary masks and logical allocations, not full decoder simulation",
              "proof":proof,"child":cert["proof"]["child"],"bit":cert["bit"],
              "weighted":weighted["counts"],"historical":history["counts"],
              "schedule_fields":["operation","local_peak","out","T"],"incomplete":plan,"fallback":fallback,
              "hashes":{f:sha((HERE/f).read_bytes()) for f in ("certificate.json","historical.json","weighted.json",
                  "field.py","obstruction.py","bits.py","replay.py","your_driver.py","results.py")}},
            "PROJECTED":forecast}
