# SPDX-License-Identifier: Apache-2.0
"""Repay whole native F4/F8 mask records on their exact restored operands inside the submitted source."""
from pathlib import Path
def fix(ef,negative):
    code=ef.read_text()
    def sub(old,new):
        nonlocal code
        assert code.count(old)==1,old
        code=code.replace(old,new)
    sub("multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)), mU)\n        for mask in scaled_masks: b.free(mask)","R['original_F4_masks']=(mU,*scaled_masks)")
    sub("mu = hmr_word(b, u); pinv(b, Ui, mu); b.free(mu)","R['original_F8_unit_mask'] = hmr_word(b, u)")
    line='        n2, d2, e2 = u, v2, w2'
    sub(line,line+"\n        old_u=R.pop('original_F8_unit_mask');b.cz(old_u,u);b.free(old_u)")
    line='        nA, dA, eA = U, a, bw'
    sub(line,"        previous=R.pop('original_F4_masks')\n        for j,(w,m) in enumerate(zip((U,a,bw,S68,S69),previous)):\n            if not ("+str(negative)+" and j==1):b.cz(w,m)\n            b.free(m)\n"+line)
    ef.write_text(code)
    # The two eliminated native phase call sites were first and second in
    # the validated held trace. The other three relative phase sites retain
    # their calibrated marker identifiers and all physical inverse ordinals.
    hp=ef.with_name('reciprocal_scalar_handoffs.py');h=hp.read_text();assert h.count('nphase=0;ninverse=0')==1
    hp.write_text(h.replace('nphase=0;ninverse=0','nphase=2;ninverse=0'))
