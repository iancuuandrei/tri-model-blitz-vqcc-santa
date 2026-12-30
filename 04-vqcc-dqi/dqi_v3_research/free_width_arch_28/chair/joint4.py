# SPDX-License-Identifier: Apache-2.0
"""Full mixed-input test. Four real low jet components and a 31-digit
prepared suffix. Neither test fixture nor degree history controls any gate.
"""
from start4 import *
from conjugate import Column
class Mixed:
    family=staticmethod(family)
    @staticmethod
    def synth(s,regs):
        d={}
        f=four(s,regs,d,False)
        assert f==[757,535,711,542] and s.live==840
        out,stash,_=Column.synth(s,regs)
        return out,(d,stash),0
    @staticmethod
    def undo(s,regs,record):
        d,stash=record
        Column.undo(s,regs,stash)
        b=four(s,regs,d,True)
        assert b==[1309,928,984,542] and not d
def mixed(quick,tape):
    t,p,raw,oracle,desc=rotated(quick,tape)
    details=dict(desc,prepared_q_digits=31,series_input_digits=4,reference_tape_sha=sha(t))
    return partial(t,raw),p,raw,oracle,details
def main():
    q='--fast' in sys.argv
    v=integrated(q,True,876,folded=Mixed,make_input=mixed,gain=gains())
    assert v['total_T']==207559+6308
    finish('joint4',v,scope='Four raw jet coordinates plus 31 supplied q digits. Front input transformation (public CX only) isolated in start4. No physical formation of the suffix.')
if __name__=='__main__':main()
