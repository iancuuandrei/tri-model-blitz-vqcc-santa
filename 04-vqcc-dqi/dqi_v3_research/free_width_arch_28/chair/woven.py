# SPDX-License-Identifier: Apache-2.0
"""Single simulation, from the R13 simple tape through phase and back.
All HMR payments from the column and converter stay in the same simulator."""
from pair_scan import integrated,finish,sys
import idle28 as prefix
def run():
    v=integrated('--fast' in sys.argv,True,876,folded=prefix)
    assert v['total_T']==207559
    finish('woven',v,scope='Supplied q tape on the entire weighted cohort. No credit for the preparation oracle, irregular clocks or singular recovery.')
if __name__=='__main__':run()
