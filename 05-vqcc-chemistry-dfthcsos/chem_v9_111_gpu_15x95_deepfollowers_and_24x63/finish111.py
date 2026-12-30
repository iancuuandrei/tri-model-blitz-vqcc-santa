# SPDX-License-Identifier: Apache-2.0
"""Replay the non-promoted 40-angle placement control and finish the
prefix extension run after replacing the native placement libraries."""
from extend import *
import quartets
def finishrun(p):
    quartets.projection(p,'q10_safe','F10',9805)
    flush()
    polish(p,'dual7','fit_dual7_2','dual7_close')
    flush()
    for name,spec in [('trio4','8-24'),('trio7b','3-28+4-28+6-28+8-28'),('trio10','2-29+3-29+4-29+5-29+6-29+7-29+8-29')]:
        grow(p,'trio20_0','fit_trio20_0_1',name,spec)
        flush()
        if Path('halt').exists():return
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:compiled();finishrun(Problem())
    finally:finish()
