# SPDX-License-Identifier: Apache-2.0
"""Late stage after independently screening terminal and shallow layouts."""
from high111 import *
from portfolio import series
def run(p):
    for tag in ['tail7_2','q2','q7']:
        refine(p,tag,'high_'+tag,10 if tag!='q7' else 6)
        flush()
        if Path('halt').exists():return
    for name,spec,seed,n in [
        ('hy7','4-28+5-28+7-28+8-28+10-28+12-28+14-16',8232,6),
        ('hy3','10-22+12-22+14-16',9053,4),
        ('hy2','12-18+14-16',3701,5),
        ('hy3b','10-20+12-20+14-16',6947,5),
        ('hy6','4-28+6-28+8-28+10-28+12-28+14-16',6473,4)
    ]:
        series(p,name,spec,seed,n,choice=2)
        if Path('halt').exists():return
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:remap.initialize();run(Problem())
    finally:finish()
