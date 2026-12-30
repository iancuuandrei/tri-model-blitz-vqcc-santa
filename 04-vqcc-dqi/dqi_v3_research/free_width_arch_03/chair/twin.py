# SPDX-License-Identifier: Apache-2.0
"""Expand the member's optimized sample to the entire reference cohort."""
from common import *
from astra_blocks import check as ab
def main():
    src=source()
    prices=ab.twin_price()
    choice=prices['screens']['shared']
    plan=choice['cuts']
    assert tuple(plan)==(22,26,30,34,35)
    directed=ab.twin_test(extras(),plan)
    local=ab.twin_test(src,plan,True)
    baseline=receipt('sweep')['VERIFIED']
    for name,row in (('local',local),('designed',directed)):
        assert row['mismatches']==0
        assert row['inverse_frame_sha']==row['frame_sha']==baseline[name]['frame_sha']
        assert row['final_DQ_sha']==baseline[name]['final_DQ_sha']
        print('VERIFIED twin',name,row['cases'],row['final_DQ_sha'],flush=True)
    done3('twin',dict(scope='Full rerun of the shared boundary recurrence. All gates and controls remain unpriced here.',
         source_hash=sha(src),weighted=102400,historical=14,local=local,designed=directed,
         member_script=digest(HERE3/'astra_blocks'/'check.py')),
         dict(screens=prices['screens'],complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
