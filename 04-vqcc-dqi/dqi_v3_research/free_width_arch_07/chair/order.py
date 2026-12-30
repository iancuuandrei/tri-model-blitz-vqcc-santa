# SPDX-License-Identifier: Apache-2.0
from local7 import *
import fixed,ordered
def main():
    check6()
    src=data6();fast='--fast' in sys.argv
    if fast:src=src[-1090:]
    frames=fixed.refs(src);table={}
    for mode in ('prefix','fixed'):
        r=fixed.test(frames,mode,ordered)
        if not fast:
            old=rec7('fixed')['VERIFIED'][mode]
            for k in ('control_sha','input_sha','output_sha','active','peak_Q'):
                assert r[k]==old[k]
            r['local_reduction']=old['counted_both_T']-r['counted_both_T']
        table[mode]=r
    if fast:return
    done7('order',dict(**table,scope='Streamed polar corrections and a new pair order at degree 2. Same two controlled problems and mask as fixed. Both circuits checked at every intermediate cut.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
