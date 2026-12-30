# SPDX-License-Identifier: Apache-2.0
"""Round 2 full converter + 4026-point test scan + return."""
from delay33 import *
sc=lib('scan_joint',PARENT/'chair/scan.py',pins['chair/scan.py'])
if __name__=='__main__':
    quick='--fast' in sys.argv
    v=sc.execute(quick,program)
    if not quick:
        a=read(PARENT/'receipts/scan.json')['VERIFIED']
        b=read(HERE/'receipts/delay.json')['VERIFIED']
        for k in ('rows','input_sha','output_sha','scan','peak_Q'):
            assert v[k]==a[k]
        assert v['S3_T']==b['total_T']==146592
        assert v['sign_lane_pairs']==b['sign_lane_pairs']+40260*v['rows']
        assert v['total_T']==a['total_T']-b['delta_from_scalar']
    write_result('delay_scan',v,scope='Physical S3 with fixed probe at 4026 points and return. R32 separate public opening unchanged. Static costs only.')
