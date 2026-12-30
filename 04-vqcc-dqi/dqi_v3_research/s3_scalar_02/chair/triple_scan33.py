# SPDX-License-Identifier: Apache-2.0
"""Physical connection to the scan across all weighted inputs."""
from triple33 import *
sc=lib('scan_joint',PARENT/'chair/scan.py',pins['chair/scan.py'])
if __name__=='__main__':
    quick='--fast' in sys.argv
    v=sc.execute(quick,program)
    if not quick:
        a=read(PARENT/'receipts/scan.json')['VERIFIED']
        b=read(HERE/'receipts/triple.json')['VERIFIED']
        for k in ('rows','input_sha','output_sha','scan','peak_Q'):
            assert v[k]==a[k]
        assert v['S3_T']==b['total_T']==173904
        assert v['sign_lane_pairs']==(b['HMR_forward']+b['HMR_return']+40260)*v['rows']
        assert v['total_T']==v['S3_T']+44027
    write_result('triple_scan',v,scope='Physical S3 with fixed probe at 4026 points and return. R32 separate public opening unchanged. Static costs only.')
