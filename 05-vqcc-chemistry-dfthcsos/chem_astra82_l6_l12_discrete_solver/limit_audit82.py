# SPDX-License-Identifier: Apache-2.0
from extend_audit82 import *
def finish():
    data=read('all_verified')
    for p,r in data['traces'].items():assert sha(p)==r['sha256']
    checked.update(data['traces']);archives.update(data['archives'])
    files.update(data['trace_receipts']);linked.update(data['passes'])
    a.base_cc=evidence('gauge','angle')['ccx']
    one=[r for r in rows('single_recovery.csv') if r['id']!='limit16']
    one.append(single('limit16',16,12,'extended'))
    csvwrite('single_recovery.csv',one)
    series=[r for r in rows('multi_follower_scaling.csv') if r['protocol']!='low16']
    last=0.
    for n,name in enumerate(('limit16','low16_02'),1):
        row=multi(name,16,12,n,'low16')
        row['marginal_e2_per_follower']=row['delta_e2_mHa']-last
        last=row['delta_e2_mHa']
        series.append(row)
    csvwrite('multi_follower_scaling.csv',series)
    # The locked transition used as input in both experiments must coincide.
    q0=np.load('tables/limit16.npz')['angle_words']
    q1=np.load('tables/low16_02.npz')['angle_words']
    assert np.array_equal(q0[:,65:70]^q0[:,70:],q1[:,65:70]^q1[:,70:])
    save('results/final_verified.json',dict(archives=archives,passes=linked,traces=checked,trace_receipts=files,peak=check()))
if __name__=='__main__':finish()
