# SPDX-License-Identifier: Apache-2.0
"""Fresh controls on the unchanged guides and #92 witnesses, without Torch."""
from receipt92 import *
PILOT=HERE.parent/'chem_astra_gpu92_v8omega_pilot'
NAMES=['omega_37_16_12_2','local_42_80_8_2_swap']
PASSING=['omega_37_16_12_1/deep_gauge','omega_42_16_12_1/primary_one_gauge','local_42_80_8_1_swap/reopen5_pairs_gauge']
def main():
    checkenv()
    inputs=load()
    records={}
    for c in (37,42):
        r=table(sources()[c][1],inputs)
        known=json.loads((PILOT/f'baseline_{c}.json').read_text())['table']
        assert r['sha256']==known['sha256'] and r['official']==known['official'] and r['passes']
        records['base'+str(c)]=r
    for name in NAMES:
        assert digest(HERE/'prep'/name/'seed.npz')==digest(PILOT/'prep'/name/'seed.npz')
        assert digest(HERE/'prep'/name/'meta.json')==digest(PILOT/'prep'/name/'meta.json')
    for name in [NAMES[0]+'/primary', NAMES[0]+'/reopen3',NAMES[1]+'/primary']+PASSING:
        path=PILOT/'runs'/name/'table.npz'
        r=table(path,inputs)
        old=json.loads(path.with_suffix('.cpu.json').read_text())
        assert r['official']==old['official'] and r['sha256']==old['sha256']
        records[name]=r
    savejson(HERE/'controls.json',records)
    print('Independent control receipts',len(records),cpu_info())
if __name__=='__main__':main()
