# SPDX-License-Identifier: Apache-2.0
"""Independent external positive control. Never used as an optimizer seed."""
from working_set import limit_rss
limit_rss(1040)
from receipt92 import *
from codes92 import prove,bank
def main():
    folder=HERE/'control85'
    folder.mkdir()
    src=HERE.parent/'chem_astra85_omega_coupled_cotrain'
    path=src/'tables/V9_42_2_16_12.npz'
    pin=json.loads((src/'receipts/V9_42_2_16_12.json').read_text())
    assert digest(path)==pin['sha256']=='d83c66f576cf8de1b5d8d9e8fcfaa34b2451c4d70c46ad05bfa45e15ecf6b08d'
    r=table(path,load())
    assert r['passes'] and all(abs(v-r['official'][k])<1e-10 for k,v in pin['official'].items())
    q=np.load(path)['angle_words']
    meta=dict(kind='omega',d=16,L=12,depth=2,code=dict(P=bank.output_basis(16,87).tolist()))
    proof=prove(q,meta,folder)
    r.update(proof=proof,external=True,process=cpu_info())
    savejson(folder/'cpu.json',r)
    print(r['official'],[p['ccx'] for p in proof])
if __name__=='__main__':main()
