# SPDX-License-Identifier: Apache-2.0
"""Check all fixed inputs against their exact source files, including the compiler snapshot."""
import guard140
from common import *
def sources():
    parent=ROOT.parent
    c144=next(parent.glob('chem_v10_144_rtx5050_*'));c143=next(parent.glob('chem_v10_143_neon*'))
    c142=next(parent.glob('chem_v10_142_rtx5050_*'))
    files={}
    for v in ['35','37']:files['inputs/base'+v+'.npz']=parent/'chem_v10_a100_overnight/job04c_winners'/('11_127_'+v)/'candidate.npz'
    for k,v,n in [('H1','35','2'),('H4full','37','2'),('H2B3','35','3'),('H4full','35','3')]:
        files['inputs/'+k+v+'.npz']=c144/'work'/('11_127_'+v)/k/'scale'/('scale'+n+'.npz')
    files.update({'M.npy':c142/'M.npy','context.npz':c142/'context.npz','v9_lock.py':c142/'v9_lock.py','followers.py':c142/'followers.py','bank/lock144.py':c143/'cache89_143.py','bank/priority66_143.py':c144/'priority66_143.py','bank/bank98.py':c144/'bank98.py','bank/coset93.dll':c144/'coset93.dll','bank/price98.dll':c144/'price98.dll','bank/regrow98.py':c144/'regrow98.py','bank/relax98.py':c144/'relax98.py','trellis96.dll':c142/'trellis96.dll'})
    checked=[]
    for local,path in files.items():
        a,b=sha(ROOT/local),sha(path)
        assert a==b,local
        checked.append(dict(local=local,source=str(path),sha256=a))
    save('receipts/sources147.json',dict(checked=checked,official_144_sha256=sha(c144/'official.json'),official_144_score=json.loads((c144/'official.json').read_text())['score'],peak_rss=guard140.peak_rss_bytes()))
    print('Matched',len(files),'source hashes',guard140.peak_rss_bytes())
if __name__=='__main__':sources()
