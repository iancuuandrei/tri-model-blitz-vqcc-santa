# SPDX-License-Identifier: Apache-2.0
from emit import *
for name in ['12_111_35','11_127_35']:
    path=Path(f'chem/{name}_continuous_P11_m20_m16_m14_independent.npz')
    q=np.load(path)['angle_words']
    for i,m in [(5,20),(9,16),(13,14)]:
        k='real_'+str(len(q))+'_m'+str(m)
        if not Path(f'proofs/{k}.json').exists():
            x,y=q[:,5*i-5:5*i],q[:,5*i:5*i+5]
            _,meta=emit(k,x,y,dict(source_sha=g.sha256_file(path),A=len(q),L=15,m=m,shared=False,batch=i))
            assert meta['n_planted_high']==5 and meta['rank']==m

