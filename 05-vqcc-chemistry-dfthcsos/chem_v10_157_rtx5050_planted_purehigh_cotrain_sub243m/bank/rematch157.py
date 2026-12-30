# SPDX-License-Identifier: Apache-2.0
"""Reassign the one-body rows while preserving the bank98 code."""
import os
os.environ.update(SHAPE144='15_95_29',CUDA_VISIBLE_DEVICES='',SEARCH144='1',CPU_SEARCH144='1',V7_FAST='1')
import working_set
limit=working_set.limit_rss
working_set.limit_rss=lambda mib:limit(min(mib,320))
import engine144 as eng
from fit144 import *
import soft144
soft144.install()
raw,inp=eng.context()
path=HERE/'work'/'15_95_29'/'H1-dense15'
cfg=json.loads((path/'config.json').read_text())
spec=cfg['chains']
raw.e=np.load(path/'screen.npz')['tree_edges']
q,w,o=loadq(path/'screen.npz')
derive(q,spec)
verify_partition(q,spec)
q=two(raw,q,w,spec,12)
w=exact_refit(decode(q[76:],raw.e),w,raw.target,6)
q,w,o=fresh(raw,path,q,w,spec,.10,966)
verify_partition(q,spec)
records={}
save(raw,path,'rematch',q,w,o,records,inp)
for j,(n,alpha,eta,cut) in enumerate(((160,3.8,1.e-6,.0195),(195,9.,2.e-7,.01984))):
    w,o,_=fit(raw,q,w,o,n,alpha,eta,cut)
    save(raw,path,'couple'+str(j),q,w,o,records,inp)
best=min(records.values(),key=lambda z:max(z['official']['error_1'],z['official']['error_2']))
import shutil
shutil.copyfile(HERE/best['path'],HERE.parent/'checks/H1-rematch.npz')
savejson(path/'rematch_partition.json',spec)
eng.stats('rematch')
