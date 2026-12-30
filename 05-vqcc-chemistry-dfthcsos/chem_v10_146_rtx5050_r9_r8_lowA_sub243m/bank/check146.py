# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss,peak_rss
limit_rss(200)
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['SHAPE144']='9_127_48'
from project96 import *
from portfolio144 import allarms
import fit144
rng=np.random.default_rng(146)
for n in (19,28,32):
 q=rng.integers(0,128,(n,2,5),dtype='u1')
 h=rng.uniform(0,1,size=q.shape)
 d=omega_delta(q,h)
 assert d.shape==(n,5)
 bank.materialize(bank.pack5(d),GP,12)
 print(n,'passed',peak_rss())
for s in ('H1','H4full','H6_5xL12','B1fit','F3','F4','F5'):
 print(s,allarms()[s]['chains'])
assert peak_rss()<=240000000
