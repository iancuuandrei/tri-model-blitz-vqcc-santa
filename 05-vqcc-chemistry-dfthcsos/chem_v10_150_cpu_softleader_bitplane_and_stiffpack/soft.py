# SPDX-License-Identifier: Apache-2.0
from refit import *
from t_hyperplane_140 import contract_general
from car5_quad_143 import canonicalize_with_car5,make_car5_quad_rows
def soft(f,m,k,propagate):
 q=f['angle_words'].copy()
 orig=q.copy()
 stops={6:9,9:11,11:13,13:15}
 test=[6,9,11,13] if k==0 else [k]
 for j in test:
  mask=np.zeros(5,'u1')
  for i in range(30-m):mask[4-i%5]|=1<<(i//5)
  a=q[:,5*j-5:5*j];b=q[:,5*j:5*j+5]
  delta=(a^b)&mask
  for l in range(j,stops[j] if propagate else j+1):
   q[:,5*l:5*l+5]^=delta
  assert np.all(((a^b)&mask)==0)
  assert len(contract_general(a^b,4)[1])==m
 if propagate:
  for i in [4,5,7,8,10,12,14]:
   assert np.array_equal(q[:,i*5:i*5+5]^q[:,i*5-5:i*5],orig[:,i*5:i*5+5]^orig[:,i*5-5:i*5])
 return q
def local_split(f,n,L,k):
 q=f['angle_words'].copy()
 for j in ([k] if k else range(15)):
  z=q[:,5*j:5*j+5];stride=16//L
  for lo in range(0,len(z),stride):
   block=z[lo:lo+stride]
   for bit in range(n):
    v=np.count_nonzero(block&(1<<bit),axis=0)*2>len(block)
    block[:]=(block&(127-(1<<bit)))|(v.astype('u1')<<bit)
 return q
def task(key):
 tasktag,name,ks,ms=key.split('_')
 f=inputs(name);k=int(ks);m=int(ms)
 if tasktag.startswith('splt'):
  f=update(f,angle_words=canonicalize_with_car5(vectors(f),f['tree_edges'],make_car5_quad_rows(1473)))
  q=local_split(f,m,int(tasktag[4:]),k)
 elif tasktag=='abs':
  q=f['angle_words'].copy()
  for i in range(0,1472,16):
   for mask in {12:[9,11,13],13:[14,15],14:[15]}[m]:
    h=q[i:i+16,5*k:5*k+5]
    subset=[a for a in range(16) if a&mask==a]
    h[mask]^=np.bitwise_xor.reduce(h[subset],axis=0)
  assert len(contract_general(q[:,5*k:5*k+5],4)[4])==m
 else:q=soft(f,m,k,name=='148')
 count=int(np.sum(f['angle_words']!=q))
 cand=update(f,angle_words=q)
 fitted,z=optimize_fit(cand,65,16)
 z.update(changed_words=count,key=key,sha256=g.sha256_bytes(q.tobytes()))
 g.safe_dump_json(f'chem/{key}.json',z)
 print(key,count,z['pre']['e1_mHa'],z['pre']['e2_mHa'],z['post']['e1_mHa'],z['post']['e2_mHa'],z['post']['pass'],flush=True)
 if z['post']['pass'] or tasktag=='soft' and k in [0,13]:
  np.savez(f'chem/{key}.npz',**fitted)
if __name__=='__main__':run(sys.argv[1:],task)
