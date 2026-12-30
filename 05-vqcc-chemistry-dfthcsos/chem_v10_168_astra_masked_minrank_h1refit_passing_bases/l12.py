# SPDX-License-Identifier: Apache-2.0
from islands import *
from d3_pass_b6_b14 import make_bitplane_sep_with_uv
from gl_general_153 import convert_words_to_car5,make_car5_quad_rows
def mixed(n):
 f=load(n);q=f['angle_words'].copy()
 if n in names[1:3]:
  q,err=convert_words_to_car5(q,f['tree_edges'],make_car5_quad_rows(len(q)))
  assert err<1e-12
 cost=np.load(n+'.cost.npy')
 specs=[]
 for b,k in [(10,5),(12,10)]:specs.append(project(q,cost,b,b,k,2,168+b,1))
 b=14;prev,curr=pair(q,b);c=cost[:,70:75].copy()
 c[:76]=np.minimum(c[:76],np.tile(4.**np.arange(6)*.0001,(76,5,1)))
 yy,ec,_=h.make_batch_l12_weighted(prev,curr,c,h_start=2,active_bitplanes=[(l,i) for l in range(5) for i in range(2+(l<4),6)])
 for l in range(5):
  for bit in range(2+(l<4)):
   y,a,_=h.make_bitplane_separable_weighted((prev[:,l]>>bit)&1,(yy[:,l]>>bit)&1,c[:,l,bit],h_start=2,mode="bank_const",seed=168+l)
   yy[:,l]^=(y^((yy[:,l]>>bit)&1))<<bit
   ec+=a
 q[:,70:75]=yy
 specs.append(dict(batch=14,fb=2,cost=ec,core=ranks(q,14)))
 print(n,[s['core'] for s in specs],flush=True)
 f={**f,'angle_words':q}
 pre=h.eval_official_raw_fcidump(f);t=refit(f,specs)
 post=h.eval_official_raw_fcidump(t);print(n,post,flush=True)
 tag='L12_'+n
 np.savez(tag+'.npz',**t)
 dump(tag+'.route.json',dict(name=tag,base=n,pre=pre,post=post,specs=specs))
 for b in [10,12,14]:assert ranks(t['angle_words'],b)==specs[(b-10)//2]['core']
if __name__=='__main__':
 for n in sys.argv[1:]:mixed(n)


