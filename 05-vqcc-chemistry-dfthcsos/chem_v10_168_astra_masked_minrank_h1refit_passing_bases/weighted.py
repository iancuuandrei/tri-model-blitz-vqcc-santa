# SPDX-License-Identifier: Apache-2.0
from islands import *
def assign(og,edges,H,specs):
 # Hungarian matching within each car5 class allows H1 rows with tiny
 # eigenvalues to absorb residual parity errors. Cost = local tangent norm.
 u=h.decode_u(og,edges);ev,V=np.linalg.eigh(H);_,j=linear_sum_assignment(-abs(u@V))
 mass=u**2@h.splitmass(edges).T
 wt=(1e-14+mass)*ev[j,None]**2
 car=((og>>5)^(og>>6))&1
 cost=np.where((car[:,None,:]==car[None,:,:]).all(-1),0.,1e8)
 for sp in specs:
  b=sp['batch'];P=np.array(sp['P'],np.uint16)
  y=synd(bits(np.bitwise_xor(*pair(og,b))),P)
  diff=y[:,None]^np.array(sp['target'],np.uint16)
  weights=(wt[:,5*b:5*b+5,None]*(4.**np.arange(6))).reshape(76,30)
  d,_=decoder(weights,P,sp['k']);cost[:,16*sp['fb']:]+=d[np.arange(76)[:,None],diff][:,16*sp['fb']:]
 _,idx=linear_sum_assignment(cost.T)
 return og[idx].copy(),wt[idx]
def weighted(f,specs):
 t=h.fit_w_cpu(f,it=65);q=f['angle_words'].copy()
 mask=np.zeros((76,75,6),bool)
 t=h.gap_retract_cpu(soft.soften_offset_cpu(t,.0025),aim)
 w,C,S,beta=native_inputs(t);X=h.tensor_X(h.decode_u(q[76:],t['tree_edges']),w)
 H=h.RAW['h']-56.5*S+beta*np.eye(76)-h.unpack_sym(C.ravel()@X)
 car=((q[:76]>>5)^(q[:76]>>6))&1
 og=soft.one_grid_car5_cpu(H,t['tree_edges'],car,share=.12,inner=35)
 og,wt=assign(og,t['tree_edges'],H,specs)
 for sp in specs:
  b=sp['batch'];lo=sp['fb']*16;P=np.array(sp['P'],np.uint16)
  y=synd(bits(np.bitwise_xor(*pair(og,b))),P)^np.array(sp['target'],np.uint16)
  weights=(wt[:,5*b:5*b+5,None]*(4.**np.arange(6))).reshape(76,30)
  _,path=decoder(weights,P,sp['k'])
  flips=((path[np.arange(76),y][:,None]>>np.arange(30))&1).astype(np.uint8)
  og[lo:,5*b:5*b+5]^=words(flips)[lo:]
  for j in [b-1,b]:mask[lo:,5*j:5*j+5]|=P.reshape(5,6)>0
 q[:76]=og;t={**t,'angle_words':q}
 for rounds in (14,8,6):
  t=h.solve_h1_rows_cpu(t,protected_bit_mask=mask,rounds=rounds)
  t=h.gap_retract_cpu(h.fit_offset_cpu(t,it=20,aim_gap=aim),aim)
 for sp in specs:
  b=sp['batch'];lo=sp['fb']*16;P=np.array(sp['P'],np.uint16)
  assert np.array_equal(synd(bits(np.bitwise_xor(*pair(t['angle_words'][:76],b))),P)[lo:],sp['target'][lo:])
 return soft.rotate_copy_space_cpu(t,160)
def rerun(tag):
 r=read(tag+('.mask.json' if tag.startswith('BU') else '.route.json'))
 f=load(r['base']);f['angle_words']=load(tag)['angle_words']
 t=weighted(f,r['specs'])
 post=h.eval_official_raw_fcidump(t);print(tag,post,flush=True)
 np.savez('W'+tag+'.npz',**t)
 dump('W'+tag+'.route.json',dict(name='W'+tag,base=r['base'],post=post,specs=r['specs']))
if __name__=='__main__':
 for tag in sys.argv[1:]:rerun(tag)

