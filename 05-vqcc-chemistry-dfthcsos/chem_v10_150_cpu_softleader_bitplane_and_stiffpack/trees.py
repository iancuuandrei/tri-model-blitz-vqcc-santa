# SPDX-License-Identifier: Apache-2.0
from chem150 import *
from car5_quad_143 import canonicalize_with_car5,make_car5_quad_rows
def optimize(tree,s):
 # Every split has exactly one predecessor, the previous event on its parent wire.
 prev={0:-1};deps={i:[] for i in range(-1,75)};par=[]
 for j,(p,ch) in enumerate(tree):
  d=prev[p];deps[d].append(j);par.append(d);prev[p]=prev[ch]=j
 def dp(j):
  tab={1:(float(s[j]),[j])}
  for child in deps[j]:
   t=dp(child);z={}
   for a,(x,ix) in tab.items():
    for bb,(y,iy) in t.items():
     if a+bb<=25 and (a+bb not in z or x+y>z[a+bb][0]):z[a+bb]=(x+y,ix+iy)
   tab=z
  tab[0]=(0.,[])
  return tab
 pick=set(dp(0)[25][1])
 order=[];todo=set(range(75))
 while todo:
  k=max((j for j in todo if par[j] not in todo),key=lambda j:(j in pick,s[j],-j))
  order.append(k);todo.remove(k)
 assert set(order[:25])==pick
 return order,par
def summary(arr,order):
 old=arr[25:].sum(0);new=arr[order[25:]].sum(0)
 return dict(old=old,new=new,reduction_pct=100*(1-new/old))
def rebuild(tree,top):
 # Promote selected child labels ahead of missing ancestors. Maintain the
 # induced subtree on selected nodes by contracting through unselected parents.
 anc={ch:p for p,ch in tree}
 out=[];seen={0}
 order=sorted(top)+[k for k in range(75) if k not in top]
 for j in order:
  p,ch=tree[j]
  while p not in seen:p=anc[p]
  out.append([p,ch]);seen.add(ch)
 return np.array(out),order
def check_tree(t):
 seen={0}
 for p,ch in t:
  assert p in seen and ch not in seen
  seen.add(ch)
 assert seen==set(range(76))
def run_tree(name):
 f=inputs(name);u=vectors(f);q=f['angle_words'];tree=f['tree_edges']
 st=json.loads(Path('chem/stiff_'+name+'.json').read_text())
 arr=np.array(st['values'])
 out={}
 for i,key in enumerate(st['order']+['trace_sum','trace_normalized']):
  s=arr[:,i] if i<4 else arr[:,:2].sum(1) if i==4 else (arr[:,:2]/arr[:,:2].sum(0)).sum(1)
  order,par=optimize(tree,s)
  unrestricted=np.argsort(-s)
  out[key]=dict(order_new_to_old=order,first25=order[:25],unrestricted=unrestricted,topo=summary(arr,order),unconstrained_bound=summary(arr,unrestricted))
  assert np.array_equal(u,vectors({**f,'angle_words':q[:,order],'tree_edges':tree[order]}))
 best=out['trace_e2']['order_new_to_old']
 t=tree[best];check_tree(t)
 cand=update(f,tree_edges=t,angle_words=q[:,best])
 assert np.array_equal(u,vectors(cand))
 val=evaluate(cand)
 assert val['pass']
 np.savez('chem/topo_'+name+'.npz',**cand)
 carrier=make_car5_quad_rows(len(u))
 gauge=update(cand,angle_words=canonicalize_with_car5(u,t,carrier))
 assert np.max(abs(abs(dotrows(vectors(gauge),u))-1))<1e-12
 vg=evaluate(gauge);assert vg['pass']
 np.savez('chem/topo_car5_'+name+'.npz',**gauge)
 if name=='35':
  np.save('tree_stiffpack.npy',t);np.savez('candidate_stiffpack.npz',**gauge)
 np.save('chem/tree_stiffpack_'+name+'.npy',t)
 selected=out['trace_e2']['unrestricted'][:25]
 t2,order2=rebuild(tree,selected);check_tree(t2)
 if np.array_equal(t2,tree[order2]):
  # Select a true rotation in the tail even when the unconstrained optimum
  # happens to be a legal commuting prefix.
  for j in reversed(range(25,75)):
   if t2[j,0]!=0:
    t2[j,0]=dict((ch,p) for p,ch in t2)[t2[j,0]]
    break
 check_tree(t2)
 v=u.copy();angles=np.zeros((len(u),75))
 for j in reversed(range(75)):
  x,y=t2[j]
  angles[:,j]=np.arctan2(v[:,y],v[:,x])/np.pi
  v[:,x]=np.hypot(v[:,x],v[:,y])
 err=np.max(abs(dm.reconstruct_u_vectors(angles,t2)-u))
 assert err<1e-12
 f2=update(f,tree_edges=t2,angle_words=canonicalize_with_car5(u,t2,carrier))
 snap=evaluate(f2)
 np.savez('chem/snap_'+name+'.npz',**f2)
 print(name,'topo',out['trace_e2']['topo'],'snap',snap,'changed parents',np.where(t2[:,0]!=tree[order2,0])[0],flush=True)
 g.safe_dump_json(f'chem/mapping_{name}.json',dict(order=st['order'],selection='trace_e2',predecessors=par,all_objectives=out,new_to_old=best,old_to_new=np.argsort(best),tree=t,source_tree=tree,exact_vectors=True,metrics=val,car5_metrics=vg,full=dict(order_new_to_old_child=order2,tree=t2,changed_parents=np.where(t2[:,0]!=tree[order2,0])[0],continuous_max_abs_error=err,snap=snap)))
if __name__=='__main__':
 for name in ['35','37']:run_tree(name)
