# SPDX-License-Identifier: Apache-2.0
from trees import *
from refit import optimize_fit
def represent(tree):
 # Binary subtrees keep the leaf partition. Choose a new orbital to carry the
 # norm on the other side of each split, then invert all 75 rotations anew.
 leaves={i:{i} for i in range(76)}
 sides={}
 for j in reversed(range(75)):
  x,y=tree[j]
  sides[j]=(leaves[x],leaves[y])
  leaves[x]=leaves[x]|leaves[y]
 reps={frozenset(range(76)):0}
 result=[]
 for j in range(75):
  left,right=sides[j]
  u=reps[frozenset(left|right)]
  if u in right:left,right=right,left
  v=max(right)
  result.append([u,v])
  reps[frozenset(left)]=u;reps[frozenset(right)]=v
 return np.array(result)
def experiment(name):
 f=inputs(name);u=vectors(f)
 t=np.load('chem/tree_stiffpack_'+name+'.npy')
 out=represent(t);check_tree(out)
 q=canonicalize_with_car5(u,out,make_car5_quad_rows(len(u)))
 z=update(f,tree_edges=out,angle_words=q)
 err=float(np.max(abs(vectors(z)*np.sign(dotrows(vectors(z),u))[:,None]-u)))
 assert err<1e-12
 zn,info=optimize_fit(z,120,24)
 assert info['post']['pass']
 info.update(changed_oriented_edges=int(np.any(out!=t,axis=1).sum()),changed_undirected_edges=len(set(map(frozenset,t))-set(map(frozenset,out))),max_vector_error_up_to_sign=err,tree=out)
 g.safe_dump_json(f'chem/reparam_{name}.json',info)
 np.savez(f'chem/reparam_{name}.npz',**z)
 np.savez(f'chem/new_reparam_{name}.npz',**zn)
 print(name,err,info['changed_undirected_edges'],info['post'])
for name in sys.argv[1:]:experiment(name)
