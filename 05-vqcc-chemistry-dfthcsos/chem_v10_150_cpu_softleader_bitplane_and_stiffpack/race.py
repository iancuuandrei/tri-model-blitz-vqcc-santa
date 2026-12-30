# SPDX-License-Identifier: Apache-2.0
from grid import *
import roll150 as l
def split_fixture(A,L,n):
 # Independent table for each endpoint. Each LSB sees only the top log2(L) selection bits of the local bank.
 rng=np.random.default_rng(A+150)
 def draw():
  data=rng.integers(0,64,(A,5),dtype='u1')
  lo=data[np.arange(A)//(16//L)*(16//L)] & ((1<<n)-1)
  data=(data>>n<<n)|lo
  return data^((data&32)<<1)^(make_car5_quad_rows(A).astype('u1')<<6)
 x,y=draw(),draw()
 for t in (x,y,x^y):
  bs=unpack_bits_35(t)
  for j in range(5):
   for r in range(6):
    mat=bs[:A//16*16,j*7+r].reshape(-1,16)
    assert p._gf2_rank_fast(mat)==(L if r<n else 16)
 return x,y
def four_split(x,y,L,n):
 A=len(x)
 ctrls=detect_invariant_controls(x,y,low_bits=4)['planted_high_masks']
 ops,wires,M=synthesize_word_basis_transform(ctrls,n_word_bits=35,word_offset=11)
 dt=pack_bits_35((unpack_bits_35(x^y)@M.T)&1,j=5)
 xp=(unpack_bits_35(x)@M.T)&1
 ph=[(qw,p.pack(xp[::16,qw-11])) for qw in wires]
 full=contract_general(dt,4)
 X,fan,_,_,act=full
 if A%16==1:X=X[:-1]
 assert len(fan)==30
 low=[i for i in range(16//L,16,16//L)]
 lo=[i for i in range(len(fan)) if not X[:,1,i].any()]
 hi=[i for i in range(len(fan)) if i not in lo]
 assert len(lo)==5*n and not X[:,[j for j in range(1,16) if j not in low]][:,:,lo].any()
 groups=[low]+p.G555
 ls=[[i for i in z if i not in (1,2,4,8)] for z in groups]
 rows=[([0]+[p.pack(X[:,i,j]) for i in low],fan[j]) for j in lo]
 stages=[[(o,1<<low[i-1],1<<low[j-1] if j else 0,u,v) for u,v,i,j,o in l.w.pairs(rows)]]
 dims=[]
 for gs in groups[1:]:
  sol=p.solve_block_plane143(X[:,gs][:,:,hi],[fan[j] for j in hi],list(range(18,0,-1)),seed=150,bw=12,tries=3)
  assert sol
  stages.append(p._mapped_pairs(sol[0],[1<<i for i in gs]));dims.append(sol[1])
 raw,m=p.emit_staged_47_143(dt,full,stages,ls,borrow_wires=[],planted_high=ph,word_cx_ops=ops,gl11_cx_ops=[],use_t_post=A%16==1,seed=150)
 m.update(plan=groups,dts=dims)
 return raw,m,'trajectory'
def three(x,y,split=False):
 def plane(X,fan,seed,**kw):
  m=len(fan)
  if not split and m>=24:
   sol=p.solve_block_plane143(X,fan,list(range(18,0,-2)),seed=seed,bw=10,tries=3)
   if sol:return sol
  # Each sparse column has a basis of row functions, not necessarily coordinate columns.
  rows=[];basis={}
  for i,o in enumerate(fan):
   vec=[p.pack(r) for r in X[:,:,i].T]
   D={}
   for z in vec:l.d._add(D,z)
   vs=[]; basis2={}
   for z in vec:
    if l.d._add(basis2,z) is None: vs.append(z)
   R=l.d._lookup({j:z for j,z in enumerate(vs)})
   masks=tuple(sum(((l.d._solve(R,z)>>k)&1)<<j for j,z in enumerate(vec)) for k in range(len(vs)))
   basis.setdefault(masks,[]).append(([0]+vs,o))
  ps=[]
  for masks,rows in basis.items():
   for u,v,i,j,o in l.w.pairs(rows):
    ps.append((o,masks[i-1],masks[j-1] if j else 0,u,v))
  print('cover',[(z,len(r)) for z,r in basis.items()],len(ps),flush=True)
  return ps,7*m-2*len(ps)
 l.solve_l7_pairs_best=plane
 return l.compile_cache89_143(x,y,mode='planted',seed=150,max_gap_lock=21,prefix_budget=2800000,stream_budget=150000,max_ccz=4,n_keep_anc=4,debug=True)
default_plane=l.solve_l7_pairs_best
def process(k):
 l.solve_l7_pairs_best=default_plane
 tag,A,L,m=k.split('_')
 A,L,m=map(int,(A,L,m))
 if tag.startswith('su'):
  x,y=split_fixture(A,L,m)
  res=four_split(x,y,L,m) if tag=='su4' else three(x,y,True)
 else:
  x,y=fixture(A,L,m)
  if m==30:
   res=l.compile_cache89_143(x,y,mode='planted',seed=1210,max_gap_lock=25,prefix_budget=22000000,stream_budget=200000,max_ccz=4,n_keep_anc=4,debug=True)
  else:res=three(x,y)
 print(res[1],flush=True)
 save(k,x,y,*res)
if __name__=='__main__':run(sys.argv[1:],process)


