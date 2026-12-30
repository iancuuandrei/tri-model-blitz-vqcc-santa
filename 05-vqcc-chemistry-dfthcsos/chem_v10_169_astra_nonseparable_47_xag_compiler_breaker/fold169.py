# SPDX-License-Identifier: Apache-2.0
from joint import *
from global3slice_47_166 import solve_staged_output_cover_gen
from bench169 import bench
import stream169
def qfold(x,y,seed=169):
    X,fan,emit=prep(x,y,stream169.emit_staged_47_153)
    H=len(X)
    L=[i for i in range(1,16) if X[:,i].any()]
    m=len(fan)
    xo=[[pack(X[1:,i,j]) for i in L] for j in range(m)]
    plan={30:[8,8,7,7],20:[7,7,6],16:[8,8],18:[6,6,6]}[m]
    res=solve_staged_output_cover_gen(xo,H-1,len(L),plan,seed=seed)
    if not res:return None
    counts,ps=res
    print('fold',len(x),m,counts,flush=True)
    lo=[1<<i for i in L]
    blk=[(dot(s,fan),dot(a,lo),dot(b,lo),u<<1,v<<1) for a,b,u,v,s in ps]
    orders=[i for i in L if i.bit_count()>1]+[i for i in range(1,16) if i not in L]
    out=emit([blk],[orders],seed)
    if out:
        out[1].update(engine='fold_window_169',stages=counts)
        return *out,('trajectory' if np.any(x) else 'strict')
if __name__=='__main__':
    w=load_candidate_input(Z)[0]
    for k in [1,4,10,5,7,8,12,14]:
        x,y=pair(w,k)
        try:
            out=qfold(x,y)
            print(k,out and out[1],flush=True)
            if out:bench(f'fold_B{k}',x,y,out)
        except Exception:
            import traceback
            traceback.print_exc()

