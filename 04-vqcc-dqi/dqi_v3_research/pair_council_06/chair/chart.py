# SPDX-License-Identifier: Apache-2.0
"""Cartier graph coordinates using only the 840 input wires. Reuse R5's transposed middle product."""
from fixtures import HOME,R5,load,save,sys,C,sha,pack,np,psutil,mul,matrix_ops,unpack
from tower import fixtures
import json
sys.path.insert(0,str(R5/'chair'))
from triangular import Fused,middle,checked
from boolean import SQ
def tree(w,u,d,i,j,rev):
    if j-i<2:return
    k=(i+j)//2
    tree(w,u,d,i if rev else k,k if rev else j,rev)
    middle(w,u[i:k],u[k:j],d)
    # A crossing edge at a unique recursion node adds the square of a previous word.
    for t in range(k,j):
        if not t%2 and i<=t//2<k:
            w.linear(u[t//2],SQ)
            w.add(u[t//2],u[t])
            w.linear(u[t//2],SQ,True)
    tree(w,u,d,k if rev else i,j if rev else k,rev)
def add_rectangle(w,A,S,dest):
    # Low 17 coefficients of A*S. Independent length-33 interpolation certificate.
    for _,v,weights in checked(34):
        w.outer_sum(A,v[:17],S,v[:17],dest,weights[:17])
    for j in range(0,17,2):
        u=S[j//2]
        w.linear(u,SQ);w.add(u,dest[j]);w.linear(u,SQ,True)
def tri_cost(n):
    if n==1:return 0
    return n-1+tri_cost(n//2)+tri_cost(n-n//2)
def run(t,n,rev):
    w=Fused(t,n,35);w.boundary=840
    def sqrt(words,inverse):
        for v in words:w.linear(v,SQ,not inverse)
    front=w.words[:35];D=w.words[35:]
    sqrt(D,False)
    A=D[::2][::-1];B=D[1::2][::-1]
    if rev:
        E=front[:17]+[front[-1]];S=front[17:34]
    else:
        sqrt(front,False)
        E,S=front[::2],front[1::2]
    u=E[::-1]
    if rev:add_rectangle(w,A[:17],S[::-1],u[1:])
    tree(w,u,B,0,18,rev)
    if not rev:add_rectangle(w,A[:17],S[::-1],u[1:])
    if rev:
        front=[(E if not i%2 else S)[i//2] for i in range(35)]
        sqrt(front,True)
    else:front=E[:17]+S+[E[-1]]
    sqrt(D,True)
    out,bill=w.finish(front+D)
    assert bill['Q']==840 and bill["T"]==42*(tri_cost(18)+33) and set(bill["ops"])=={"CX","CCX"}
    return out,bill
def main():
    fast='--fast' in sys.argv
    x=fixtures(fast)
    if fast:x=np.vstack([x[:114],x[2165:2237]])
    n=len(x)
    w=C.CDLL(str(HOME/'tmp'/'chart.dll'))
    w.chart_trial.argtypes=[C.c_int]+[C.c_void_p]*6
    parent=np.empty_like(x);m=np.empty((n,35),np.uint16)
    z=np.empty_like(m);small=np.empty((n,17),np.uint16);stats=np.zeros(5,np.int64)
    assert not w.chart_trial(n,*(v.ctypes.data for v in [x,parent,m,z,small,stats]))
    if not fast:
        assert sha(parent[:102626])==load(HOME/'receipts'/'root_join.json')['sha_parent']
    init=pack(parent);ref=pack(z);goal=pack(m)
    del m,z
    moved,down=run(init,n,False)
    assert moved[:35]==ref and moved[35:]==init[35:]
    back,up=run(moved,n,True);assert back==init
    del back
    # Conditional interface only. The unpriced mask producer enters solely via these 17 words.
    # Xor into the physical S block; the orientation uses one ordinary CX.
    shifted=[v.copy() for v in moved]
    for dst,f in zip(shifted[17:34],pack(small),strict=True):
        for j in range(12):dst[j]^=f[j]
    shifted[34][0]^=shifted[69][11]
    result,bill=run(shifted,n,True)
    assert result[:35]==goal and result[35:]==init[35:] and bill==up
    print("VERIFIED chart",n,down['T'],up["T"],down['Q'],stats.tolist(),flush=True)
    if fast:return
    save("chart.json",dict(scope="Reversible Cartier coordinates and inverse at r=35. 17-word masked XOR is a value fixture between circuits. No Q producer price, or claim that this alone splits D.",
        weighted=102400,directed=n-102400,sha_parent=sha(parent),projection_sha256=sha(small),chart=down,restore=up,
        field_products_each=tri_cost(18)+33,D_mask_dependent_bits_needed_at_most=204,orientation_CX=1,
        empty_right=int(stats[0]),empty_left=int(stats[1]),padding=int(stats[2]),zero_projected=int(stats[3]),odd_right=int(stats[4]),
        errors=0,unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
