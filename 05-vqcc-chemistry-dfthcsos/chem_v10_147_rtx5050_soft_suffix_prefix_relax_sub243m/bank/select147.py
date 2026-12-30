# SPDX-License-Identifier: Apache-2.0
import compile144 as c
from lock144 import *
from lock144 import d
import json
def menu(pairs,base,H):
    ans=[]
    vec=base+[z&((1<<H)-1) for p in pairs for z in p[3:]]
    mat=np.unpackbits(np.array([list(x.to_bytes(23,'little')) for x in vec],dtype='u1'),axis=1,bitorder='little').T
    Z=d._gf2_nullspace(mat)
    rel=Z[:,len(base):].T.astype('u4')@(np.uint32(1)<<np.arange(len(Z),dtype='u4'))
    for t,(key,plan) in enumerate(eng112.LOW):
        low=[i for i,p in enumerate(pairs) if p[1] in key and p[2] in key]
        if len(low)<9:continue
        for n in [10,9]:
            if len(low)<n:continue
            for j,ids in enumerate(itertools.combinations(low,n)):
                if j>=3500:break
                Z1=[int(rel[2*i+s]) for i in ids for s in (0,1)]
                drop=len(Z1)-len(d._span(Z1))
                if drop<3:continue
                ans.append((drop,n,len(low),t,ids,low))
    return max(ans,default=None)
if __name__=='__main__':
    words,_=c.new.load_angle_words(c.ROOT.parent/'exports/h1_0.npz')
    q=words[:,:5].copy()
    _,_,M=synthesize_word_basis_transform([(1<<(7*k+5))|(1<<(7*k+6)) for k in range(5)],n_word_bits=35,word_offset=11)
    dt=pack_bits_35((unpack_bits_35(q)@M.T)&1,j=5)
    X,fan,_,_=eng112.tensor(dt[:-1],8)
    base=[v&((1<<184)-1) for v in eng112.basehi(185,3).values()]
    import sys
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        pairs,dt_used=solve_l7_pairs_best(X[:,1:],fan,seed=seed+79)
        win=menu(pairs,base,184)
        print(seed,dt_used,win,flush=True)
        if win and win[0]>=5 and win[1]>=10:break
