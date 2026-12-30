# SPDX-License-Identifier: Apache-2.0
"""Direct word reference from 70 input moments. Gate-count claim only for the two Clifford changes."""
from common import *
def check():
    fast="--fast" in sys.argv
    w=dll('pencil');x=inp(fast);n=len(x)
    data=np.empty_like(x);call(w.startS,x,data)
    result=np.empty_like(x);back=np.empty_like(x)
    hist=np.zeros((2,84),dtype=np.int64)
    proof=np.empty((n,139),dtype=np.uint16)
    start=time.monotonic()
    for pos in range(0,n,2048):
        sl=slice(pos,pos+2048)
        call(w.project7,data[sl],ELEM,COORD,result[sl],back[sl],proof[sl],hist[int(pos>=102400)])
        assert np.array_equal(back[sl],mixed(data[sl])),pos
        if pos%16384==0 or pos+2048>=n:print('VERIFIED projected pencil',min(pos+2048,n),round(time.monotonic()-start,2),flush=True)
    assert np.array_equal(mixed(back,True),data)
    for i,s in enumerate(hist):
        assert s[:36].sum()==s[36:72].sum()
        assert sum(k*s[k] for k in range(36))==sum(j*s[72+j] for j in range(1,9))
        assert sum(k*s[36+k] for k in range(36))==sum(s[73:81])
    for sl in [slice(0,n)] if fast else [slice(i,i+8192) for i in range(0,n,8192)]:
        initial=pack(data[sl])
        z=[v.copy() for v in initial]
        for i,j in mixed_ops():
            for b in range(12):z[j][b]^=z[i][b]
        assert z==pack(back[sl])
        for i,j in reversed(mixed_ops()):
            for b in range(12):z[j][b]^=z[i][b]
        assert z==initial
    if fast:
        # Regenerate the classical R6 interface on the directed inputs only, using no prebuilt DLL.
        from tower import ordered
        for seq,obs in zip(ordered(x),result):
            out=[0]*70;i=0
            while i<35:
                p=int(seq[i])&~7;j=i
                d=[1];a=[]
                while j<35 and int(seq[j])&~7==p:
                    v=int(ELEM[seq[j]&7]);g=int(ELEM[seq[35+j]])
                    a=[b^mul(v,c)^mul(g,t) for b,c,t in zip([0]+a,a+[0],d)]
                    d=[b^mul(v,c) for b,c in zip([0]+d,d+[0])]
                    j+=1
                out[i:j]=[p^int(COORD[t]) for t in d[:-1]]
                out[35+i:35+j]=[int(COORD[t]) for t in a];i=j
            assert np.array_equal(obs,out)
        return
    ref=get_tower_ref()
    assert np.array_equal(result,ref)
    old=load(R6/'receipts'/'restore.json')
    assert sha(data)==old['sha_moments'] and sha(result)==old['sha_h9']
    assert sha(data[:102440])==load(R5/'receipts'/'linked_H.json')['initial_sha256']
    for name,value in [('moments',data),('direct9',result),('dual',proof)]:
        np.save(HOME/'tmp'/(name+'.npy'),value,allow_pickle=False)
    info=[]
    for h in hist:
        info.append(dict(shots=int(h[:36].sum()),k_hist=h[:36].tolist(),distinct_prefix_hist=h[36:72].tolist(),
            groups_by_real_degree=h[73:81].tolist(),groups_with_zero_sum=int(h[81]),nonempty_prefix_zero=int(h[82]),shots_with_zero_sum_group=int(h[83])))
    print("VERIFIED mixed basis",len(mixed_ops())*12,[(t['shots'],t['groups_with_zero_sum']) for t in info])
    write('pencil',dict(VERIFIED=dict(scope="Classical S to h9 and exact inverse without constructing D,N or the individual labels. Only the linear mixed-basis transform is simulated at gate level here.",
        weighted=102400,directed=n-102400,sha_input=sha(data),sha_pairs=sha(x),sha_h9=sha(result),sha_dual=sha(proof),sha_mixed=sha(back),
        hist=info,linear_ops_each={'CX':len(mixed_ops())*12,'T':0,'Q':840,'HMR':0},value_errors=0,restoration_errors=0,peak_RSS_bytes=peak()),
        PROJECTED=dict(T_forward=None,T_inverse=None,peak_Q=None)))
if __name__=="__main__":check()
