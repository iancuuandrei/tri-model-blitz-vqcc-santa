# SPDX-License-Identifier: Apache-2.0
"""A fixed-order lower bound for the measured paired-write control stream."""
from core145 import *
from verify136 import decode_kmb,word_bit_vectors
def cut(folder,k=1):
    p=folder/f'angle_k_{k}.kmb'
    obj=json.loads(p.with_suffix('.json').read_text())
    m=obj['compiler']
    v=obj['verify']
    assert v['verified'] and sha(p)==v['sha256']
    b=m['b']
    J=m['J']
    H=m['H']
    cap=m['cap']
    if (folder/'submission.npz').exists():
        _,x,y=list(batches(np.load(folder/'submission.npz')['angle_words'],J))[k]
    elif (folder/'synthetic.npz').exists():x=np.load(folder/'synthetic.npz')['prev']
    else:
        meta=json.loads((folder/'gauge.json').read_text())
        data,_=regauge(meta['base'],J,meta['kind'])
        x=list(batches(data['angle_words'],J))[k][1]
    assert m['carriers']==J or (folder/'submission.npz').exists()
    a=np.arange(0,len(x),1<<b)
    assert len(a)==H
    full=(1<<H)-1
    bits=[pack((a>>j)&1) for j in range(11)]
    C=((x[::1<<b]>>6)^(x[::1<<b]>>5))&1
    if m['carriers']!=J:
        D=((y[::1<<b]>>6)^(y[::1<<b]>>5))&1
        C=C[:,((D==C).all(axis=0))&C.any(axis=0)]
    assert C.shape[1]==m['carriers']
    P=[full,*bits[b:],*[pack(z) for z in C.T]]
    public=11+7*J
    q=bits+word_bit_vectors(x[::1<<b])+[0]*(128-public)
    pairs=[]
    for op in decode_kmb(p.read_bytes())[1]:
        name,*args=op
        if name=='X':q[args[0]]^=full
        if name=='CX':q[args[1]]^=q[args[0]]
        if name=='HMR':q[args[0]]=0
        if name=='CCX':
            u,w,t=args
            if t<public:pairs.append((q[u],q[w]))
            q[t]^=q[u]&q[w]
    assert len(pairs)==m['components']['writes']
    def ranks(seq):
        Z=Lin((z,0) for z in P)
        assert len(Z)==len(P)
        out=[len(Z)]
        for u,w in seq:
            Z.add(u);Z.add(w)
            out.append(len(Z))
        return out
    u=ranks(pairs)
    w=ranks(pairs[::-1])[::-1]
    t=max(range(len(u)),key=lambda i:u[i]+w[i])
    deficit=max(0,u[t]+w[t]-u[-1]-cap)
    # Independent partition certificate for arbitrary consecutive windows.
    dp=[0]*(len(pairs)+1)
    for i in range(len(pairs)):
        cur=Lin((z,0) for z in P)
        for j in range(i,len(pairs)):
            cur.add(pairs[j][0]);cur.add(pairs[j][1])
            block=max(0,len(cur)-(cap if i else len(P)))
            dp[j+1]=max(dp[j+1],dp[i]+block)
            if len(cur)==H:break
        dp[i+1]=max(dp[i+1],dp[i])
    certificate=max(dp[-1],u[-1]-len(P)+deficit)
    assert certificate<=m['components']['high']+m['components'].get('bridge',0)
    return dict(loader=k,pairs=len(pairs),P=len(P),capacity=cap,full_rank=u[-1],cut=t,
                prefix=u[t],suffix=w[t],overlap=u[t]+w[t]-u[-1],excess=deficit,
                partition_cost_floor=certificate,verification=v['sha256'])


