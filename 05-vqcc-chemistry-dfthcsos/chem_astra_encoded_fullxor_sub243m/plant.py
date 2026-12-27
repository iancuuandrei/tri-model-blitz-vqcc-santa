# SPDX-License-Identifier: Apache-2.0
"""A measured co-design trial. Plant one additional affine parity in loader
14 and refit the two-body weights in the orthogonal complement of the offset."""
from screen import *
from gauges import ranks
def run():
    data=dict(np.load('guarded.npz'))
    raw=data['angle_words'];e=data['tree_edges'];w=data['W'];o=data['H2_I']-w.sum(1)
    original=decode(raw*step,e);inputs=dict(np.load(ref))
    h=inputs['h']-square(o.ravel()@factors(data['U'],w))
    ev,Q=np.linalg.eigh(h)
    aa,bb=linear_sum_assignment(-abs(original[:76]@Q))
    match=np.zeros(76);match[aa]=ev[bb]
    q=(w@factors(data['U'],w).reshape(9,45,-1)).reshape(1143,-1)
    importance=np.r_[match**2,np.sum(q*q,axis=1)]
    # For every possible target row, compare +/-4 edits and correlated
    # pairs of +/-2 edits which leave the two bit-1 relations untouched.
    delta=raw[:,70:]^raw[:,65:70]
    allowed=Cache();cols=wordcols(delta)
    J,R=basis(allowed,cols)
    candidates=[]
    for i in range(5):
        d=np.zeros(5,int);d[i]=4;candidates.extend([d,-d])
        for j in range(i):
            if not all(((f>>(7*i+1))^(f>>(7*j+1)))&1==0 for k,f in enumerate(R) if J[k]%7!=1):continue
            bits12=(1<<(7*i+1))|(1<<(7*j+1))
            if bits12!=reduce(xor,(f for idx,f in zip(J,R) if bits12>>idx&1),0):continue
            for sign in (-1,1):
                d=np.zeros(5,int);d[i]=2;d[j]=2*sign
                candidates.extend([d,-d])
    costs=[];opts=[]
    for d in candidates:
        t=raw.copy()
        cur=t[:,70:]
        n=(cur+d)%64
        cur[:]=n^((((cur>>6)^((cur>>5)&1)^((n>>5)&1))&1)<<6)
        unew=decode(t*step,e)
        row=2*(1-np.sum(unew*original,axis=1)**2).clip(min=0)
        costs.append(importance*row)
        opts.append(cur.copy())
    costs=np.array(costs);opts=np.array(opts)
    mask=np.array([1,2,4,8,16])
    code=(((opts^raw[None,:,70:])>>2)&1)@mask
    U=(((delta>>2)&1)@mask)
    idx=np.arange(A)
    rng=np.random.default_rng(128)
    best=np.inf
    for m in range(1,32):
        loss=np.where(np.bitwise_count(code&m)%2,costs,np.inf)
        which=loss.argmin(0)
        cost=loss[which,idx]
        side=np.bitwise_count(U&m)%2
        # The target parity is L(low) XOR H(bank). Fit both tables with
        # weighted majority iterations from many starts.
        M=np.pad(cost*(2.*side-1),(0,13)).reshape(77,16)
        l=rng.choice([-1.,1.],size=(16,256))
        for _ in range(12):
            b=np.where(M@l>=0,-1.,1.)
            l=np.where(M.T@b>=0,-1.,1.)
        sel=((l[idx%16]*b[idx//16]<0)!=side[:,None])
        values=cost@sel
        if values.min()<best:
            best=values.min();par=m;out=raw.copy();a=sel[:,values.argmin()]
            out[a,70:]=opts[which[a],idx[a]]
    print('proposed',par,'rows',int(a.sum()),'bits',ranks(out),flush=True)
    assert ranks(out)[14]==22
    vec=decode(out*step,e)
    initial=metrics(vec,w,o,**inputs)
    # A projected W direction leaves the new h1_prime unchanged for fixed
    # orbitals. Use a short line search under the normalization cap.
    y=projectors(vec[76:].reshape(9,127,76));W=w.copy()
    trace=[]
    for it in range(6):
        x=(W.transpose(0,2,1)@y).reshape(-1,len(scale))
        g=y@((x@(x.T@x-inputs['G'])).reshape(9,45,-1).swapaxes(1,2))
        g-=(g@o[...,None])*o[:,None,:]/(o**2).sum(1)[:,None,None]
        gm=g/np.linalg.norm(g)
        tested=[]
        for stepw in [0.,1.e-5,1.e-4,2.e-4,4.e-4,8.e-4]:
            z=metrics(vec,W-stepw*gm,o,**inputs)
            if stepw==0 or (z['lambda_eff']<=46.87 and z['E_gap']>3.914898):
                tested.append((z['error_2'],stepw,z))
        _,alpha,cur=min(tested)
        trace.append(dict(step=alpha,metrics=cur))
        print(it,alpha,cur,flush=True)
        if not alpha:break
        W-=alpha*gm
    res=dict(loader=14,rank_before=23,rank_after=22,changed_rows=int(a.sum()),new_mask=par,
        initial=initial,refit=trace,numerically_feasible=bool(cur['error_1']<=.02 and cur['error_2']<=.02 and cur['E_gap']>3.914898 and cur['lambda_eff']<=46.87))
    Path('planted.json').write_text(json.dumps(res,indent=2)+'\n')
    if res['numerically_feasible']:
        data.update(W=W,H2_I=o+W.sum(1),angle_words=out,U=vec[76:].reshape(9,127,76))
        np.savez('planted.npz',**data)
if __name__=='__main__':run()
