# SPDX-License-Identifier: Apache-2.0
"""A joined F,G transfer and high part of the Y update at each of 34 cuts.
Every cut receives the genuine low U digits and an already formed next pivot.
Not an end-to-end simulation. No free labels are wired to these gate programs.
"""
from first import *
from chart import sqrt_words
def top(s,w,length,undo):
    k=(length+1)//2
    if length<=2:return 0
    d=w[:2];price=0
    for i in range(k//2,k):
        if 2*i<k:
            # The high half of (a+bX)^2 d alone.
            b=w[2*i+1]
            sqrt_words(s,[b],True);B.add(s,d[1],d[0])
            for q in range(2):B.xorprod(s,b,d[q],w[4*i+2+q])
            B.add(s,d[1],d[0]);sqrt_words(s,[b])
            price+=84
        else:
            full=2*i+1<length
            s.emit_bipartite(B.both(d),B.both(w[2*i:2*i+2]),sum(w[4*i:4*i+4],[]),net(full))
            price+=154 if full else 99
    return price
def run_cut(i,src,dst):
    n=len(src);s=g.ExactGateSim(B.pack(src.T),n,28,852);before=s.v.copy()
    regs=[list(range(12*j,12*(j+1))) for j in range(71)]
    f=regs[:i+1];old=regs[i+1:2*i+1];w=regs[2*i+1:];d=w[:2]
    cost=top(s,w,35-i,False);assert s.t_count()==cost
    debt=B.advance_fg(s,d,f,old)
    assert s.live==852 and not any(s.v[z] for z in s.spare)
    B.equal_sim(s,d+old+f+w[2:],dst.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=B.ag.phase_probe(s,852);after=s.ops.copy()
    B.retreat_fg(s,d,f,old,debt)
    assert cost==top(s,w,35-i,True)
    rec=B.ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert pending==24 and rec['peak_Q']<=880 and a==cost+42*(i+2)
    assert rec['return_T']==cost+42*i+372
    rec.update(input_sha=checksum_array(src),output_sha=checksum_array(dst),pending=24,
               transport_per_direction=cost)
    return rec
def checksum_array(x):return hashlib.sha256(x.astype('<u2',copy=False).tobytes()).hexdigest()
def main():
    q='--fast' in sys.argv
    values=j.data6()[j.COHORTS['weighted']]
    if q:values=values[::79]
    n=len(values);_,lin,_=B.h_matrices()
    F=np.ones((1,n),np.uint16);G=np.zeros((0,n),np.uint16)
    U=np.zeros((35,2,n),np.uint16);V=np.zeros_like(U);V[0,0]=1
    for a in range(0,n,2048):
        t=values[a:a+2048,69::-1].T.astype(Z)
        U[:,:,a:a+2048]=B.linear_mat(lin,t).reshape(35,2,-1)
    records={};raw=checksum_array(values[:,:70].copy())
    for i in range(35):
        L=35-i;k=(L+1)//2 if L!=2 else 2
        # The L=2 border is entirely left to the low routine. The first
        # step is measured from the real moments in first.py.
        inp=np.empty((n,71),np.uint16);out=np.empty_like(inp)
        new=np.empty((i+2,n),np.uint16)
        active=0
        for a in range(0,n,2048):
            idx=slice(a,a+2048);f=F[:,idx].astype(Z);g0=G[:,idx].astype(Z)
            m=len(f[0]);u=U[:L,:,idx].astype(Z);v=V[:L,:,idx].astype(Z)
            lo=u[0].any(0);assert not u[:,:,~lo].any()
            active+=int(lo.sum())
            fc=B.q_pack_words(f,(i+2)//2)[0]
            d=qinv(qmul(fc,u[0])[0],True)
            eq(lo,d.any(0))
            fn=B.r16.br.timesq(g0)
            fn[:-1]^=mul(d[0],f);fn[1:]^=mul(d[1],f)
            new[:,idx]=fn
            # The test oracle uses the full pair (U,V) and computes products
            # by schoolbook multiplication independently of the Y schedule.
            un=prod(d[None],u,L)^v
            un[:,:,~lo]=0
            assert not un[0].any()
            y=prod(u,v,L)
            tail=np.vstack((d[None],u[1:k],y[k:])).reshape(2*L,m)
            inp[idx]=np.vstack((f,g0,tail)).T
            if L>1:
                nxt=prod(un[1:],u,L-1)
                tail[2*k:]=nxt[k-1:].reshape(2*(L-k),m)
                U[:L-1,:,idx]=un[1:];V[:L-1,:,idx]=u[:-1]
            out[idx]=np.vstack((fn,f,tail[2:])).T
        F,G=new,F
        if not i or (q and i not in (1,2,16,17,31,32,33,34)):continue
        r=run_cut(i,inp,out);r['active']=active;r['idle']=n-active
        records[str(i)]=r
        print('VERIFIED',i,n,active,r['peak_Q'],r['forward_T'],r['return_T'],r['transport_per_direction'],flush=True)
    if q:return
    ref=json.loads((ROOT27/'receipts'/'product.json').read_text('utf-8-sig'))['VERIFIED']['cohorts']['weighted']
    assert len(records)==34 and n==102400 and raw==ref['hashes']['original']
    final=checksum_array(np.vstack((F,G)).T.copy());assert final==ref['hashes']['FG']
    for i,v in records.items():assert v['active']==ref['events'][i+'/0']
    fwd=sum(v['forward_T'] for v in records.values())
    back=sum(v['return_T'] for v in records.values())
    high=sum(2*v['transport_per_direction'] for v in records.values())
    assert fwd+back==65484+high
    finish('spine',dict(raw_sha=raw,fg_sha=final,weighted=n,cuts=records,isolated_forward_T=fwd,
        isolated_return_T=back,isolated_total_T=fwd+back,high_total_T=high,
        peak_Q=max(v['peak_Q'] for v in records.values()),sign_lane_pairs=sum(v['sign_lane_pairs'] for v in records.values())),
        scope='Isolated operations supplied with pivot and lower U digits. Last two positions fully delegated to low. No oracle in the measured F/G transfer or the high update.',
        missing=['low triangular update, pivots, coherent jumps and controls','terminal involution, full assembly and qualification'])
if __name__=='__main__':main()
