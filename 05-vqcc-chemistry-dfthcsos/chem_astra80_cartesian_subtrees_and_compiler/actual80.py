# SPDX-License-Identifier: Apache-2.0
"""Emit full 15-loader passes on measured, chemistry-failing 76o candidates."""
from partial80 import *
from cartesian import masks
from cost80 import costs

def leader0(post):
    n,j=post.shape;G=(post[::16]>>6)^((post[::16]>>5)&1)
    prev=np.zeros_like(post)
    lo,hi,pairs,orig,m,ed,m2=active_input(prev,post,G,np.zeros_like(post,bool),16,False,80,10)
    assert np.array_equal(post,orig) and ed==0
    x,y=bilinear(lo,hi,pairs,j);y.extend(packed(G[:,i]) for i in range(j))
    cb=Builder(n,j,16,G,80,list(range(j)));cb.low_setup();cb.emit(pairs);cb.finish(x,y)
    return cb.ops,dict(A=n,J=j,m=m,L=modes(prev,post)[1],ccx=cb.cc,high=cb.high_cost,low=cb.low_cost,writes=len(pairs),solver='leader79')
def permuted(x,y,mask):
    t=mask.bit_count();b=list(bits(mask));order=b+[i for i in range(4) if i not in b]
    a=np.arange((len(x)+15)//16*16)
    p=(a&~15)+sum(((a>>k)&1)<<i for k,i in enumerate(order))
    p=np.where(p<len(x),p,np.where((p&~mask)<len(x),p&~mask,p&~15))
    # Padded indices reproduce valid tied values. All illegal cells are ignored in external replay.
    ops,s=compile80(x[p],y[p],t,3,True,t==1)
    def remap(g):
        name,*q=g
        stop=len(q)-int(name in ('Z','CZ','HMR','NEG'))
        return (name,)+tuple(order[v] if k<stop and v<4 else v for k,v in enumerate(q))
    s['A']=len(x)
    return [remap(op) for op in ops],s
def run(case,tag,stage):
    z=np.load(f'chem/{case}_{tag}_{stage}_locked.npz')
    q=z['angle_words'];ms,bt=masks(tag)
    prev=np.zeros_like(q[:,:5]);rows=[]
    for k in range(15):
        post=q[:,5*k:5*k+5]
        m=ms[5*k] if k and ms[5*k]==ms[5*k-5] else 0
        if not k:ops,s=leader0(post)
        elif not m:ops,s=compile80(prev,post)
        elif bt<6:ops,s=sparse80(prev,post,m.bit_count(),bt)
        elif m in (1,3):ops,s=compile80(prev,post,m.bit_count(),3,True,m==1)
        else:ops,s=permuted(prev,post,m)
        r=record(f'actual_{case}_{tag}_{stage}_{k}',ops,prev,post,dict(s,k=k,mask=m))
        rows.append(r);prev=post
    cc=sum(x['ccx'] for x in rows);c=costs(z['W'].shape)
    info=dict(case=case,topology=tag,stage=stage,shape='/'.join(map(str,z['W'].shape)),ccx=cc,
        counts=[x['ccx'] for x in rows],conditional_M=(2*cc+c['T_nl'])*46.94*c['Q']/1.e6,chemistry_pass=False,peak=check())
    print(info,flush=True)
    save('results/actual_'+case+'_'+tag+'_'+str(stage)+'.json',dict(summary=info,rows=rows))
if __name__=='__main__':
    for case in ['R11B','B28']:
        for tag,stage in [('T5_T1',6),('T2',2),('T3',2),('T5_T4_3_1',6),('T4_5_3',2)]:
            if not Path('results/actual_'+case+'_'+tag+'_'+str(stage)+'.json').exists():run(case,tag,stage)
