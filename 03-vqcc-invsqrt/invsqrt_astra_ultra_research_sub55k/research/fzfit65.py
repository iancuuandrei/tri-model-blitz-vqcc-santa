# SPDX-License-Identifier: Apache-2.0
"""All-x phase fitting for candidate signed precisions. No algebraic slack inferred from the grid."""
from angle_lp import *
from cube_base import variant
from bus import express
from dlast import route
from fz65 import data
import gc
def load_basis(name='cube3'):
    return json.loads((BASE/f'receipts/{name}_basis.json').read_text())['model']
def org(p):return load_basis()['fit']['mods']
def preD(z,switch=7,ref=6,last=False,rule=0):
    # Drop the lower digit just before the specified step.
    r=z['root'].astype(I)
    D=-((r>>6)&1)*64+(~r&63)
    s6=1-((r>>1)&1)
    v=z['v'].astype(I)+((((r>>1)^(r>>3))&1)<<1)+(((r>>1)^(r>>2))&1)
    for j in range(7,18):
        f=5 if j<switch else 4
        if j==switch:
            if rule==1:v+=v&1
            if rule==2:v-=2*(v&1)
            if rule==3:v+=2
            if rule==4:v-=2
            v>>=1
        p=j+1-f
        h=(1-(r>>(7-ref)&1) if ref>=2 else ref) if f==4 else s6
        s=(v<0).astype(I)
        a=(r>>(p-1))&1;b=(r>>(p-2))&1
        c=a if j==17 and (f==5 or last) else np.where(h==s,b,a)
        v=M._wrap(v+(2*s-1)*((r>>p)+c),15+f-j)
        D=D*2+(v<0)
    return D
def states(x,z,policy,ht):
    k=z['k'].astype(I);q=z['q'].astype(I)
    D=preD(z,*policy) if not callable(policy) else policy(x,z)
    D^=np.maximum(k-7,0)
    D[x==4]=z['D'][x==4]
    zz,r=M.div2(q,D);_,P=M.quotient(zz)
    u=2*P+ht[(P>>7)+2048]
    return k,q,D,P,u
def words_table(policy,ht,tag,baseline='cube3'):
    tbl=BASE/f'scratch/{tag}.bin'
    dt=np.dtype([('W0','<u8'),('W1','<u8'),('s0','<i8'),('s1','<i8'),('U','<i4'),('q','<u1'),('k','<u1'),('oct','<i1')])
    ref=load_basis(baseline)
    delta=ref['fit']['mods']
    if not tbl.exists():
        z=data()
        a=tbl.with_suffix('.partial')
        invalid=Counter();first=[];early={};bad=np.zeros(4,dtype=I)
        with a.open('xb') as out:
            for x in chunks(65536):
                b=z[x-1];k,q,D,P,u=states(x,b,policy,ht)
                t=np.empty(len(x),dtype=dt)
                for key,val in zip(('q','k','U','oct'),(q,k,u,b['oct'])):t[key]=val
                if x[0]==1:
                    early['D']=D[:255].tolist()
                    early['q']=q[:255].tolist()
                    early['choices']=len(set((D[:255]+(q[:255]<<18)).tolist()))
                invalid['d_changed']+=int(np.sum(D!=b['D']))
                invalid['delta_max']=max(invalid['delta_max'],int(np.abs(D-b['D']).max()))
                invalid['u_sign']+=int(np.sum((P^u)<0))
                invalid['u_width']+=int(np.sum((u<-(1<<19))|(u>=(1<<19))))
                bit=express(t,ref['taps'])
                for j in (0,1):
                    y,r=main(q,u^j)
                    invalid['y_range']+=int(np.sum((y>>25)!=1))
                    W=route(y,k).astype(U);t['W'+str(j)]=W
                    e=((W<<28)+(t['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
                    t['s'+str(j)]=refs()[x-1,1].view(I)-np.abs(e+subset_sum(W,delta))
                bad[0]+=np.count_nonzero(t['s0']<0);bad[1]+=np.count_nonzero(np.where(bit,t['s1'],t['s0'])<0)
                bad[2]+=np.count_nonzero(np.maximum(t['s0'],t['s1'])<0)
                bad[3]+=np.count_nonzero(bit)
                t.tofile(out)
        assert a.stat().st_size==N*dt.itemsize
        a.replace(tbl)
        write(tag+'_states',dict(rows=N,prescan=bad.tolist(),flags=dict(invalid),policy=str(policy),early=early,sha256=sha(tbl)))
        print('prescan',bad,'flags',invalid,'pre',early['choices'],flush=True)
    return np.memmap(tbl,dtype=dt,mode='r',shape=(N,))
def fit(t,which,delta=None):
    info=load_basis()
    if delta is None:delta=info['fit']['mods']
    W=np.empty(N,U);e=np.empty(N,I);T=refs()[:,1].view(I)
    for x in chunks(65536):
        idx=x-1;a=t[idx];octs=a['oct'].astype(U)
        if which=='plain':b=0
        elif which=='fixed':b=express(a,info['taps'])
        elif which=='better':b=a['s1']>a['s0']
        else:b=express(a,which)
        W[idx]=np.where(b,a['W1'],a['W0'])
        e[idx]=((W[idx]<<28)+(octs<<61)-refs()[idx,0]).view(I)
    s=T-np.abs(e+subset_sum(W,delta))
    init=np.unique(np.r_[np.arange(255),worst_rows(s,700),worst_rows(T-e,220),worst_rows(T+e,220)])
    ans=full_fit(W,e,T,33,init)
    print(str(which)[:18],s.min(),np.count_nonzero(s<0),ans['min_margin'],ans['failures'],ans['min_x'],flush=True)
    return ans
from collections import Counter
if __name__=='__main__':
    a=sys.argv
    name='fz'+a[1]
    policy=tuple(map(int,a[2:6]))
    t=words_table(policy,variant(6),name)
    rec={}
    for how in ['fixed','plain','better']:
        rec[how]=fit(t,how);gc.collect()
    write(name+'_lp',dict(orientation='better uses the locally better outcome at cube3 reference angles. It is not a bound for unrestricted parity.',fits=rec))
