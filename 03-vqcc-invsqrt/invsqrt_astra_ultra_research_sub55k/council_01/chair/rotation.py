# SPDX-License-Identifier: Apache-2.0
"""R32 shared input data and anchored, integer-checked LPs for the whole cascade."""
import sys
from pathlib import Path
base=Path(__file__).resolve().parents[2];sys.path.insert(0,str(base/'research'))
from wildpivot import *
from fractions import Fraction
from angle_lp import solve_lp,full_fit,subset_sum,worst_rows
import math
F32=BASE/'council_01/chair'
def dump(tag,res):
    res.update(source_sha=sha(__file__),rss_bytes=check_rss())
    f=F32/(tag+'.json');assert not f.exists()
    f.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(tag,sha(f),flush=True)
def load(tag):
    return json.loads((F32/(tag+'.json')).read_text())
def price(m,n):return n/4*(.56*math.log2(2**64*n/(math.pi*m))+5.3)if m>0 else None
def records(code=1):
    if code==1:return alltable(1)
    f=BASE/f'scratch/wca{1000+code}.bin'
    if not f.exists():prep('combi'+str(code),{1000+code:read('wc_initial')['candidates'][str(code)]},0)
    return alltable(code)
def get(name='key12',code=1):
    meta=read(name+'_basis');model=meta['model'];alias='alias11' in meta
    f=BASE/f'scratch/tactical_{name}_{code}.bin'
    dt=np.dtype([('W','<u8'),('V','<u8'),('bias','<u8'),('q','u1'),('k','u1'),('lo','u1'),('r','u1')])
    if not f.exists():
        t=records(code)
        c=Check()
        tmp=f.with_suffix('.partial')
        with tmp.open('xb') as fd:
            for x in chunks(65536):
                a=t[x-1].copy()
                if alias and x[0]==1:
                    assert code==1
                    a['q'][3]=128;a['U'][3]=524275;a['oct'][3]=0
                bits=express(a,model['taps']).astype(I)
                output=np.empty(len(x),dt)
                for j,col in enumerate(('W','V')):
                    q=a['q'].astype(I);k=a['k'].astype(I);u=a['U'].astype(I)
                    y,r=main4(q,u^bits^j)
                    assert np.all(y>>25==1)
                    w=route(y,k).astype(U)
                    if alias:
                        w^=((((y>>4)^(y>>7)^(y>>1)^(y>>3))&(k==9)).astype(U)<<11)
                    else:
                        assert np.array_equal(w,np.where(bits^j,a['W1'],a['W0']))
                    output[col]=w
                    if j==0:
                        output['q']=q;output['k']=k;output['lo']=y&255;output['r']=r&3
                        output['bias']=a['oct'].astype(U)<<61
                        c.update(x,(w<<28)+output['bias']+subset_sum(w,model['fit']['mods']).astype(U))
                output.tofile(fd)
        ans=c.result(33,1);print('baseline',name,code,ans['failures'],ans['min_margin'],flush=True)
        if code==1:assert ans['failures']==0 and ans['min_margin']==model['fit']['min_margin']
        assert tmp.stat().st_size==dt.itemsize*N;tmp.replace(f)
    return np.memmap(f,mode='r',dtype=dt,shape=(N,))
def screen(W,E,T,p,initial=(),free=False,implicit=None):
    # Streaming separation. In the relaxed case retain the same word for
    # either U0. Any infeasibility certificate uses only identical pairs.
    j=np.unique(np.r_[np.arange(255),initial]).astype(I)
    if implicit is not None:j=j[implicit[j]]
    records=[];a=W
    # The input may include Clifford and T positions above the selectors.
    # The LUT consumed by subset_sum contains zeros in its unused high slots.
    for it in range(60):
        b=solve_lp(a[j],E[j],T[j],p,False,free);m=b['upper'];v=b['mods']
        s=np.empty(len(a),I)
        for i in range(0,len(a),32768):
            sl=slice(i,i+32768)
            s[sl]=T[sl]-np.abs(E[sl]+subset_sum(a[sl],v[:p])+(int(v[-1])if free else 0))
            if implicit is not None:s[sl][~implicit[sl]]=1<<61
        records.append([len(j),round(m),int(s.min())])
        if s.min()>=m-32:
            b=solve_lp(a[j],E[j],T[j],p,True,free)
            v=b['mods']
            for i in range(0,len(a),32768):
                sl=slice(i,i+32768)
                s[sl]=T[sl]-np.abs(E[sl]+subset_sum(a[sl],v[:p])+(int(v[-1])if free else 0))
                if implicit is not None:s[sl][~implicit[sl]]=1<<61
            f=dict(bound=b['bound'],mods=v.tolist(),min_margin=int(s.min()),min_x=int(s.argmin()+1),tested=N if implicit is None else int(implicit.sum()),free_intercept=free,failures=int((s<0).sum()),progress=records,price=price(int(s.min()),p),dual=[[int(j[i])+1,a,h]for i,a,h in b['dual']])
            if 'support'in b:f['support']=[[int(j[i])+1,a]for i,a in b['support']]
            return f
        j=np.unique(np.r_[j,worst_rows(s,100)])
    raise ValueError('separation')
def seed(R,model,cut=False):
    a=R['W'];m=np.empty(N,I)
    for i in range(0,N,65536):
        sl=slice(i,i+65536);t=a[sl]
        err=((t<<28)+R['bias'][sl]-refs()[sl,0]).view(I)+subset_sum(t,model['fit']['mods'])
        m[sl]=refs()[sl,1].view(I)-np.abs(err)
    return np.r_[np.array([j-1 for j,v in model['fit']['support']]),worst_rows(m,350)]
def direct(name='key12',code=1):
    code=int(code);R=get(name,code);start=seed(R,read(name+'_basis')['model'])
    data={}
    for mode in ('down','up','trit','same-sign'):
        a,b=R['W'],R['V']
        bias=R['bias']
        if mode=='down': W=a>>1;V=b>>1;T=W<<29
        if mode=='up': W=(a+1)>>1;V=(b+1)>>1;T=W<<29
        if mode=='same-sign':
            # Suppress the final MAIN output digit before dispatch only on k=0.
            W=np.where(R['k']==0,(a+1)>>1,a>>1)
            V=np.where(R['k']==0,(b+1)>>1,b>>1)
            T=W<<29
        if mode=='trit':
            # Three distinguishable low levels in place of four.
            def three(w):
                l=np.array([0,5,5,6],U)[w&3]
                h0=np.array([0,1,3,4],U)[(w>>31)&3]
                high=np.where(R['k']<6,l,h0)
                return ((w>>2)&((1<<29)-1))|(high<<29)
            W=three(a);V=three(b);T=(a>>2)<<30
        E=(T+bias-refs()[:,0]).view(I);del T
        same=(W==V)
        if mode=='trit':same&=((a>>2)==(b>>2))
        A=screen(W,E,refs()[:,1].view(I),32,start,True,same)
        B=screen(W,E,refs()[:,1].view(I),32,start,False,None)
        print(name,code,mode,int(Fraction(A['bound'])),int(Fraction(B['bound'])),A['tested'],B['failures'],flush=True)
        data[mode]=dict(immutable_with_constant=A,all_with_fixed_selector=B)
        del W,V,E,same
    dump('direct_'+name+'_'+str(code),dict(snapshot=name,words_sha256=sha(R.filename),code=code,tests=data))
if __name__=='__main__':direct(*sys.argv[1:])
