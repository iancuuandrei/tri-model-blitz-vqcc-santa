"""Only numerical experiments. No synthesis cost assigned to a lookup table."""
from rounding import *
import ctypes as ct
import subprocess
styles=json.loads((HERE.parent/'new_linear'/'fold.json').read_text())
sol=next(a for a in styles if a['style']=='661')
cen=np.arange(-262144,262144,64,dtype=np.int64)
def Href(p):return fold(p,'661')-2*p
h0=ideal(cen+32.)-2*(cen+32)+1
def run():
    dll=HERE/'slack.dll'
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-static-libgcc','-static-libstdc++','-shared',str(HERE/'slack.cpp'),'-o',str(dll)],check=True)
    lib=ct.CDLL(str(dll)); f=lib.tally;f.argtypes=[ct.c_int]+[ct.c_void_p]*6;f.restype=None
    table=((np.arange(256)[:,None]>>np.arange(8))&1)@np.pad(np.array(sol['delta'],dtype=np.int64),(0,7)).reshape(5,8).T
    table=table.T.copy()
    margin=np.full((8192,41),2**60,np.int64);worst=np.zeros_like(margin)
    invalid=np.zeros_like(margin,dtype=np.int32);count=np.zeros(8193,np.int32)
    diffs=0
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        D5=~tapered(g,d,5,12,5)[0]
        D4=quotient(g,d,'24444444')[0]
        diffs+=int(np.sum(D4!=D5))
        p=second(D5,d)^np.maximum(0,k-7)
        target,tol=reference(x)
        off=np.where(x==1,7,np.where(x==2,4,np.where(x==3,3,0)))
        target=target-(off.astype(np.uint64)<<61)
        pack=np.column_stack([x,k,q,p,target.view(np.int64),tol,h0[(p+262144)>>6],Href(p)]).copy(order='C')
        f(len(x),*(v.ctypes.data for v in [pack,table,margin,worst,invalid,count]))
    idx=(np.arange(8192),20+Href(cen)-h0)
    print('f4 vs f5',diffs,'661',margin[idx].min(),worst[idx][margin[idx].argmin()],count[-1],flush=True)
    assert margin[idx].min()==sol['min_slack'] and count[-1]==0 and diffs==0 and int(count[:-1].sum())==N
    np.savez_compressed(HERE/'atlas.npz',margin=margin,worst=worst,invalid=invalid,count=count[:-1],h0=h0)
    return dict(cases=N,unmatched_div1=diffs,control_margin=int(margin[idx].min()),worst_x=int(worst[idx][margin[idx].argmin()]),occupied=int((count[:-1]>0).sum()))
def score(h,margin):
    j=h+20-h0
    mask=(j<0)|(j>=41)
    slack=margin[np.arange(8192),j.clip(0,40)]
    return np.where(mask,-(1<<58),slack)
def grid():
    arr=np.load(HERE/'atlas.npz');margin=np.where(arr['invalid']>0,-(1<<57),arr['margin'])
    out=[]
    for b in (6,7,8,9):
        L=1<<(b-6)
        H=h0[::L,None]+np.arange(-6,21)
        c=(cen[::L]>>b)&1
        mm=np.stack([score(np.repeat(col,L),margin).reshape(-1,L).min(axis=1) for col in H.T],axis=1)
        mm=np.where(((H-c[:,None])&1)==0,mm,-(1<<58))
        best=mm.max(axis=1)
        choices=H[np.arange(len(H)),mm.argmax(axis=1)]
        out.append(dict(bits=19-b,b=b,failed_cells=int(np.count_nonzero(best<=0)),unrestricted_slack=int(best.min()),winning_cells=int(np.count_nonzero(best>sol['min_slack'])),min_options=int(np.min((mm>=sol['min_slack']).sum(axis=1))),median_options=float(np.median((mm>=sol['min_slack']).sum(axis=1)))))
    return out
if __name__=='__main__':
    data=run();data['screens']=grid();print(data,flush=True)
    (HERE/'atlas.json').write_text(json.dumps(data,indent=2)+'\n')
