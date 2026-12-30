# SPDX-License-Identifier: Apache-2.0
"""Screen alternatives to the final two nonlinear cubic controls. The control
with bit zero is used only as a rounding carry. Delivery of U0 is still free."""
from cubic_screen import *
from guide import *
from itertools import product
def variants():
    t,c,b,v,raw,h=cheap_tables()
    a=np.arange(16);ab=a%8
    for bit in (0,1,2):
        for m in range(32):
            val=np.bitwise_count((a|16)&m)&1
            g=np.array([0,0,0,1,1,3,4,7],I)[ab]
            y=((g>>bit)&1)
            off=(val-y)*(1-2*(a>>3))*(1<<bit)
            alt=raw+off[c]
            yield (bit,m),((alt&-2)|(t&1)),off
def coeffs(v):
    w=get()
    for x in chunks(65536):
        h=w[x-1];q=h['q'].astype(I);k=h['k'].astype(I)
        p=h['P'].astype(I)
        u=2*p+v[(p>>7)+2048]
        yield w,x,q,k,p,u
def model(v):
    # Test the restricted decoder on all 447,324 attainable integer P words.
    w=get()
    p=np.unique(w['P']).astype(I);u=2*p+v[(p>>7)+2048]
    keep=valid(p,u)
    from formulae import lift_neg as prog
    from verify_logic import run
    C=(u>>8)-(p>>7)
    for t in (p>>7,u>>8):
        r=(t^(t>>15))>>8
        lo,hi=run(prog,dict(zip(prog['inputs'],cols(C,2)+cols(r,3))))
        keep&=((lo+hi*2)==((-C>>2)&3))&((u^p)>=0)&(C>=-1)&(C<=8)
    return int(np.sum(~keep))
def fields(w,h,u):
    q=h['q'].astype(I);k=h['k'].astype(I)
    w0,w1=[route(main(q,u^j)[0],k).astype(U) for j in (0,1)]
    return w0,w1
def cache():
    f=BASE/'scratch/cubeop.bin'
    dt=np.dtype([('W0','<u8'),('W1','<u8'),('U','<i4'),('s0','<i8'),('s1','<i8')])
    t,code,base,cub,raw,old=cheap_tables()
    flipped=raw+np.where(cub&1,-1,1)*(1-2*(code>>3))
    # A toggle of the magnitude LSB either has no effect, or changes U by two.
    new=(flipped&-2)|(t&1)
    if not f.exists():
        a=f.with_suffix('.tmp')
        mod=delta0()
        with a.open('wb') as out:
            for w,x,q,k,p,u in coeffs(new):
                h=w[x-1];r=np.empty(len(x),dtype=dt)
                r['W0'],r['W1']=fields(w,h,u)
                r['U']=u
                for j in (0,1):
                    W=r['W'+str(j)]
                    raw=((W<<28)+(h['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
                    r['s'+str(j)]=refs()[x-1,1].view(I)-np.abs(raw+subset_sum(W,mod))
                r.tofile(out)
        a.replace(f)
    return np.memmap(f,mode='r',dtype=dt,shape=(N,))
def analyze():
    w=get();x0=tables();x1=cache()
    # Restrict to unchanged (under the final bit flip) true controls. Every
    # row gives a necessary inequality for *any* temporal U0 parity.
    idx=np.unique(np.r_[np.arange(255),*[worst_rows(np.where(t['W0']==t['W1'],t['s0'],1<<62),800) for t in (x0,x1)]])
    a=w[idx];t0=x0[idx];t1=x1[idx];del x0,x1
    results=[]
    th=refs()[idx]
    m=(a['P'].astype(I)>>7)+2048
    orig=correction()
    for (bit,k),v,o in variants():
        if bit!=0:continue
        inv=model(v)
        use=v[m]!=orig[m]
        W=np.where(use,t1['W0'],t0['W0']);W1=np.where(use,t1['W1'],t0['W1'])
        keep=W==W1
        e=((W<<28)+(a['oct'].astype(U)<<61)-th[:,0]).view(I)
        fit=solve_lp(W[keep],e[keep],th[keep,1].view(I),33)
        results.append([round(fit['upper']),k,inv,o.tolist()])
    print('best',sorted(results,reverse=True)[:6],flush=True)
    write('affine_cube_bounds',dict(immutable_subset=idx.tolist(),candidates=sorted(results,reverse=True)))
if __name__=='__main__':analyze()
