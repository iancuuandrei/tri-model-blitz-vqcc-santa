# SPDX-License-Identifier: Apache-2.0
"""Family A: affine parity leading phase, 18 sign-directed residual rows."""
from exact import *
from barriers import fwht
from rev import Circuit,bitvec
from build import norm,root,subshift,local

def leading(m):
    # F(q,k) = 2^k/c in turn units. All functions and all transforms are integer.
    M=1<<(m+4)
    tab=[]
    for z in range(M):
        k=z>>m
        c=(2*((1<<m)+(z&((1<<m)-1)))+1)<<(9-m)
        tab.append((((1<<(65+k))//c)+1)//2 if k<=10 else 0)
    vals=np.array(tab,dtype=object)
    T=fwht(vals)
    coeff=np.array([(int(-2*t)+M//2)//M for t in T],dtype=object)
    coeff[0]=0
    y=tab[0]+(coeff.sum()-fwht(coeff))//2
    exact=np.array([v%U for v in y],dtype='u8')
    coeff[0]=tab[0]
    return exact,list(map(int,coeff)),max(abs(v) for v in (vals-y))

def count(lead):
    m=7;h=26;f=7;a=9-m;b=h-m;g=4
    qcount=123
    c=Circuit(qcount,smart=True)
    K=norm(c)
    c.mark='root'
    c.add(bitvec(-1536**2,22),c.x)
    q=root(c,c.take(f)+c.x,f,h)
    c.mark='direct'
    tmp=c.take(1)[0]
    for i,angle in enumerate(lead):
        if not angle:continue
        start=len(c.layers)
        ctrl=0
        if not i:ctrl=1
        for j,t in enumerate(q[b:h]+K):
            if i>>j&1:ctrl^=t
        c.xor(ctrl,tmp)
        c.angles([0]*i+[tmp])
        local(c,start)
    c.drop([tmp])
    c.mark='denominator'
    # r=(2q+1)2^(9-h), c=d*2^a. Product D=d*(2q+1) uses 37 bits.
    d=[1]+q[b:]
    D=c.take(37)
    for j,u in enumerate(d):
        partial=[]
        temps=[]
        if u==1:partial=[1]+q
        else:
            partial=[u]
            for v in q:
                if v==1 or v==u:partial.append(u)
                else:
                    t=c.take(1)[0]
                    temps.append((t,u,v));partial.append(t)
            forward,undo=c.layer()
            for t,uu,v in temps:forward.ccx(uu,v,t)
            for t,uu,v in temps:undo.cz(uu,v,c.hmr(undo,t))
            # The temporary products are needed in both directions. Re-create
            # them before undoing the add, release them right after the add.
        subshift(c,D,partial,j,0)
        if temps:
            forward,undo=c.layer()
            for t,uu,v in temps:forward.cz(uu,v,c.hmr(forward,t))
            for t,uu,v in temps:undo.ccx(uu,v,t)
            c.drop([t for t,_,_ in temps])
    c.mark='residual'
    R=c.take(b+g+3)
    c.xor(1,R[g])
    for j in range(b-1):c.xor(q[j]^1,R[g+1+j])
    for j in range(g+b,len(R)):c.xor(q[b-1],R[j])
    Y=[]
    for j in range(19):
        s=R.pop()
        if j:c.xor(1,s)
        Y.insert(0,s)
        if j<18:subshift(c,R,D,a+g-19-j,s if j else s^1)
    c.mark='route'
    # Sign-extend to 36 positions, with 10 clean zeros for the legal shifts.
    extra=c.take(46-len(Y))
    for x in extra[:36-len(Y)]:c.xor(Y[-1],x)
    Y+=extra
    for j,k in enumerate(K):
        step=1<<j
        for i in reversed(range(step,len(Y))):c.swap(k,Y[i],Y[i-step])
    c.angles([0]*len(lead)+Y[:36])
    return c.stats()

if __name__=='__main__':
    target,tol=reference()
    lead,coeff,dev=leading(7)
    a=np.fromfile('split_addr.raw',dtype='u2')
    w=np.fromfile('split.raw',dtype='u8')
    assert len(a)==N and len(w)==N
    fitres=fit(*word36(w),ref=(target-lead[a],tol))
    st=count(coeff)
    r,t=classes(coeff+fitres['angles'])
    st.update(leading_max_rounding_units=dev,leading_angles=len(coeff),residual_lp=fitres,rotations=r,T=t)
    if fitres['margin']>0:
        charge=(r*(.56*math.log2(U*r/(math.pi*fitres['margin']))+5.3)+t)*.25
        st.update(charge=charge,score=st['Q']*(charge+st['toffoli']))
    Path('split.json').write_text(json.dumps(st,indent=2))
    print({k:v for k,v in st.items() if k!='residual_lp'},fitres['margin'],fitres['failed'])
