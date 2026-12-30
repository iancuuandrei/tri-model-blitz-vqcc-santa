# SPDX-License-Identifier: Apache-2.0
"""Council 02 seat 4, clean-room CPU experiments. Run only via ../guard.py."""
import sys, time, os, math, hashlib, json, ctypes
from pathlib import Path
import numpy as np
start = time.perf_counter()
out = Path.cwd()
base = out.parents[1]
strike = base.parent
ver = strike.parent / 'data/official/verifiers/dfthcsos'
sys.path.insert(0,str(ver.parent))
files = {
    'ref':base/'council_01/chair/femoco_ref_cache.npz',
    '78':strike/'chem_astra_v6apex_rtx5050_allgreen/submission_base_11_127_37.npz',
    '89':strike/'chem_astra89_certify_v7apex_267m_allgreen/release/submission.npz',
    '90':strike/'chem_astra_gpu90_r10_r9_leafcure/runs/B/endgame_cureR/candidates/augmented4/candidate.npz',
}
def log(*a):
    print(round(time.perf_counter()-start,2),*a,flush=True)

from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def peak():
    counters = (ctypes.c_size_t*12)()
    counters[0] = ctypes.sizeof(counters)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(counters),ctypes.sizeof(counters))
    return counters[1]
def data(k):
    with np.load(files[k],allow_pickle=False) as t:
        return dict(t)
with np.load(files['ref']) as ref:
    i,j = ref['tril_i'],ref['tril_j']
    pair = ref['w_pair']
    target = ref['M_shifted']
    h1,S,beta,ecore,upper = (ref[k] for k in ('h1_thc','S','beta_1','ecore','energy_upper'))
def pack(u):
    return u[:,i]*u[:,j]*pair

def xof(P,w):
    return w.transpose(0,2,1)@P.reshape(*w.shape[:2],-1)
def error(X):
    Y=X.reshape(-1,len(pair))
    return Y.T@Y-target
def metrics(a,ed,w,W):
    rho=dm.reconstruct_u_vectors(a/64.,ed)
    rho/=np.linalg.norm(rho,axis=1,keepdims=True)
    u1,U=dm.split_u_vectors(rho,w)
    X=dm.reconstruct_x(U,w)
    X=np.tril(X)+np.swapaxes(np.tril(X,-1),-1,-2)
    P=X[:,:,i,j]*pair
    err=error(P)
    e2=float(np.linalg.norm(err))
    del err
    mat=dm.build_h1_prime(h1,S,beta,113,W,X)
    ev=np.linalg.eigvalsh(mat)
    lh1=float(np.abs(ev).sum())
    norm=lh1+dm.lambda_h2(w,W)
    gap=float(upper-(ecore-113*beta-(lh1-np.sum(ev))-0.5*np.sum(W**2)))
    eff=dm._exact_lambda_eff(ev,w,W,float(beta),float(ecore),113,float(upper))
    e1=dm.h1_thc_reconstruction_error(u1,h1,S,beta,113,W,X)
    ok=e1<=.02 and e2<=.02 and gap>3.914898 and norm>49. and 0<gap<=2*norm and eff is not None and math.isclose(eff,math.sqrt(gap*(2*norm-gap)),rel_tol=1.e-6)
    return dict(e1_mHa=e1*1e3,e2_mHa=e2*1e3,lam1=lh1,Lambda=norm,gap=gap,eff=eff,ok=bool(ok))
def raw(k):
    z=data(k)
    a=z['angle_words'].astype(int)
    w=z['W']
    return a,z['tree_edges'],w,z['H2_I']-w.sum(axis=1)
def makeP(a,ed):
    u=dm.reconstruct_u_vectors(a[76:]/64.,ed)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    return u,pack(u)
def gauges(a,ed):
    # Each edge reverses two downstream signs, absorbing a possible half turn.
    f=np.ones((len(a),76),np.int64)
    b=a.copy()
    for t in range(74,-1,-1):
        p,c=ed[t]
        z=a[:,t]*f[:,p]*f[:,c]
        b[:,t]=z%64
        f[:,p]*=1-2*((z//64)%2)
    U=dm.reconstruct_u_vectors(a/64.,ed)
    U2=dm.reconstruct_u_vectors(b/64.,ed)
    diff=float(np.max(np.abs(U2-U*f[:,:1])))
    assert diff<1e-14
    return b,diff

def gram_prep(P,w):
    r,b,c=w.shape
    # D_r = P_r T P_r^t, G_rs=P_r P_s^t
    G=(P@P.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    Pr=P.reshape(r,b,-1)
    D=(P@target).reshape(r,b,-1)@Pr.transpose(0,2,1)
    return G,D
def tr(x):
    return x.swapaxes(-1,-2)
def weight(P,w,iters,report=False):
    r,b,c=w.shape
    G,D=gram_prep(P,w)
    def fg(w):
        A=G@w[None]
        C=tr(w)[:,None]@A
        D1=D@w
        g=(A@tr(C)).sum(axis=1)-D1
        return float(np.sum(C*C)-2*np.sum(w*D1)),g
    g0=G[np.arange(r),np.arange(r)]
    Gi=np.linalg.inv(g0+np.eye(b)*1.e-11)
    Ci=np.linalg.inv(tr(w)@g0@w+np.eye(c)*1e-10)
    F,g=fg(w)
    Fi=F
    if report: log('weight begin',F,np.linalg.norm(g),np.sum(g*(Gi@g@Ci))*1e6)
    hist=[]
    for it in range(iters):
        q=g.copy()
        if hist:
            al=[]
            for ss,ys,rho in reversed(hist):
                alpha=rho*np.sum(q*ss)
                q-=alpha*ys
                al.append(alpha)
            p=Gi@q@Ci
            ss,ys,rho=hist[-1]
            p*=np.sum(ss*ys)/np.sum(ys*(Gi@ys@Ci))
            for (ss,ys,rho),aa in zip(hist,reversed(al)):
                p+=(aa-rho*np.sum(p*ys))*ss
        else: p=Gi@q@Ci
        scale=1.
        dec=float(4*np.sum(g*p))
        if dec<5e-14: break
        for ls in range(12):
            new=w-scale*p
            f2,g2=fg(new)
            if f2<=F-.0001*dec*scale: break
            scale*=.5
        else: break
        ss=new-w;ys=g2-g
        if np.sum(ss*ys)>0:
            hist.append((ss,ys,1./np.sum(ss*ys)))
            if len(hist)>8: hist.pop(0)
        w,F,g=new,f2,g2
        if report and it in (0,1,2,4,9,19,39,79,iters-1):log('weight',it,scale,(F-Fi)*1e6, np.linalg.norm(g), np.sum(g*(Gi@g@Ci))*1e6)
    return w

def unpack(x):
    A=np.empty((*x.shape[:-1],76,76))
    A[...,i,j]=A[...,j,i]=x/pair
    return A
def rowdot(x,y):
    return np.einsum('ij,ij->i',x,y)
def field(P,w):
    X=xof(P,w)
    E=error(X)
    Y=(w@X).reshape(len(P),-1)
    H=(w@(X.reshape(-1,len(pair))@E).reshape(X.shape)).reshape(len(P),-1)
    return E,Y,H
def gradients(a,ed,u,Y,H):
    B=np.einsum('npq,nq->np',unpack(H),u)
    F=B.copy();V=u.copy()
    g=[];mass=[]
    for h in range(74,-1,-1):
        p,c=ed[h]
        g.append(8*(F[:,c]*V[:,p]-F[:,p]*V[:,c])*np.pi/64.)
        mass.append(V[:,p]**2+V[:,c]**2)
        ang=np.pi/64*a[76:,h]
        co=np.cos(ang);si=np.sin(ang)
        for arr in (V,F):
            arr[:,p],arr[:,c]=co*arr[:,p]+si*arr[:,c],co*arr[:,c]-si*arr[:,p]
    g,mass=np.array(g[::-1]).T,np.array(mass[::-1]).T
    cost=4*mass*rowdot(Y,Y)[:,None]*(np.pi/64.)**2
    return g,cost,mass

def probes(a,ed,g,cost,n):
    # Filter by projected residual (best 1-step plus short multi-step and
    # directions with strong gradients). No approximations after this screen.
    gain=np.abs(g)-cost
    d1=np.argmax(gain,axis=1)
    f=np.arange(len(g))
    sg=np.where(g>0,-1,1)
    top=gain[f,d1]
    sel=np.argsort(-top)[:n//2]
    choices={(int(z),int(d1[z]),int(sg[z,d1[z]])) for z in sel}
    # Nearest continuous minimizer, clipped to at most four lattice steps.
    steps=np.clip(np.rint(.5*np.abs(g)/(cost+1e-30)),1,4).astype(int)
    rate=steps*np.abs(g)-steps**2*cost
    for z,b in zip(*np.unravel_index(np.argsort(-rate.ravel())[:n],g.shape)):
        if len(choices)>=3*n//4:break
        choices.add((int(z),int(b),int(sg[z,b]*steps[z,b])))
    for z,b in zip(*np.unravel_index(np.argsort(-(g*g/(cost+1e-28)).ravel())[:n],g.shape)):
        if len(choices)>=n:break
        choices.add((int(z),int(b),int(sg[z,b])))
    return np.array(sorted(choices)).T
def exact_pairs(D,Y,H,E,rows,w):
    # For two distinct rows a,b of a fixed factorization, change their packed
    # projectors by d_a,d_b. Delta E = D.T Y + Y.T D + D.T B D, B=Wsel Wsel.T.
    # Return all single changes and cross increments of the squared norm.
    # t_i = Y_i + B_ii d_i/2; add B_ij(d_i d_j^T+d_j d_i^T) to the two deltas.
    b=w.shape[1]
    W=w[rows//b,rows%b]
    B=W@W.T
    B*=(rows[:,None]//b==rows[None,:]//b)
    T=Y[rows]+.5*B.diagonal()[:,None]*D
    F=(D@E)@D.T
    A=D@D.T
    C=D@T.T
    G=T@T.T
    d=A.diagonal()
    c=C.diagonal()
    single=4*rowdot(D,H[rows])+2*B.diagonal()*F.diagonal()+2*d*G.diagonal()+2*c*c
    cross=4*(A*G+C*C.T)
    cross+=4*B*(F+d[:,None]*C.T+d[None,:]*C+A*(c[:,None]+c[None,:]))
    cross+=2*B**2*(A*A+d[:,None]*d[None,:])
    return single,cross
def pick(a,ed,P,w,Y,H,E,g,cost,n=1000):
    rows,h,step=probes(a,ed,g,cost,n)
    # Exact evaluation of two-coordinate moves on *one* vector as well.
    best=np.argsort(-(np.abs(g)-cost),axis=1)[:,:2]
    r=np.arange(len(g))
    v=np.take_along_axis(np.abs(g)-cost,best,axis=1).sum(axis=1)
    sel=np.argsort(-v)[:n//5]
    ha,hb=best[sel].T
    sa=np.where(g[sel,ha]>0,-1,1)
    sb=np.where(g[sel,hb]>0,-1,1)
    trial=a[rows+76].copy()
    trial[np.arange(len(rows)),h]+=step
    both=a[sel+76].copy()
    both[np.arange(len(sel)),ha]+=sa
    both[np.arange(len(sel)),hb]+=sb
    trial=np.concatenate([trial,both])%128
    original=len(rows)
    rows=np.r_[rows,sel]
    u2=dm.reconstruct_u_vectors(trial/64.,ed)
    u2/=np.linalg.norm(u2,axis=1,keepdims=True)
    D=pack(u2)-P[rows]
    single,cross=exact_pairs(D,Y,H,E,rows,w)
    z=single[:original]
    gain=cross[:original,:original]+z[None,:]+z[:,None]
    gain[rows[:original,None]==rows[None,:original]]=np.inf
    q1,q2=np.triu_indices(original,1)
    best2=np.unravel_index(np.argmin(gain),gain.shape)
    extra=(gain[q1,q2]<np.minimum(z[q1],0)+np.minimum(z[q2],0)-1e-14)
    # Distinct-row pairs whose components separately fail are true 2-opt escapes.
    esc=(gain[q1,q2]<0)&(z[q1]>=0)&(z[q2]>=0)
    add=np.flatnonzero(extra)
    if len(add)>5000:
        add=add[np.argsort(gain[q1[add],q2[add]])[:5000]]
    # Re-score interactions after each choice using the order-two expansion
    # at the frozen point. Three-way terms for edits in the same rho may
    # remain, so only a new full Gram evaluation can accept a batch.
    xx,yy=q1[add],q2[add]
    mix=cross[xx,yy]
    chosen=[];ends=[];kinds=[]
    marginal=single.copy()
    while len(chosen)<len(rows):
        best=int(np.argmin(marginal))
        idx=[best]
        val=marginal[best]
        if len(xx):
            tmp=marginal[xx]+marginal[yy]+mix
            kk=int(np.argmin(tmp))
            if tmp[kk]<val:
                val=tmp[kk]
                idx=[int(xx[kk]),int(yy[kk])]
        if val>=-1e-15:break
        for t in idx:
            marginal+=cross[t]
            marginal[rows==rows[t]]=np.inf
            chosen.append(t)
        ends.append(len(chosen))
        kinds.append('across' if len(idx)==2 else 'within' if idx[0]>=original else 'single')
    info=dict(num_single=int(original),within_row=len(sel),across_rows=int(np.isfinite(gain).sum()//2),
              two_only=int(np.sum(esc)),single_good=int((z<0).sum()),best_single_mHa2=float(z.min()*1e6),
              best_pair_mHa2=float(gain[best2]*1e6),proposed_pairs=sum(v!="single" for v in kinds))
    # Independent check of the best cross-row formula with a new packed Gram.
    ix=list(best2)
    P2=P.copy()
    P2[rows[ix]]+=D[ix]
    v0=np.sum(E*E)
    pred=float(gain[best2])
    E2=error(xof(P2,w))
    diff=abs(np.sum(E2*E2)-v0-pred)
    info['pair_check_abs_Ha2']=float(diff)
    assert diff<1e-13
    del P2,E2
    for count in [len(ends),len(ends)//2,len(ends)//8,1]:
        if not count or not ends:continue
        ids=chosen[:ends[count-1]]
        an=a.copy()
        an[76+rows[ids]]=trial[ids]
        _,Pn=makeP(an,ed)
        val=np.linalg.norm(error(xof(Pn,w)))**2
        if val<v0:
            info.update(accepted=dict(Counter(kinds[:count])),nchanged=int(np.count_nonzero(a!=an)),observed_delta_mHa2=float((val-v0)*1e6))
            return an,info
    info.update(nchanged=0,observed_delta_mHa2=0.)
    return a,info

def trial(k,cycles,n=900):
    a,ed,w,W=raw(k)
    a0=a.copy()
    goal=solve_offsets(a,ed,w,W)
    info=[]
    log(k,'base',metrics(a,ed,w,W))
    for loop in range(cycles+1):
        u,P=makeP(a,ed)
        w=weight(P,w,60 if not loop else 26)
        E,Y,H=field(P,w)
        val=float(np.linalg.norm(E)*1e3)
        W,off=tune_offset(a,ed,w,W,goal)
        if loop==cycles:
            log(k,'end',val)
            break
        g,cost,mass=gradients(a,ed,u,Y,H)
        an,step=pick(a,ed,P,w,Y,H,E,g,cost,n)
        del E,Y,H
        step['e2_refit_mHa']=val
        step['offset']=off
        info.append(step)
        log(k,'pass',loop,step,peak())
        a=an
    log(k,'weight final',metrics(a,ed,w,W), 'diff',np.sum(a!=a0),peak())
    return a,ed,w,W,info

def tune_offset(a,ed,w,W,goal):
    # W is the native offset, not the optimization array named "W".
    # Vary just this offset by ridge regression toward the original H1'
    # contraction. Re-test the actual matched-eigenvalue error and floors.
    u,P=makeP(a,ed)
    X=xof(P,w).reshape(-1,len(pair))
    U1=dm.reconstruct_u_vectors(a[:76]/64.,ed)
    U1/=np.linalg.norm(U1,axis=1,keepdims=True)
    wt=W.ravel()
    cov=X@X.T
    rhs=X@(goal-wt@X)
    base=h1-56.5*S+beta*np.eye(76)
    mat0=base-unpack(wt@X)
    score=float('inf')
    best=W.copy()
    record={}
    for reg in (1e-6,1e-3,.05):
        dw=np.linalg.solve(cov+reg*np.eye(len(wt)),rhs)
        A=unpack(dw@X)
        for t in (0.,.25,.5,.75,1.,1.1):
            m=mat0-t*A
            ev,V=np.linalg.eigh(m)
            row,col=dm.linear_sum_assignment(-np.abs(U1@V))
            err=float(np.linalg.norm((U1[row].T*ev[col])@U1[row]-m))
            ww=(wt+t*dw).reshape(W.shape)
            l1=float(np.abs(ev).sum())
            norm=l1+dm.lambda_h2(w,ww)
            gap=float(upper-(ecore-113*beta-(l1-np.sum(ev))-.5*np.sum(ww**2)))
            if norm>49. and 3.914898<gap<2*norm:
                eff=math.sqrt(gap*(2*norm-gap))
                value=eff+max(err-.019999,0)*1e5
                if value<score:
                    score=value
                    best=ww
                    record=dict(reg=reg,t=t,e1_mHa=err*1e3,gap=gap,eff=eff)
    # Matched eigenvalue Jacobian. E1 is the only reconstruction error
    # directly affected by this offset. The H2 fit is invariant.
    if record.get('e1_mHa',0.)>19.999:
        for step in range(4):
            mat=base-unpack(best.ravel()@X)
            ev,U=np.linalg.eigh(mat)
            row,col=dm.linear_sum_assignment(-np.abs(U1@U))
            Q=pack(U1[row])
            R=ev[col]@Q-mat[i,j]*pair
            jac=X-(X@pack(U.T[col]).T)@Q
            direction=-np.linalg.solve(jac@jac.T+2e-6*np.eye(len(wt)),jac@R)
            current=best.copy()
            found=False
            for scale in (1.,.5,.25,.125):
                ww=current+scale*direction.reshape(W.shape)
                mat1=base-unpack(ww.ravel()@X)
                ev1,V=np.linalg.eigh(mat1)
                row,col=dm.linear_sum_assignment(-np.abs(U1@V))
                err=float(np.linalg.norm((U1[row].T*ev1[col])@U1[row]-mat1))
                l1=float(np.abs(ev1).sum())
                norm=l1+dm.lambda_h2(w,ww)
                gap=float(upper-(ecore-113*beta-(l1-np.sum(ev1))-.5*np.sum(ww**2)))
                if norm>49. and 3.914898<gap<2*norm:
                    eff=math.sqrt(gap*(2*norm-gap))
                    value=eff+max(err-.019999,0)*1e5
                    if value<score:
                        found=True
                        best=ww
                        score=value
                        record=dict(jacobian_step=step+1,scale=scale,e1_mHa=1e3*err,gap=gap,eff=eff)
            if not found or record['e1_mHa']<19.999:break
    return best,record
def solve_offsets(a,ed,w,W):
    return W.ravel()@xof(makeP(a,ed)[1],w).reshape(-1,len(pair))

import heapq
def validate_tree(ed):
    seen={0}
    assert ed.shape==(75,2)
    for p,c in ed:
        assert int(p) in seen and int(c) not in seen and 0<=c<76
        seen.add(int(c))
def encode(U,ed):
    z=U.copy()
    a=np.zeros((len(U),75),int)
    for t in range(74,-1,-1):
        p,c=ed[t]
        a[:,t]=np.rint(np.arctan2(z[:,c],z[:,p])*64/np.pi).astype(int)%128
        z[:,p]=np.hypot(z[:,p],z[:,c])
        z[:,c]=0
    return a
def node_tree(ed):
    roots={p:p for p in range(76)}
    for p,c in reversed(ed.tolist()):
        roots[p]=(roots[p],roots.pop(c))
    return roots[0]
def leaves(tree):
    return [tree] if isinstance(tree,int) else leaves(tree[0])+leaves(tree[1])
def huff(mass,idx,spine=0):
    idx=sorted(idx,key=lambda q:(-mass[q],q))
    pending=[(float(mass[q]),q,q) for q in idx[spine:]]
    heapq.heapify(pending)
    seq=76
    while len(pending)>1:
        x,_,a=heapq.heappop(pending)
        y,_,b=heapq.heappop(pending)
        heapq.heappush(pending,(x+y,seq,(a,b)))
        seq+=1
    tree=pending[0][2]
    for q in reversed(idx[:spine]):tree=(tree,q)
    return tree
def order_tree(tree,mass):
    edges=[]
    def visit(t):
        if isinstance(t,int):return t,float(mass[t])
        p,x=visit(t[0]);c,y=visit(t[1])
        if c<p:p,c=c,p
        edges.append((x+y,p,c))
        return p,x+y
    visit(tree)
    ed=np.array([v[1:] for v in sorted(edges,key=lambda v:-v[0])])
    validate_tree(ed)
    return ed
def soft_comb(tr0,mass,count):
    # Rewire disjoint peripheral triples chosen by aggregate sensitivity.
    small=[]
    def find(t):
        if isinstance(t,int):return
        idx=leaves(t)
        if len(idx)==3:small.append((float(mass[idx].sum()),idx,t))
        else:
            find(t[0]);find(t[1])
    find(tr0)
    repl={}
    for _,idx,t in sorted(small)[:count]:
        # Try the other two pairings and retain the lighter changed pair.
        old=next(x for x in t if isinstance(x,int))
        alone=max((x for x in idx if x!=old),key=lambda q:mass[q])
        repl[t]=(tuple(x for x in idx if x!=alone),alone)
    def replace(t):
        if t in repl:return repl[t]
        if isinstance(t,int):return t
        return replace(t[0]),replace(t[1])
    return replace(tr0)
def stiffness(u,ed,weights):
    # Root-normalized derivative squared: ||du/dtheta_e||^2 is the total
    # squared amplitude below that split (theta in radians).
    v=u*u
    mass=[]
    for p,c in reversed(ed):
        v[:,p]+=v[:,c]
        mass.append(v[:,p].copy())
    m=np.array(mass[::-1]).T
    agg=np.average(m,axis=0,weights=weights)
    grouped=agg.reshape(15,5).mean(1)
    return dict(batch_mass=grouped.tolist(),two_lsb_mean=int(np.sum(grouped[4:]<=1/16)),
                two_lsb_all5=int(np.sum(agg.reshape(15,5)[4:].max(1)<=1/16)),
                three_lsb_all5=int(np.sum(agg.reshape(15,5)[4:].max(1)<=1/64)),
                total=float(agg.sum()),tail55=float(agg[20:].sum()),
                share_first20=float(agg[:20].sum()/agg.sum()))
def refine_tree(a,ed,w,rounds,lock=0):
    # Joint quantized U + reoptimized w, not just a re-encoding.
    # Proposals use the exact derivative with a diagonal curvature estimate.
    # Each vectorized block trial must decrease the full packed loss.
    path=[]
    for it in range(rounds):
        u,P=makeP(a,ed)
        w=weight(P,w,22 if not it else 14)
        E,Y,H=field(P,w)
        loss=float(np.linalg.norm(E))
        g,cost,mass=gradients(a,ed,u,Y,H)
        unit=np.ones(75,dtype=int)
        unit[20:]=2**lock
        steps=np.clip(np.rint(-.5*g/((cost+1e-23)*unit)),-2,2).astype(int)*unit
        score=-(steps*g+steps**2*cost)
        accept=0
        # Exact singleton and pair scores, then greedily refresh marginal
        # gains. Use one proposal per vector to avoid inconsistent edits.
        h=np.argmax(score,axis=1)
        high=score[np.arange(len(h)),h]
        rows=np.argsort(-high)[:550]
        rows=rows[high[rows]>1e-16]
        fields=h[rows]
        if len(rows):
            trial=a[76+rows].copy()
            trial[np.arange(len(rows)),fields]+=steps[rows,fields]
            trial%=128
            un=dm.reconstruct_u_vectors(trial/64.,ed)
            un/=np.linalg.norm(un,axis=1,keepdims=True)
            D=pack(un)-P[rows]
            single,cross=exact_pairs(D,Y,H,E,rows,w)
            picks=[]
            gain=single.copy()
            while len(picks)<len(rows):
                b=int(np.argmin(gain))
                if gain[b]>=-1e-16:break
                picks.append(b)
                gain+=cross[b]
                gain[b]=np.inf
            for k in (len(picks),len(picks)//3,len(picks)//12,1):
                if not k or not picks:continue
                idx=picks[:k]
                an=a.copy()
                an[76+rows[idx]]=trial[idx]
                _,Pn=makeP(an,ed)
                val=float(np.linalg.norm(error(xof(Pn,w))))
                if val<loss:
                    accept=k
                    a=an
                    loss2=val
                    break
        del E,Y,H
        path.append(dict(w_only_mHa=1e3*loss,accepted=accept,after_U_mHa=1e3*(loss2 if accept else loss)))
        if not accept:break
    u,P=makeP(a,ed)
    w=weight(P,w,20)
    return a,w,path
def tree_tests(k,names,rounds):
    a0,e0,w0,W=raw(k)
    U=dm.reconstruct_u_vectors(a0/64,e0)
    P=pack(U[76:])
    Y=(w0@xof(P,w0)).reshape(len(P),-1)
    weights=rowdot(Y,Y)
    masses=np.average(U[76:]**2,axis=0,weights=weights)
    tr0=node_tree(e0)
    trees={'base':e0,'reordered':order_tree(tr0,masses),
        'Huffman':order_tree(huff(masses,range(76)),masses),
        'star12':order_tree(huff(masses,range(76),12),masses),
        'comb':order_tree(huff(masses,range(76),74),masses),
        'oneTriple':order_tree(soft_comb(tr0,masses,1),masses),
        'fourTriples':order_tree(soft_comb(tr0,masses,4),masses)}
    goal=solve_offsets(a0,e0,w0,W)
    res={}
    for name in names:
        ed=trees[name]
        validate_tree(ed)
        a=a0 if name=='base' else encode(U,ed)
        frozen=metrics(a,ed,w0,W)
        fixed=stiffness(U[76:],ed,weights)
        vals=dict(edges=ed.tolist(),frozen=frozen,fixed_mass=fixed)
        if name not in ('base','reordered'):
            ao,w,path=refine_tree(a,ed,w0,rounds)
            off,_=tune_offset(ao,ed,w,W,goal)
            u,P=makeP(ao,ed)
            Y=(w@xof(P,w)).reshape(len(P),-1)
            vals.update(refit=metrics(ao,ed,w,off),path=path,nchanges=int(np.sum(a!=ao)),
                        new_mass=stiffness(u,ed,rowdot(Y,Y)))
        else:ao,w,off=a,w0,W
        # Literal two-LSB removal, applied only to the 55 trailing angles.
        locked=ao.copy()
        locked[:,20:]=(4*np.rint(locked[:,20:]/4.)).astype(int)%128
        vals.update(locked_55x2=metrics(locked,ed,w,off))
        if name in ('oneTriple','Huffman') and k=='78':
            vals['coarse_refits']={}
            for power in (1,2):
                q=2**power
                locked=ao.copy()
                locked[:,20:]=(q*np.rint(locked[:,20:]/q)).astype(int)%128
                aln,wl,lp=refine_tree(locked,ed,w,1,lock=power)
                assert not np.any(aln[:,20:]%q)
                of,_=tune_offset(aln,ed,wl,off,goal)
                vals['coarse_refits'][str(power)]=dict(path=lp,measured=metrics(aln,ed,wl,of))
        if name=='oneTriple':vals['coupled']=coupled(ao,ed,w,off)
        res[name]=vals
        log(k,name,round(frozen['e2_mHa'],4),fixed['tail55'],fixed['two_lsb_all5'],
            vals.get('refit',{}).get('e2_mHa'),vals.get('nchanges'),vals['locked_55x2']['e2_mHa'],peak())
    return res

def one_match(a,ed,M):
    U=dm.reconstruct_u_vectors(a[:76]/64.,ed)
    U/=np.linalg.norm(U,axis=1,keepdims=True)
    ev,V=np.linalg.eigh(M)
    row,col=dm.linear_sum_assignment(-np.abs(U@V))
    assert np.array_equal(row,np.arange(76))
    return U,ev[col],V.T[col]
def one_sweep(a,ed,M):
    # Exact per-row Frobenius change at a fixed eigenvector assignment.
    # After the sweep the actual assignment is recomputed before acceptance.
    u,ev,_=one_match(a,ed,M)
    R=(u.T*ev)@u-M
    init=np.linalg.norm(R)
    b=a.copy()
    choices=np.repeat(a[:76],150,axis=0)
    choices[np.arange(len(choices)),np.arange(len(choices))%75]+=np.tile(np.repeat([-1,1],75),76)
    choices%=128
    V=dm.reconstruct_u_vectors(choices/64.,ed).reshape(76,150,76)
    V/=np.linalg.norm(V,axis=2,keepdims=True)
    for k in np.argsort(-np.abs(ev)):
        v=V[k]
        cor=v@u[k]
        deltas=2*ev[k]*(rowdot(v@R,v)-u[k]@R@u[k])+2*ev[k]**2*(1-cor**2)
        h=int(np.argmin(deltas))
        if deltas[h]<-1e-14:
            b[k]=choices[150*k+h]
            R+=ev[k]*(np.outer(v[h],v[h])-np.outer(u[k],u[k]))
    v,ev,_=one_match(b,ed,M)
    return b if np.linalg.norm((v.T*ev)@v-M)<init else a
def joint_step(a,ed,w,W,P,penalty):
    # X=w^T P. For each rho choose v such that v.W=1 and ||v.X|| is
    # minimal with a small ridge. An update w_b += t_b v then shifts
    # the one-body contraction by exactly t_b P_b at a fixed W.
    r,b,c=w.shape
    X=xof(P,w)
    Xf=X.reshape(-1,len(pair))
    M=h1-56.5*S+beta*np.eye(76)-unpack(W.ravel()@Xf)
    U,ev,V=one_match(a,ed,M)
    Q=pack(U)
    R=ev@Q-M[i,j]*pair
    v=np.linalg.solve(X@tr(X)+2.e-6*np.eye(c),W[:,:,None])[:,:,0]
    v/=rowdot(v,W)[:,None]
    Y=(v[:,None,:]@X)[:,0,:]
    # Gram of the linearized H2 updates P_b tensor Y_r + Y_r tensor P_b.
    ids=np.arange(len(P))//b
    G=(P@P.T)*(Y@Y.T)[ids[:,None],ids]
    B=(P@Y.T)[:,ids]
    G+=B*B.T
    del B
    # Offset columns have zero direct H2 derivative.
    J=np.vstack([P,Xf])
    J-=(J@pack(V).T)@Q
    A=J@J.T
    A[:len(P),:len(P)]+=2*penalty*G
    A.flat[::len(A)+1]+=5.e-6
    step=np.linalg.solve(A,-J@R)
    off=W+step[len(P):].reshape(W.shape)
    # Account for the exact cross term of the two simultaneous updates.
    v/=rowdot(v,off)[:,None]
    new=w+step[:len(P)].reshape(r,b,1)*v[:,None,:]
    return new,off
def coupled(a,ed,w,W):
    a0=a.copy()
    _,P=makeP(a,ed)
    path=[]
    for penalty in (10.,1.,.1):
        X=xof(P,w)
        M=h1-56.5*S+beta*np.eye(76)-unpack(W.ravel()@X.reshape(-1,len(pair)))
        a=one_sweep(a,ed,M)
        w,W=joint_step(a,ed,w,W,P,penalty)
        res=metrics(a,ed,w,W)
        path.append(dict(penalty=penalty,one_body_updates=int(np.sum(a[:76]!=a0[:76])),
            metrics=res,sha256=digest_arrays(a,ed,w,W+w.sum(axis=1))))
        if res['ok']:break
    log('coupled',[(p['metrics']['e1_mHa'],p['metrics']['e2_mHa']) for p in path])
    return path

from collections import Counter
class Gates:
    """Stream real gates, no file. Independent truth columns for all address
    minterms and independent formal input z bits. No data-dependent nonlinear
    control touches a z bit. Consecutive HMR/CZ_IF pairs must cancel exactly."""
    def __init__(self,J):
        self.open=11+7*J
        self.n=self.open
        self.full=(1<<2048)-1
        self.bits=[int.from_bytes(np.packbits((np.arange(2048)>>t)&1,bitorder='little'),'little') for t in range(11)]
        self.before=self.bits[:]
        self.bits+=[1<<(2048+t) for t in range(7*J)]+[0]*(128-self.open)
        self.free=list(range(127,self.open-1,-1))
        self.stats=Counter()
        self.trace=bytearray()
        self.pending=None
    def alloc(self):
        k=self.free.pop()
        assert self.bits[k]==0
        self.n=max(self.n,k+1)
        return k
    def gate(self,op,a,b=0,c=0):
        self.stats[op]+=1
        self.trace.extend(bytes((('X','CX','CCX','HMR','CZ_IF').index(op),a,b,c)))
        z=self.bits
        if op=='CZ_IF':
            # Classical bit 0 is consumed immediately before it is reused.
            assert self.pending is not None and (z[a]&z[b])==self.pending and c==0
            self.pending=None
            return
        assert self.pending is None
        if op=='CX':
            assert a!=b
            z[b]^=z[a]
        elif op=='CCX':
            assert a!=b and b!=c and a!=c and (z[a]|z[b])<=self.full
            z[c]^=z[a]&z[b]
        elif op=='X':
            z[a]^=self.full
        elif op=='HMR':
            assert z[a]<=self.full and b==0
            self.pending=z[a]
            z[a]=0
        else: raise AssertionError(op)
    def mul(self,a,b):
        q=self.alloc()
        self.gate('CCX',a,b,q)
        return q
    def erase(self,q,a,b):
        self.gate('HMR',q)
        self.gate('CZ_IF',a,b)
        self.free.append(q)
    def check(self,table):
        assert self.pending is None and not any(self.bits[self.open:])
        assert self.bits[:11]==self.before and len(self.free)==128-self.open
        assert self.n<=128 and self.stats['Z_POW']==0
        assert self.stats['HMR']==self.stats['CZ_IF']
        truth=[]
        for t in range(self.open-11):
            v=self.bits[11+t]
            assert v>>2048 == 1<<t
            truth.append(np.unpackbits(np.frombuffer((v&self.full).to_bytes(256,'little'),np.uint8),bitorder='little'))
        B=np.array(truth).T[:len(table)].reshape(len(table),-1,7)@(1<<np.arange(7))
        assert np.array_equal(B,table)
        return B,dict(q=self.n,**self.stats,sha256=hashlib.sha256(self.trace).hexdigest())
def mobius(A):
    a=A.copy()
    for col in range((len(A)-1).bit_length()):
        k=np.arange(len(A))
        m=k[(k>>col)&1==1]
        a[m]^=a[m^(1<<col)]
    return a
def linear(g,m,v):
    while m:
        lo=m&-m
        t=lo.bit_length()-1
        g.gate('X',11+t) if v is None else g.gate('CX',v,11+t)
        m-=lo
def multiply(g,l,high,mask):
    # XOR a product to every selected target using an arbitrary (dirty)
    # output pivot, with parity computed in place on a high control.
    h=high[0]
    t=(mask&-mask).bit_length()-1
    rest=mask^(1<<t)
    for x in high[1:]:g.gate('CX',x,h)
    linear(g,rest,11+t)
    g.gate('CCX',l,h,11+t)
    linear(g,rest,11+t)
    for x in high[1:]:g.gate('CX',x,h)
def rank_products(g,l,items):
    # Gaussian elimination with CNOT-only basis changes.
    basis={}
    for m,h in items:
        while m:
            p=m.bit_length()
            if p not in basis:
                basis[p]=(m,[h])
                break
            v,rows=basis[p]
            rows.append(h)
            m^=v
    for v,rows in basis.values():
        multiply(g,l,rows,v)
def apply_dense(g,D,M):
    A,J=D.shape
    L=M.bit_length()-1
    H=(A+M-1)//M
    assert 3<=J<=10 and np.max(D)<128
    # Polynomial coefficients represented by masks in the physical outputs.
    masks=[sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in D]
    f=np.array(masks+[0]*(H*M-A),dtype=object).reshape(H,M)
    coeff=mobius(mobius(f.T).T)
    # One last address with low bits zero: only its constant term is needed.
    assert A%M==1
    coeff[-1,1:]=0
    cut=(11-L+1)//2
    lowmask=(1<<cut)-1
    ctrl={1<<t:L+t for t in range(11-L)}
    parents={}
    core=[]
    moving=[]
    for h in range(1,H):
        if h in ctrl: continue
        a=h&lowmask
        if a==0 or a==h:
            a=h&-h
            core.append(h)
        else:moving.append(h)
        parents[h]=(a,h^a)
    def build(h):
        x,y=parents[h]
        ctrl[h]=g.mul(ctrl[x],ctrl[y])
    def erase(h):
        x,y=parents[h]
        g.erase(ctrl.pop(h),ctrl[x],ctrl[y])
    for h in core:build(h)
    linear(g,coeff[0,0],None)
    for h,q in ctrl.items():linear(g,coeff[h,0],q)
    last=H-1
    if last in moving:
        moving.remove(last)
        build(last)
        linear(g,coeff[last,0],ctrl[last])
        erase(last)
    # All cross-half products have their two operands resident. Stream
    # contiguous groups; the 1st group also includes the core coefficients.
    room=len(g.free)-(L-1)
    assert room>0
    sizes=[]
    for head in range(0,len(moving),room):
        now=moving[head:head+room]
        for h in now:
            build(h)
            linear(g,coeff[h,0],ctrl[h])
        use=list(ctrl) if head==0 else now
        sizes.append(len(use))
        def walk(idx,q,t0):
            if not head:linear(g,coeff[0,idx],q)
            rank_products(g,q,((coeff[h,idx],ctrl[h]) for h in use))
            for t in range(t0,L):
                child=g.mul(q,t)
                walk(idx|(1<<t),child,t+1)
                g.erase(child,q,t)
        for t in range(L):walk(1<<t,t,t+1)
        for h in reversed(now):erase(h)
    for h in reversed(core):erase(h)
    return sizes

def project32(g,D,L,tail=False):
    # Independent lossy control, not an assumed historical code. M=32;
    # rank-one high x low rectangles, L per 6-bit word. Free pure-high
    # and pure-low terms. Greedy residual fit, weighted toward MSBs.
    if tail:
        full=D
        D=D[:,:3]
    A,J=D.shape
    assert A==1473 and D.max()<=63
    B=((D[:,:,None]>>np.arange(6))&1).reshape(A,-1).astype(np.int16)
    H=47
    m=np.arange(H*32).reshape(H,32)<A
    Z=np.zeros((6*J,H,32),np.int16)
    Z[:,m]=B.T
    high=(2*Z.sum(axis=2)>m.sum(1)).astype(np.int16)
    low=(2*((Z^high[:,:,None])*m).sum(1)>m.sum(0)).astype(np.int16)
    approx=high[:,:,None]^low[:,None,:]
    regs=[]
    def basis(n,off):
        ct={1<<t:off+t for t in range((n-1).bit_length())}
        for h in range(1,n):
            if h in ct:continue
            u=h&-h
            ct[h]=g.mul(ct[u],ct[h^u])
            regs.append((ct[h],ct[u],ct[h^u]))
        return ct
    ch=basis(H,5)
    cl=basis(32,0)
    for t in range(6*J):
        dest=11+7*(t//6)+t%6
        for feat,ct in ((high[t],ch),(low[t],cl)):
            for idx in np.flatnonzero(mobius(feat)):
                if idx:g.gate('CX',ct[idx],dest)
                else:g.gate('X',dest)
    for lane in range(J):
        sl=slice(6*lane,6*lane+6)
        for rep in range(L):
            v=(2*(Z[sl]^approx[sl])-1)*m
            # 32 starting seeds per bit, all singleton low levels.
            r=v>0
            for _ in range(2):
                c=tr(v)@r>0
                scores=v@c
                r=scores>0
            vals=(r*scores).sum(1)*(1<<np.arange(6))[:,None]
            t,l=np.unravel_index(vals.argmax(),vals.shape)
            if not vals[t,l]:break
            x,y=r[t,:,l],c[t,:,l]
            approx[6*lane+t]^=x[:,None]&y[None,:]
            dst=11+lane*7+int(t)
            qh,ql=mobius(x.astype(int)),mobius(y.astype(int))
            hq=[ch[k] for k in np.flatnonzero(qh) if k]
            lq=[cl[k] for k in np.flatnonzero(ql) if k]
            if qh[0] and ql[0]:g.gate('X',dst)
            if qh[0]:
                for z in lq:g.gate('CX',z,dst)
            if ql[0]:
                for z in hq:g.gate('CX',z,dst)
            if lq and hq:
                for z in lq[1:]:g.gate('CX',z,lq[0])
                multiply(g,lq[0],hq,1<<(dst-11))
                for z in lq[1:]:g.gate('CX',z,lq[0])
    result=approx[:,m].T.reshape(A,J,6)@(1<<np.arange(6))
    if tail:
        assert full.shape==(1473,4)
        # Reuse the M=32 high monomials as the even M=16 high columns.
        # Release only the low pool; build odd high columns by a single
        # product with selection bit 4. Clear the last lane exactly.
        while len(regs)>40:g.erase(*regs.pop())
        c16={2*h:q for h,q in ch.items()}
        c16[1]=4
        for h in range(1,46):
            c16[2*h+1]=g.mul(ch[h],4)
            regs.append((c16[2*h+1],ch[h],4))
        v=np.zeros((93,16),np.int64)
        v.ravel()[:1473]=full[:,3]<<21
        coeff=mobius(mobius(v.T).T)
        coeff[-1,1:]=0
        linear(g,int(coeff[0,0]),None)
        for h,q in c16.items():linear(g,int(coeff[h,0]),q)
        def walk(idx,q,t0):
            linear(g,int(coeff[0,idx]),q)
            rank_products(g,q,((int(coeff[h,idx]),s) for h,s in c16.items()))
            for t in range(t0,4):
                child=g.mul(q,t)
                walk(idx|(1<<t),child,t+1)
                g.erase(child,q,t)
        for t in range(4):walk(1<<t,t,t+1)
        result=np.column_stack([result,full[:,3]])
    for q,x,y in reversed(regs):g.erase(q,x,y)
    return result

def meta(w):
    r,b,c=w.shape
    model=SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    a=model.outer_state_prep_qubit_cost()
    z=model.inner_state_prep_qubit_cost()
    return dict(shape=list(w.shape),prep_outer=model.outer_state_prep(),prep_inner=model.inner_state_prep(),
        rot=model.givens_rotations(),T=model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations(),
        persistent=a['persistent']+z['persistent'],temporary=max(a['temporary'],z['temporary']),
        k2=model.find_qroam_size_to_minimize_global_temp_ancilla(18))
def batch(a,J):
    return np.pad(a,((0,0),(0,(-75)%J))).reshape(len(a),-1,J).transpose(1,0,2)
def family(a,J,model,eff,M=16,flimit=0):
    blocks=batch(a,J)
    gate_log=[]
    z=np.zeros_like(blocks[0])
    actual=[]
    trans=[]
    anchor=(20+J-1)//J
    for k,b in enumerate(blocks):
        D=z^b
        g=Gates(J)
        follower=k>=anchor and (k+1)*J<=75
        tail=J==4 and k==len(blocks)-1
        if flimit and (follower or tail):
            D=project32(g,D,flimit,tail)
            detail={'L32':flimit,'exact_clear_lane':tail}
        else:
            group=M if follower else 16
            detail={'M':group,'hi_groups':apply_dense(g,D,group)}
        y,info=g.check(D)
        z=z^y
        actual.append(z)
        trans.append(y)
        gate_log.append(dict(info,**detail))
    outtable=np.stack(actual,axis=1).reshape(len(a),-1)
    assert not outtable[:,75:].any()
    if not flimit:assert np.array_equal(a,outtable[:,:75])
    for k in range(len(blocks)-1,-1,-1):
        z^=trans[k]
        assert np.array_equal(z,actual[k-1]) if k else not np.any(z)
    t=sum(c['CCX'] for c in gate_log)
    peak_q=max(c['q'] for c in gate_log)
    q=model['persistent']+7*J+max(model['temporary'],peak_q-11-7*J)
    return dict(J=J,K=len(blocks),scratch=117-7*J,padding=J*len(blocks)-75,Q=q,peak_loader=peak_q,
        ccx=t,HMR=sum(c['HMR'] for c in gate_log),Z_POW=0,cap243730000=math.floor((243730000/(q*eff)-model['T'])/2),
        at_reference_lambda=eff*(2*t+model['T'])*q,gates=gate_log),outtable[:,:75]

import traceback
def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def digest_arrays(*xs):
    hasher=hashlib.sha256()
    for x in xs:hasher.update(np.ascontiguousarray(x).tobytes())
    return hasher.hexdigest()
def default(obj):
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj))
def save():
    rec.update(peak_RSS_bytes=int(peak()),elapsed_s=round(time.perf_counter()-start,3))
    (out/'receipt.json').write_text(json.dumps(rec,indent=2,default=default,allow_nan=False),encoding='utf8')
def hardware(k):
    a,e,w,W=raw(k)
    b,diff=gauges(a,e)
    md=meta(w)
    ref=rec['originals'][k]
    eff=ref['eff']
    meas=metrics(b,e,w,W)
    assert abs(meas['e2_mHa']-ref['e2_mHa'])<1e-8
    rr=dict(angle_6bit_sha256=digest_arrays(b),gauge_max_vector_error=diff,
            gauge_metrics=meas,model=md,runs={})
    rec['hardware'][k]=rr
    for J in (4,5,3,7,8,9,10):
        configs=[('exact6',b,16,0)]
        if J in (4,5):
            configs+=[('original7',a,16,0),('exact32',b,32,0),
                      ('rank32_12',b,32,12),('rank32_7',b,32,7)]
        for kind,src,M,L in configs:
            record,loaded=family(src,J,md,eff,M,L)
            assert not L or np.max(loaded)<64
            if L:
                record['frozen_metrics']=metrics(loaded,e,w,W)
                record['changed_words']=int(np.sum(loaded!=b))
            rr['runs'][f'{J}_{kind}']=record
            log('hardware',k,J,kind,record['ccx'],record['Q'],record['peak_loader'],
                round(record['at_reference_lambda']/1e6,3),round(record.get('frozen_metrics',meas)['e2_mHa'],4))
        save()
def cure(k,cycles):
    a,e,w,W,path=trial(k,cycles,n=800)
    val=metrics(a,e,w,W)
    a0,e0,w0,W0=raw(k)
    rec['polish'][k]=dict(rounds=path,final=val,diff_words=int(np.sum(a!=a0)),
        digest=digest_arrays(a,e,w,W+w.sum(axis=1)),meta=meta(w),
        saved_mHa2=rec['originals'][k]['e2_mHa']**2-val['e2_mHa']**2)
    if k=='89':rec['polish'][k]['coupled']=coupled(a,e,w,W)
def part(key,func):
    try:
        log('begin',key)
        func()
        log('end',key,peak())
    except Exception:
        rec['errors'][key]=traceback.format_exc()
        traceback.print_exc()
    save()
def tree_suite():
    rec['tree']['78']=tree_tests('78',['base','reordered','oneTriple','fourTriples','Huffman','star12','comb'],2)
    save()
    rec['tree']['89']=tree_tests('89',['base','reordered','oneTriple'],2)
def main():
    global rec
    sources={**files,'schema':base/'DISCOVERY_ARCHIVE/SCHEMA.json','brief':base/'council_02/BRIEF.md',
        'failures':base/'CONDITIONAL_FAILURES.json','verify':ver/'verify.py',
        **{s:ver/'scoreinfra'/f'{s}.py' for s in ('circuits','dfthc_math','costs_prepare')}}
    rec=dict(status='VERIFIED_LOCAL_ONLY',python=sys.version, numpy=np.__version__,
        source_sha256={k:digest(f) for k,f in sources.items()},check_sha256=digest(out/'check.py'),
        evidence='Packed float64 and gate-level symbolic simulation. No certification or kickmix sampling.',
        originals={},hardware={},polish={},tree={},errors={})
    with np.load(files['ref']) as ref:
        rec['fcidump_sha256_in_cache']=str(ref['fcidump_sha256'])
        assert np.allclose(pair,np.where(i==j,1,np.sqrt(2)))
        rec['cache_shift_max_abs']=float(np.max(np.abs(S-dm.symmetric_from_lower(ref['Hsym_lower'],76))))
    for k in ('90','89','78'):
        rec['originals'][k]=metrics(*raw(k))
        log(k,rec['originals'][k])
    save()
    part('cure90',lambda:cure('90',4))
    part('hardware89',lambda:hardware('89'))
    part('trees',tree_suite)
    part('hardware78',lambda:hardware('78'))
    part('cure89',lambda:cure('89',2))
    save()
    assert not rec['errors'],rec['errors']
    log('done',peak())
if __name__=='__main__':main()
