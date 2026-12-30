# SPDX-License-Identifier: Apache-2.0
"""Adjacent continuants, window extraction, and formal local rank witnesses."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import five as j
import hashlib
import json
from collections import Counter

np, mul, sq, I = j.np, j.mul, j.sq, j.I
xor = np.bitwise_xor.reduce
HERE = Path(__file__).resolve().parent
TRACK = "astra_continuant"
COHORTS = ("weighted", "historical", "directed")


class Meter:
    """Scalar variable-by-variable products per active lane. No charge for squares."""
    def __init__(self, lanes):
        self.lanes = lanes
        self.parts = Counter()
        self.invs = 0

    def times(self, name, x, y):
        p = mul(x, y)
        assert p.size % self.lanes == 0
        self.parts[name] += p.size // self.lanes
        return p

    def inv(self, x):
        assert x.size == self.lanes and x.all()
        self.invs += 1
        return I[x]


def bezout(A, B, t, n, meter):
    """K[i,j]=[x^i y^j](x B(x)A(y)+y B(y)A(x))/(x+y), i<=j."""
    u = 2*t-2+n
    K = np.empty((t,t+n-1,A.shape[-1]), np.int32)
    row = meter.times('bezout', A[0], B[:u])
    K[0] = row[:t+n-1]
    for i in range(1,t):
        # row starts at column i. Sweep the anti-diagonals only once.
        row = (row[2:] ^ meter.times('bezout', A[i], B[i:u-i])
               ^ meter.times('bezout', B[i-1], A[i+1:u-i+1]))
        K[i,i:] = row[:t+n-1-i]
        K[i,:i] = K[:i,i]
    return K


def last_column(K, meter):
    """Border the inverse. A Cholesky sweep on K would unroll old rows."""
    t = len(K)
    H = np.empty((t,t,K.shape[-1]), np.int32)
    H[0,0] = meter.inv(K[0,0])
    for i in range(1,t):
        b = K[:i,i]
        v = xor(meter.times('border_matvec',H[:i,:i],b[None]), axis=1)
        # Diagonal contraction b^T H b. Cross terms vanish in characteristic 2.
        a = np.arange(i)
        pivot = K[i,i] ^ xor(meter.times('border_norm',H[a,a],sq(b)), axis=0)
        inv = meter.inv(pivot)
        H[i,i] = inv
        H[:i,i] = meter.times('border_scale',inv,v)
        if i+1 < t:
            H[i,:i] = H[:i,i]
            a,b0 = np.tril_indices(i)
            H[a,b0] ^= meter.times('border_update',v[a],H[b0,i])
            H[b0,a] = H[a,b0]
    return H[:,-1]

def extract(A,B,inv_a,t,n):
    """Only live active words. No T/Y, D, E, earlier f or earlier rows."""
    W = Meter(A.shape[-1])
    K = bezout(A,B,t,n,W)
    v = last_column(K,W)
    d = j.blank(n,W.lanes)
    d[0] = 1
    d[1:] = xor(W.times('divisor', K[:,t:], v[:,None]), axis=0)
    # P=v[::-1]. U=[A P]_(t:2t+n). No E[t:2t] is needed.
    s = t+n
    U = j.blank(s,W.lanes)
    for i in range(t):
        U ^= W.times('wrap', A[i+1:i+1+s], v[i])
    # R=1/A=A R^2. The square is Frobenius, not a second variable input.
    R = j.blank(s,W.lanes)
    R[0] = inv_a
    for i in range(1,s):
        R[i] = xor(W.times('parity', A[i::-2], sq(R[:1+i//2])), axis=0)
    eta = j.blank(n,W.lanes)
    for i in range(n):
        eta[i] = xor(W.times('window', U[:t+i+1], R[t+i::-1]), axis=0)
    return eta,d,v,K,W


def action(A,d,inv_a,eta,X,back):
    """In either direction the first divisor coefficient d[0]=1 is known."""
    W = Meter(X.shape[-1])
    n = len(X)
    if back:
        out = X.copy()
        for i in range(n):
            if i:
                out[i] ^= xor(W.times('D_times',d[1:i+1],X[i-1::-1]), axis=0)
                out[i] ^= xor(W.times('A_solve',A[1:i+1],out[i-1::-1]), axis=0)
            out[i] = W.times('A_scale',inv_a,out[i])
        out ^= eta
    else:
        z = X ^ eta
        out = j.blank(n,W.lanes)
        for i in range(n):
            out[i] = xor(W.times('A_times',A[:i+1],z[i::-1]), axis=0)
            if i:
                out[i] ^= xor(W.times('D_solve',d[1:i+1],out[i-1::-1]), axis=0)
    assert sum(W.parts.values()) == n*n
    return dict(W.parts),out


def mm(A, B):
    """Small matrix products for a single formal witness, never a case axis."""
    assert A.ndim == B.ndim == 2 and A.shape[1] == B.shape[0]
    return xor(mul(A[:,:,None], B[None,:,:]), axis=1)


def echelon(A,stop=None):
    R = A.copy()
    rows,cols = A.shape
    piv = []
    for c in range(cols if stop is None else stop):
        i = len(piv)
        z = np.flatnonzero(R[i:,c])
        if not len(z):
            continue
        p = int(z[0])+i
        if p != i:
            R[[i,p]] = R[[p,i]]
        R[i,c:] = mul(I[R[i,c]],R[i,c:])
        v = R[:,c].copy()
        v[i] = 0
        R[:,c:] ^= mul(v[:,None],R[i,c:])
        piv.append(c)
        if i+1 == rows:
            break
    return R,piv


def eye(n):
    return np.eye(n,dtype=np.int32)


def kernel(A):
    V,p = echelon(A)
    f = np.setdiff1d(np.arange(A.shape[1]),p)
    T = eye(A.shape[1])[:,f]
    if p:
        T[p] = V[:len(p),f]
    assert not mm(A,T).any()
    return T


def inverse(A):
    n = len(A)
    R,p = echelon(np.hstack((A,eye(n))),n)
    assert len(p) == n
    Q = R[:,n:]
    j.eq(mm(A,Q),eye(n))
    return Q


def outer(x,y):
    return mul(x[:,None],y[None,:])


def tangent(A,B,K,N):
    """2-jet of D(0) on its normalized level. Only det K times A[0] matters."""
    t,m = len(K),len(A)
    diag = np.arange(t)
    Z = inverse(K[:,:t])
    j.eq(Z,Z.T)
    z = Z[diag,diag]
    # log derivative of a det(K), a=A[0]. K[i,i]=[AB]_(2i).
    G = np.zeros((t,N),np.int32)
    C = np.zeros((N,N),np.int32)
    for i in range(t):
        v = 2*i+1
        j.eq(np.asarray(K[i,i]),np.asarray(xor(mul(A[:v],B[:v][::-1]))))
        G[i,:v] = B[:v][::-1]
        G[i,m:m+v] = A[:v][::-1]
        inds = np.arange(v)
        C[inds,m+v-1-inds] ^= z[i]
    C ^= C.T.copy()
    g = np.zeros(N,np.int32)
    g[0] = I[A[0]]
    grad = g ^ mm(z[None,:],G)[0]
    C ^= outer(g,g) ^ outer(grad,grad) ^ mm(G.T,mm(sq(Z),G))
    j.eq(C,C.T)
    assert not np.diag(C).any() and grad[m+2*t-2]
    P = kernel(grad[None,:])
    assert P.shape == (N,N-1)
    return P, mm(P.T,mm(C,P)), grad, C


def linear_equations(A,B,t,n):
    """Alternative characterization X=w/A. First m coefficients by implicit solve."""
    m = 2*t+n
    R = np.zeros((m,m),np.int32)
    rows = ([(0,i) for i in range(t,m)] +
            [(m,i) for i in range(t-1,2*t-1)])
    for i,(start,index) in enumerate(rows):
        z = B if start else A
        R[i,:index+1] = z[:index+1][::-1]
    return R,rows


def jets(A,B,Z,t,n,back):
    """Implicit formal derivatives on raw inputs, before imposing D(0)=1."""
    m = len(A)
    N = 2*m-2+n
    h = 2*t
    U,rows = linear_equations(A,B,t,n)
    Q = inverse(U)
    a = I[A[0]]
    X = mul(a,Q[:,-1])
    J = np.zeros((m,N),np.int32)
    for i,(start,index) in enumerate(rows):
        J[i,start:start+index+1] = X[:index+1][::-1]
    J[-1,0] ^= sq(a)
    J = mm(Q,J)
    H = np.zeros((m,N,N),np.int32)
    for i,(start,index) in enumerate(rows):
        H[i,start:start+index+1] = J[:index+1][::-1]
    H ^= H.transpose(0,2,1).copy()
    # Contract Q one column at a time to keep the allocation bounded.
    S = np.zeros_like(H)
    for i in range(m):
        S ^= mul(Q[:,i,None,None],H[i])
    H = S
    G = np.zeros(n,np.int32)
    G1 = np.zeros((n,N),np.int32)
    G2 = np.zeros((n,N,N),np.int32)
    for i in range(n):
        q = h-1+i
        b = B[:q][::-1]
        G[i] = xor(mul(b,X[:q]))
        G1[i] = mm(b[None,:],J[:q])[0]
        G1[i,m:m+q] ^= X[:q][::-1]
        G2[i,m:m+q] = J[:q][::-1]
        G2[i] ^= G2[i].T.copy()
        G2[i] ^= xor(mul(b[:,None,None],H[:q]), axis=0)
    assert G[0] == a and G1[0,0] == sq(a) and not G1[0,1:].any() and not G2[0].any()
    Z1 = eye(N)[-n:]
    F = np.zeros(n,np.int32)
    F1 = np.zeros((n,N),np.int32)
    F2 = np.zeros((n,N,N),np.int32)
    for i in range(n):
        F[i],F1[i],F2[i] = X[h+i],J[h+i],H[h+i]
        for j0 in range(0 if back else 1,i+1):
            val,var = (Z[i-j0],Z1[i-j0]) if back else (F[i-j0],F1[i-j0])
            F[i] ^= mul(G[j0],val)
            F1[i] ^= mul(G1[j0],val) ^ mul(G[j0],var)
            F2[i] ^= (mul(G2[j0],val) ^ outer(G1[j0],var) ^ outer(var,G1[j0]))
            if not back:
                F2[i] ^= mul(G[j0],F2[i-j0])
        if not back:
            # F_i=A0*(T_i+eta_i+sum_{j>0} G_j F_{i-j}).
            F[i] = mul(A[0],F[i]^Z[i])
            F1[i] ^= Z1[i]
            F2[i] = mul(A[0],F2[i]) ^ outer(eye(N)[0],F1[i]) ^ outer(F1[i],eye(N)[0])
            F1[i] = mul(A[0],F1[i])
            F1[i,0] ^= mul(a,F[i])
    j.eq(F2,F2.transpose(0,2,1))
    assert not np.diagonal(F2,axis1=1,axis2=2).any()
    return F,F1,F2,X,G,H[h:]


def restrict_common(S,W,C):
    """If H_i x = lambda_i Cx for x in S, the same x survives each step."""
    dims = [S.shape[1]]
    while S.shape[1]:
        R = mm(C,S)
        left = kernel(R.T)
        H = [mm(h,S) for h in W]
        rules = np.vstack([mm(left.T,h) for h in H])
        cut = kernel(rules)
        if cut.shape[1] == S.shape[1]:
            break
        S = mm(S,cut)
        dims.append(S.shape[1])
    return S,dims


def restrict_commutators(S,W,C):
    """On the image of C, matrices representing H_i must commute up to defects."""
    R = mm(C,S)
    rows = echelon(R.T)[1]
    if not rows:
        return S
    D = R[rows,:]
    q = len(rows)
    free = np.setdiff1d(np.arange(S.shape[1]),echelon(D)[1])
    # In new coordinates (y,z), D=(I,0), H_i=(J_i,M_i).
    V = inverse(np.vstack((D,eye(S.shape[1])[free])))
    j.eq(mm(D,V),eye(S.shape[1])[:q])
    G = [mm(h[rows],mm(S,V)) for h in W]
    checks = []
    for i,X in enumerate(G):
        for Y in G[:i]:
            annihilator = kernel(np.hstack((X[:,q:],Y[:,q:])).T).T
            checks.append(mm(annihilator,mm(X[:,:q],Y)^mm(Y[:,:q],X)))
    P = kernel(np.vstack(checks))
    if P.shape[1] == S.shape[1]:
        return S
    return mm(S,mm(V,P))


def uniform_bound(W,C):
    """Uniform in all unknown normal derivatives, even over field extensions."""
    d = len(C)
    S,dims = restrict_common(eye(d),W,C)
    steps = []
    seeds = 0
    while S.shape[1]:
        old = S.shape[1]
        R = mm(C,S)
        if not R.any():
            break
        S = restrict_commutators(S,W,C)
        if S.shape[1] < old:
            steps.append(['commute',S.shape[1]])
        else:
            # One extra homogeneous condition can remove at most one dimension
            # from any true kernel. Seed a row in the span of C on survivors.
            rows = echelon(R.T)[1]
            a = np.arange(1,len(rows)+1,dtype=np.int32)[None,:]
            seed = mm(a,R[rows])
            assert seed.any()
            S = mm(S,kernel(seed))
            seeds += 1
            steps.append(['seed',S.shape[1]])
        S,more = restrict_common(S,W,C)
        if len(more)>1:
            steps.append(['propagate',more[1:]])
        assert S.shape[1]<old
    fixed = kernel(np.vstack([C,*W])).shape[1]
    assert S.shape[1] == fixed
    upper = seeds+fixed
    assert upper<=dims[-1]
    return dict(tangent_dimension=d, survivor_dimensions=dims, reductions=steps,
                fixed_kernel=fixed, auxiliary_conditions=seeds, kernel_ceiling=upper,
                joint_rank_floor=d-upper, M=(d-upper+1)//2)

def witness(k,index,A,B,T,Y,K,eta,d,v):
    """One regular aligned point suffices for a lower bound in the rational model."""
    t,n = k-18,len(Y)
    m = 2*t+n
    A,B = A[:m],B[:m-2]
    N = 2*m-2+n
    P,C,grad,C0 = tangent(A,B,K,N)
    jf,df,hf,X,G,bias = jets(A,B,T,t,n,False)
    jb,db,hb,Xb,Gb,_ = jets(A,B,Y,t,n,True)
    j.eq(jf,Y)
    j.eq(jb,T)
    j.eq(X,Xb)
    j.eq(G,Gb)
    j.eq(v,X[:t][::-1])
    j.eq(eta,X[2*t:])
    j.eq(d,j.prod(A[:n,None],G[:,None])[:n,0])
    # Composition of the two independently propagated directions, including
    # their full ambient second derivatives, must be the identity.
    U = eye(N)
    U[-n:] = df
    j.eq(mm(db,U),eye(N)[-n:])
    for i in range(n):
        j.eq(mm(U.T,mm(hb[i],U)),xor(mul(db[i,-n:,None,None],hf),axis=0))
    def restrict(W):
        return np.stack([mm(P.T,mm(h,P)) for h in W])
    def test(W):
        S = restrict(W)
        result = uniform_bound(S,C)
        result['ambient_rank'] = len(W[0])-kernel(np.vstack(W)).shape[1]
        result['tangent_stack_sha256'] = j.sha(S.astype('<u2'))
        return result
    out = dict(route_index=index, input_sha256=j.sha(np.concatenate((A,B,T,Y)).astype('<u2')),
               raw_variables=N, constraint_hessian_rank=len(C)-kernel(C).shape[1],
               normal_sha256=j.sha(np.vstack((grad,C0)).astype('<u2')),
               forward=test(hf),inverse=test(hb),prebias_only=test(bias),
               jacobian_and_hessian_composition_errors=0)
    print("VERIFIED jets",k,[(key,out[key]['M'],out[key]['kernel_ceiling'])
                              for key in ('forward','inverse','prebias_only')],flush=True)
    return out


def price(k,W,forward,inverse):
    t,n = k-18,j.WIDTH[k]
    s = t+n
    exact = dict(bezout=sum((1+(i>0))*(2*t-2+n-2*i) for i in range(t)),
                 border_matvec=sum(i*i for i in range(1,t)),
                 border_norm=t*(t-1)//2, border_scale=t*(t-1)//2,
                 border_update=sum(i*(i+1)//2 for i in range(1,t-1)),
                 divisor=t*(n-1),wrap=t*s,parity=sum(i//2+1 for i in range(1,s)),
                 window=sum(t+1+i for i in range(n)))
    assert dict(W.parts)==exact and W.invs==t
    assert sum(forward.values())==sum(inverse.values())==n*n
    # Flatten the output against distinct A_i B_j at the leading end of
    # each anti-diagonal, to certify the joint bilinear block dimension.
    m = 2*t+n
    tensor = []
    for i in range(t):
        for l in range(i,t+n-1):
            row = np.zeros((m,m-2),np.int32)
            for x in range(i+1):
                row[x,i+l-x] ^= 1
            for x in range(i):
                row[i+l-x,x] ^= 1
            tensor.append(row.ravel())
    rank = len(echelon(np.array(tensor))[1])
    assert rank == t*(t+1)//2+t*(n-1)
    return dict(preparation_M=exact, additional_scalar_inverses_per_direction=t,
                forward_M=forward,inverse_M=inverse,total_M_per_direction=sum(exact.values())+n*n,
                separate_bilinear_matrix_rank_floor=rank)


def main():
    route = j.rec5('route')['VERIFIED']
    assert j.sha(j.bank()) == route['hash']
    tables = {}
    witness_data = {}
    meters = {}
    hashes = {}
    for k in j.CUTS:
        tables[k] = dict(t=k-18,h=2*(k-18),n=j.WIDTH[k],active={c:0 for c in COHORTS},
                         disabled_nonzero_T=0, cases=0, disabled=0, errors=0)
        hashes[k] = {name:hashlib.sha256() for name in ('prefix_divisor_bias','forward','restored')}
    for pos,v0 in j.batches5():
        levels = v0['level']
        size = len(levels)
        for k in j.CUTS:
            t,n = k-18,j.WIDTH[k]
            h = 2*t
            sel = levels>=k
            nlive = int(sel.sum())
            data = tables[k]
            data['cases'] += size
            data['disabled'] += size-nlive
            for c in COHORTS:
                sl = j.COHORTS[c]
                ix = slice(max(0,sl.start-pos),max(0,sl.stop-pos))
                data['active'][c] += int(sel[ix].sum())
            original = v0['e'][h:h+n].copy()
            data['disabled_nonzero_T'] += int(np.any(original[:,~sel],axis=0).sum())
            target = original.copy()
            forward = original.copy()
            restored = original.copy()
            if nlive:
                u = j.subset(v0,sel)
                A,B,T,Y = j.site(u,k)
                j.eq(original[:,sel],T)
                # A,B,T, inverse A0 supplied only under the active selector.
                inv = I[A[0]]
                assert inv.all()
                eta,d,mu,K,W = extract(A[:h+n],B[:h+n-2],inv,t,n)
                f,U = action(A,d,inv,eta,T,False)
                b,V = action(A,d,inv,eta,Y,True)
                target[:,sel] = Y
                forward[:,sel] = U
                restored[:,sel] = V
                # All historical quantities below are independent checks only.
                j.eq(mu[::-1],u['e'][:t])
                j.eq(d,u['d'][:n])
                j.eq(Y,j.ag.solve(j.prod(A[:n],T^eta)[:n],d,n))
                j.eq(T,j.ag.solve(j.prod(d,Y)[:n],A[:n],n)^eta)
                if k not in meters:
                    meters[k] = price(k,W,f,b)
                assert meters[k]['preparation_M'] == dict(W.parts)
                assert meters[k]['additional_scalar_inverses_per_direction'] == W.invs
                if k not in witness_data and np.any(levels>=max(j.CUTS)):
                    q = int(np.flatnonzero(levels[sel]>=max(j.CUTS))[0])
                    idx = pos+int(np.flatnonzero(sel)[q])
                    e = u['e'][:h+n,q:q+1]
                    w = j.prod(A[:t,q:q+1],mu[::-1,q:q+1])[:t]
                    check = j.prod(A[:h+n,q:q+1],e)[:h+n] ^ j.sh(j.prod(d[:,q:q+1],Y[:,q:q+1])[:n],h)
                    j.eq(w,check[:t])
                    assert not check[t:].any()
                    witness_data[k] = witness(k,idx,A[:,q],B[:,q],T[:,q],Y[:,q],K[:,:,q],
                                              eta[:,q],d[:,q],mu[:,q])
                hashes[k]['prefix_divisor_bias'].update(j.canonical_bytes(np.vstack((mu[::-1],d,eta))))
            j.eq(forward,target)
            j.eq(restored,original)
            hashes[k]['forward'].update(j.canonical_bytes(forward))
            hashes[k]['restored'].update(j.canonical_bytes(restored))
    assert len({w['route_index'] for w in witness_data.values()})==1
    for k,x in tables.items():
        assert x['cases']==103078
        assert x['disabled']+sum(x['active'].values())==x['cases']
        assert all(x['active'][c]==route['counts'][c][str(k)] for c in COHORTS)
        x['sha256'] = {name:h.hexdigest() for name,h in hashes[k].items()}
        x['formal_witness'] = witness_data[k]
        x['word_program'] = meters[k]
    totals = {key:sum(w[key]['M'] for w in witness_data.values())
              for key in ('forward','inverse','prebias_only')}
    totals['unrestricted_extension_M_each'] = sum((x['raw_variables']+1)//2
                                                  for x in witness_data.values())
    assert all(x['raw_variables']==x['forward']['ambient_rank']==x['inverse']['ambient_rank']
               for x in witness_data.values())
    totals['sum_of_separate_matrix_dimensions'] = sum(x['separate_bilinear_matrix_rank_floor']
                                                        for x in meters.values())
    totals['implemented_M_each'] = sum(x['total_M_per_direction'] for x in meters.values())
    totals['extra_inverses_each'] = sum(x['additional_scalar_inverses_per_direction']
                                         for x in meters.values())
    scope = ('Unit cuts at 22,23,24,25,27,29,31,33. Active by level>=k. '
             'Only A,B,c/A[0] and the current T or Y supply the word action. '
             'Separate rational programs regular at the witness on the normalized unit branch. No shared nonlinear auxiliary state.')
    verified = dict(scope=scope, route_sha256=route['hash'], cases=103078,
                    active_case_site_pairs=sum(sum(x['active'].values()) for x in tables.values()),
                    cases_per_cohort={c:j.COHORTS[c].stop-j.COHORTS[c].start for c in COHORTS},
                    errors=0, by_site=tables, counts=totals,
                    formal_model=('Characteristic two rational identities on normalized regular rows. '
                                  'Free linear maps, Frobenius and scalar inversion. '
                                  'Sum M bounds only for separate invocations. Matrix rank is a separate model.'))
    missing = ['cross-cut reuse and changed row scheduling','non-unit or early exits and coherent controls',
               'in-place implementation, HMR signs, phase, scratch, cleanup, reciprocal lifetime and peak Q',
               'field-size-only shortcuts are outside the formal derivative bound']
    projected = dict(build=False,net_saving=None,new_score=None,gate_T=None,peak_Q=None,
                     tariff_T_per_M=42,base_T=67512,grant_T_both=21200,
                     k25_grant_T_each=1271,k25_capacity_M=1271//42,
                     room_T_both={str(g):j.room5(g) for g in (290,300)},
                     formal_floor_tariff_T_both=42*(totals['forward']+totals['inverse']),
                     unshared_prebias_floor_plus_triangles_T_both=7752+84*totals['prebias_only'],
                     normalized_extension_floor_T_both=84*totals['unrestricted_extension_M_each'],
                     matrix_only_tariff_T_both=84*totals['sum_of_separate_matrix_dimensions'],
                     explicit_word_tariff_T_both_excluding_inversions=84*totals['implemented_M_each'],
                     missing=missing)
    hand = dict(track=TRACK,scope=scope,verified=dict(cases=103078,errors=0,
                active_case_site_pairs=verified['active_case_site_pairs'],counts=totals,
                k25_M_each=meters[25]['total_M_per_direction'],
                k25_matrix_floor=meters[25]['separate_bilinear_matrix_rank_floor'],
                k25_formal_M=[witness_data[25][side]['M'] for side in ('forward','inverse')]),
                projected=projected,missing=missing,build=False,net_saving=None)
    def write(name,obj):
        (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+chr(10),
                               encoding='utf-8')
    write('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    write('handoff.json',hand)
    print('VERIFIED',hand['verified'],flush=True)
    print('PROJECTED',projected,flush=True)


if __name__ == '__main__':
    main()


