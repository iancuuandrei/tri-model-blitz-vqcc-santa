# SPDX-License-Identifier: Apache-2.0
"""Copy-sign invariance using the original official evaluator. Linearized angular sensitivity."""
from metrics import *
from topology import encode_on
def linearized(U,W,E):
    U=U/np.linalg.norm(U,axis=2,keepdims=True)
    Y=makeY(U,W).reshape(len(U),W.shape[-1],-1)
    a=W@Y
    # d/dtheta <a, pack(uu^T)> is the adjoint obtained by seeding 2*unpack(a)*u.
    g=2*(unpack(a)@U[...,None])[...,0]
    theta=encode_on(U,E)
    u=np.zeros_like(U)
    u[...,0]=1.
    mass=np.zeros_like(theta)
    cs=np.cos(theta);sn=np.sin(theta)
    for k,(p,r) in enumerate(E):
        mass[...,k]=u[...,p]
        u[...,r]=u[...,p]*sn[...,k]
        u[...,p]*=cs[...,k]
    assert np.max(abs(U-u))<1e-12
    dot=np.empty_like(theta)
    for k in range(n-2,-1,-1):
        p,r=E[k]
        dot[...,k]=mass[...,k]*(cs[...,k]*g[...,r]-sn[...,k]*g[...,p])
        g[...,p]=cs[...,k]*g[...,p]+sn[...,k]*g[...,r]
    mu=np.sum(a*a,axis=-1)
    jac2=4*mu[...,None]*(mass**2)+2*dot**2
    # Validate six independent angle derivatives using central differences.
    tests=[]
    rng=np.random.default_rng(591)
    for row in rng.choice(U.shape[0]*U.shape[1],6,replace=False):
        i0,j0=divmod(int(row),U.shape[1]);k=int(np.argmax(jac2[i0,j0]))
        h=1.e-6
        clean=theta[i0,j0]
        q=np.stack((clean.copy(),clean.copy()))
        q[:,k]+=np.array([h,-h])
        ux=math.reconstruct_u_vectors(q/np.pi,E)
        dp=np.diff(pack(ux[:,:,None]*ux[:,None,:]),axis=0)[0]/(2*h)
        av=a[i0,j0]
        check=2*((dp@dp)*(av@av)+(dp@av)**2)
        predicted=jac2[i0,j0,k]
        tests.append(float(abs(check/predicted-1.)))
    assert max(tests)<1.e-7
    return dict(angular_jacobian_frobenius=float(np.sqrt(jac2.sum())),first_order_uniform_noise_rms_mHa=float(1e3*np.pi/128*np.sqrt(jac2.sum()/3)),
        sum_mu=float(mu.sum()),max_relative_finite_difference_error=max(tests))
def main(tag):
    data=np.load(tag+'.npz',allow_pickle=False)
    W=data['W'];O=data['H2_I']-W.sum(1)
    E=data['tree_edges'];q=data['angle_words']
    fixed=ref.load_fixed_shifts()
    S=math.symmetric_from_lower(fixed['Hsym_lower'],n).astype(float)
    beta=float(fixed['H1_I'].item())-.5*np.trace(S)
    source=ref.load_reference(ref.check_fcidump())
    signs=np.where(W.sum(1)>=0,1.,-1.)
    checks=[]
    for label,sign in [('original',np.ones_like(signs)),('positive_trace',signs),('negative_trace',-signs)]:
        w=W*sign[:,None,:]
        r=math.evaluate_dfthc_angle_words(q,w,O*sign,S,beta,source,brot=7,tree_edges=E,energy_upper=ref.UPPER_ENERGY)
        if checks:
            for k in ('error_1','error_2','E_gap','lambda_eff','Lambda'):
                assert abs(r[k]-checks[0][k])<1e-10
        checks.append({**r,'sign':label,'negative_percent':float(100*np.mean(w<0.))})
        print(checks[-1],flush=True)
    f=np.load('long-continuous.npz')
    out=dict(sha256=sha(tag+'.npz'),math_sha256=sha(math.__file__),official_controls=checks,
        continuous=linearized(f['V'],f['W'],E),integer=linearized(data['U'],W,E))
    Path(tag+'-invariance.json').write_text(json.dumps(out,indent=2))
    print(out['continuous'],out['integer'],flush=True)
if __name__=='__main__':main(sys.argv[1])
