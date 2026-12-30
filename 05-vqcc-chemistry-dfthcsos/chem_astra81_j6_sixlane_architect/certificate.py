from design import *
from synth import plant
def stress(e):
    root_mask=certify(e)
    rng=np.random.default_rng(8149)
    q=np.stack([rng.permutation(np.arange(-32,32)) for _ in range(75)],1)
    q=np.vstack((q,np.repeat(np.array([-32,-31,-1,0,1,30,31])[:,None],75,1),
        np.where(np.eye(75),-32,0),np.where(np.eye(75),31,0))).astype('i8')%128
    signs=(np.arange(64)[:,None]>>np.arange(6))&1
    lp=ct.CDLL(str(HERE/'precision81.dll')).extra_precision
    lp.argtypes=[ct.c_int]+[ct.c_void_p]*5;lp.restype=ct.c_int
    top=np.zeros(2);maxerr=0.;n=len(q);leak=0;bad=0;maxnorm=0
    for start in range(0,64,8):
        g=np.repeat(signs[start:start+8],n,axis=0)
        x=np.tile(q,(8,1))
        actual=plant(x,e,g)
        expected=x^(g[:,np.arange(75)%6]<<6)
        assert np.array_equal(expected,actual)
        sign=1-2*((g@((root_mask>>np.arange(6))&1))&1)
        ar=[np.ascontiguousarray(t,dtype=d) for t,d in [(e,'<i8'),(x,'u1'),(actual,'u1'),(sign,'<i8')]]
        result=np.zeros(2);prec=lp(len(x),*[v.ctypes.data for v in ar],result.ctypes.data)
        top=np.maximum(top,result);assert prec>=64 and top.max()<1.e-15
        err=np.abs(decode(actual,e)-sign[:,None]*decode(x,e))
        maxerr=max(maxerr,float(err.max()))
        maxnorm=max(maxnorm,float(np.linalg.norm(err,axis=1).max()))
        leak+=np.count_nonzero((actual^x)&63)
        a=np.pad(x,((0,0),(0,3))).reshape(-1,13,6)
        b=np.pad(actual,((0,0),(0,3))).reshape(-1,13,6)
        bad+=np.count_nonzero((a[:,1:]^a[:,:-1]^b[:,1:]^b[:,:-1])&63)
        assert not np.any(b[:,-1,3:])
    assert not leak and not bad and maxerr<=1e-15,maxerr
    return dict(root_mask=root_mask,sign_assignments=64,values_per_edge=64,patterns_per_sign=n,
        slots_tested=64*n*75,safe_edges=75,safe_transitions=12,payload_changes=int(leak),transition_changes=int(bad),
        long_double_bits=prec,long_double_linf=top[0],long_double_l2=top[1],max_vec_err=maxerr,max_l2=maxnorm,metric='max absolute component, signed normalized vectors')
if __name__=='__main__':
    rows={}
    for c in ('R11B','B28'):
        for name in ('max_followers','min_q','stiff_prefix'):
            f=f'trees/{c}_tree_{name}_j6.npy'
            rows[f]=stress(np.load(f))
            print(f,rows[f],flush=True)
    save('receipts/certificate.json',dict(trees=rows,peak_rss=check()))

