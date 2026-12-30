# SPDX-License-Identifier: Apache-2.0
"""Matched controls. Existing permutation, tree and U,W are copied from the joint arm.
Only the decision between independent terminal-first and simultaneous masks changes.
"""
from working_set import limit_rss,peak_rss
limit_rss(1040)
from codes92 import *
from receipt92 import savejson,digest,cpu_info
import sys,time
def fixed_local(src,h,info):
    y=np.ascontiguousarray(bank.signed(src),'f8')
    n=len(src)
    p=np.asarray(info['masks'],'i4')
    lib=ct.CDLL(str(HERE/'local92.dll'))
    order=np.arange(n,dtype='i4')
    def one(cost):
        delta=np.zeros((n,5),dtype='i4')
        for step in range(10):lib.optimize(n,1,ptr(cost),ptr(order),ptr(p),ptr(delta),step)
        return delta
    tail=np.empty((n,5,64),'f4')
    a1,a2=np.ascontiguousarray(y[:,1:]),np.ascontiguousarray(h[:,1:])
    lib.make_cost(n,1,ptr(a1),ptr(a2),ptr(tail))
    d14=one(tail)
    ij=np.arange(64,dtype=np.int32)
    prices=np.empty_like(tail)
    for i in range(0,n,48):
        sl=slice(i,i+48)
        x=bank.signed(ij)
        right=h[sl,1,:,None]*(x-y[sl,1,:,None])**2+h[sl,2,:,None]*(bank.signed(d14[sl,:,None]^ij)-y[sl,2,:,None])**2
        left=h[sl,0,:,None]*(x-y[sl,0,:,None])**2
        prices[sl]=(right[:,:,None,:]+left[:,:,ij[:,None]^ij]).min(-1)
    d13=one(prices)
    delta=np.stack([d13,np.zeros_like(d13),d14],1)
    winner=(h[...,None]*(bank.signed(delta[...,None]^ij)-y[...,None])**2).sum(1).argmin(-1)
    return bank.physical(delta^winner[:,None,:],src),d14
def fixed_product(src,h,info,plant):
    P=np.asarray(info['P'],'u1')
    n=len(src)
    t=project85(src[:,1:],h[:,1:],P,plant)
    d14=(t[:,0]^t[:,1])&63
    off=np.zeros_like(src)
    off[:,2]=d14
    f=np.ascontiguousarray(bank.features(12)@(1<<np.arange(12)),'u2')
    pp=np.ascontiguousarray(P@(1<<np.arange(30)),'u4')
    y=np.ascontiguousarray(bank.signed(src),'f8')
    out=np.empty_like(off)
    bill=np.empty((n+15)//16)
    lib=ct.CDLL(str(HERE/'sequential92.dll'))
    assert lib.project85(n,3,len(P),12,2 if plant else 0,ptr(f),ptr(pp),ptr(h),ptr(y),ptr(off),6,85,ptr(out),ptr(bill))==0
    assert abs(bill.sum()-(h*(bank.signed(out)-y)**2).sum())<1.e-10
    result=bank.physical(out,src)
    om.validate_chain(result,P,12)
    return result,d14
def prepare_seq(name):
    t0=time.monotonic()
    base=HERE/'prep'/name
    m=json.loads((base/'meta.json').read_text())
    assert m['depth']==2 and m['seed_sha256']==digest(base/'seed.npz')
    z=dict(np.load(base/'seed.npz'))
    n=len(z['q'])
    q=z['baseq'].copy()
    src=np.ascontiguousarray(q[:,-15:].reshape(n,3,5))
    h=np.ascontiguousarray(z['H'][:,-15:].reshape(n,3,5))
    if m['kind']=='local':ans,d=fixed_local(src,h,m['code'])
    else:ans,d=fixed_product(src,h,m['code'],m['kind']=='plant')
    assert np.array_equal((ans[:,1]^ans[:,2])&63,d)
    q[:,-15:]=ans.reshape(n,-1)
    z['q']=q
    m['name']=name+'_seq'
    dst=HERE/'prep'/m['name']
    dst.mkdir()
    np.savez(dst/'seed.npz',**z)
    m.update(paired_with=name,shared_input=m['seed_sha256'],seed_sha256=digest(dst/'seed.npz'),
             frozen_d14_sha256=hashlib.sha256(d.astype('u1').tobytes()).hexdigest(),
             initial_proof=prove(q,m,dst),wall_s=time.monotonic()-t0,process=cpu_info(),
             diff_proxy_mHa=1000*np.sqrt((h*(bank.signed(ans)-bank.signed(src))**2).sum()))
    savejson(dst/'meta.json',m)
    print(m['name'],m['diff_proxy_mHa'],[p['ccx'] for p in m['initial_proof']],m['wall_s'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:prepare_seq(name)
