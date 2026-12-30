# SPDX-License-Identifier: Apache-2.0
"""Pin every numerical input and regenerate continuous metrics from solver states."""
from evaluate95 import *
from physics import gauge,proj,splitmass,angles
import gc,shutil
S=HERE.parent
d101=S/'chem_astra_gpu101_r10_r9_shape_cliff_sub250m'
d98=S/'chem_astra_gpu98_227k_sub256m_and_r9_gamma0'
d91=S/'chem_astra_gpu91_nonthrash_shape_cliff_scout'
sources={
 'r9':(d101,'depth9/k212','d85ed372825071a1aa604709436d24c124e611a0f348fd6469f55c0a89b4a270',12.759002),
 'k227':(d98,'depth/k227','56e9ad9c70c07a7ada9a06c928d882d2e5ca65394975f9431f8c9a97c8a50823',10.797548),
 'r11':(d98,'depth/k227reset','ae12b17362dd876398eaaada03b56ceff9950f3b34677f02883c33110d3adb6c',10.801769),
 'b95':(d91,'15_95_29/s30000','b8778722eb1c8dcf07cdda78863ce687cdf844661cee82257a37f1a09fa0e751',14.739914),
 'old9':(d98,'depth9/k137','c83435f23a0f2e16ce5e11d71b9d1c79b2606736e900b066fd0569e5710eab28',12.961048)}
extra={'refined.npy':(d101,'T212_refined/edges.npy','f9757d2790b5e1605a65da258dbb469920038070710687f8f991d45e11e043a4'),
 'shl9.npz':(d98,'R9SHL320/grid.npz','f1e85a2b7dd843fe31866328e135981f99915d28e6990889b00140453e9ce7ec'),
 'shl11.npz':(d98,'endgame/joint0_1.npz','cc2b3222cff149f381699ee5c2395b902ff137e365c7cb2e22d5b5dae7ad8fbf')}
def verify(d,path,pin=None):
    f=d/'runs'/path
    h=digest(f)
    if pin: assert h==pin,(path,h)
    assert h+'  runs/'+path in (d/'SHA256SUMS.txt').read_text().splitlines(),path
    return f
def snapeval(raw,v,q,w,e,o=None,one=None):
    u=decode(q,e)
    y=tensor(u,w,np.arange(len(q)).reshape(w.shape[:2]))
    if o is None: o=raw.offsets(y,w)[0]
    if one is None: one=np.linalg.eigh(raw.base-unpack(o.ravel()@y))[1].T
    return dm.evaluate_dfthc_vectors(np.vstack((one,u)),w,o,raw.S,raw.beta,v,energy_upper=ref.UPPER_ENERGY)
def main():
    checkenv()
    dst=HERE/'inputs'
    dst.mkdir(exist_ok=True)
    records={}
    for name,(d,p,h,x) in sources.items():
        path=verify(d,p+'/state.json',h).parent
        m=json.loads(verify(d,p+'/cpu.json').read_text())
        assert m['state_sha256']==h and abs(m['e_c_mHa']-x)<0.000001
        z=states.read(path)
        for k in z: verify(d,p+'/'+k+'.npy')
        out=dst/name
        out.mkdir(exist_ok=True)
        for k in [*(a+'.npy' for a in z),'state.json']:shutil.copyfile(path/k,out/k)
        states.read(out)
        rec=dict(folder=name,state_sha256=h,source=str(path),steps=m['steps'],delta=0,shape=m['shape'],gamma=0.,beta=1e-5,expected_mHa=m['e_c_mHa'])
        savejson(out/'run.json',rec)
        records[name]=rec
        print('PIN',name,h,flush=True)
    for name,(d,p,h) in extra.items():
        path=verify(d,p,h);shutil.copyfile(path,dst/name)
        assert digest(dst/name)==h
        records[name]=dict(source=str(path),sha256=h)
    # The first parse creates the local cache only. Always reparse the reference for receipts.
    raw=Raw();raw.dual()
    v=ref.load_reference(ref.check_fcidump())
    print('raw parsed',peak_rss()/2**20,flush=True)
    for name in sources:
        out=dst/name
        evaluate(out,raw,v)
        c=json.loads((out/'cpu.json').read_text())
        assert abs(c['e_c_mHa']-c['expected_mHa'])<1e-7
        records[name]['official']=c['official']
        gc.collect()
    g=np.load(dst/'shl9.npz')
    q,w,e=g['q'],g['w'],g['e']
    q2,sg=gauge(q,e)
    assert np.max(abs(decode(q,e)*sg[:,None]-decode(q2,e)))<1e-12
    a=snapeval(raw,v,q2,w,e)
    assert abs(a['error_2']*1000-22.27356649388298)<1e-7
    records['shl9.npz']['official']=a
    print('SHL320',a,flush=True)
    b=table(dst/'shl11.npz',(v,raw.fixed))
    assert abs(b['official']['error_2']*1000-17.420036102453747)<1e-7
    records['shl11.npz']['official']=b['official']
    print('SHL1280',b['official'],flush=True)
    savejson(HERE/'pins.json',dict(inputs=records,raw=PINS,reference_reparsed=True,cache=digest(HERE/'fci_cache/receipt.json'),process=cpu_info()))
if __name__=='__main__': main()

