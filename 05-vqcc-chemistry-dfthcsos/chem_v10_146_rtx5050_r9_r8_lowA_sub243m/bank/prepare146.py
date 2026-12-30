# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss,peak_rss
limit_rss(200)
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from receipt92 import *
from orientation import frame,pure,planted_shift
db=HERE/'bases.json'
out=json.loads(db.read_text()) if db.exists() else {}
if sys.argv[1:] == ['cache']:
 raw=Raw()
 M=np.load(HERE.parent/'M.npy',mmap_mode='r')
 assert np.max(np.abs(raw.M-M))<1e-12
 print('cache OK',peak_rss())
else:
 for s in sys.argv[1:]:
    rec=json.loads((HERE.parent/'receipts'/(s+'_base.raw.json')).read_text())
    path=HERE.parent/rec['path']
    assert rec['chemistry_pass'] and digest(path)==rec['sha256']
    z=dict(np.load(path,allow_pickle=False));q=z['angle_words'];e=z['tree_edges']
    assert tuple(map(int,s.split('_')))==z['W'].shape
    new,d,sign=frame(q,e,planted_shift(len(q)));pure(new)
    old=decode(q,e);u=decode(new,e)
    err=float(np.abs(u-old*sign[:,None]).max())
    assert err<1e-12
    file=HERE/'bases'/(s+'_car5.npz')
    z.update(angle_words=new,U=u[76:].reshape(z['U'].shape))
    np.savez(file,**z)
    out[s]=dict(chosen=file.relative_to(HERE).as_posix(),shape=list(z['W'].shape),banks=(len(q)+15)//16,source_sha256=rec['sha256'],sha256=digest(file),signed_vector_error=err,peak=peak_rss())
    savejson(db,out)
    print(out[s],flush=True)
assert peak_rss()<240000000
