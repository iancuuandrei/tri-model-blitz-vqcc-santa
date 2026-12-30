# SPDX-License-Identifier: Apache-2.0
"""Negative control. Snap the unchanged two-body directions to the SAME
chart as the 70-relation one-body pass and score the entire physical table.
No global LM, new weights or offset optimization after the two-body snap.
"""
from limits import cpu
cpu()
from chains import carrier_code,stiffness,SPDX
from fixtures import *
from shared_residue import validate,check,chart,fit
import json

def joint(name,bits):
    with np.load(f'one_{name}_{bits}_70.npz') as f:
        one,e,lev,o=(f[k] for k in ('words','edges','levels','native_offset'))
    u,w,orig,q,args,ec=load(name)
    h,S,beta,ne,_,X=args
    del args,X
    rows=u.reshape(-1,76)
    carriers=carrier_code(len(rows)+76)
    s=stiffness(u,w,e)
    x,_,mid=chart(rows,e,carriers[76:],bits)
    two,res,loss=fit(x,s,mid,lev,bits)
    words=np.vstack((one,two)).astype(np.uint8)
    audit=check(words,lev,carriers,bits)
    dest=f'joint_{name}_{bits}_70.npz'
    np.savez(dest,license=SPDX,angle_words=words,tree_edges=e,levels=lev,
             brot=bits,H2_I=o+w.sum(1),W=w,carrier=carriers)
    ref=dict(electrons=ne,ecore=ec,oei=np.load(CACHE/'oei.npy'),tei=np.load(CACHE/'tei.npy',mmap_mode='r'))
    result=dm.evaluate_dfthc_angle_words(words,w,o,S,beta,ref,brot=bits,tree_edges=e,energy_upper=UPPER)
    print(dest,result,peak(),flush=True)
    return dict(**result,**audit,peak_bytes=peak(),sha256=digest(dest))

if __name__=='__main__':
    data={'license':SPDX}
    for name in FILES:
        for bits in (7,8):
            data[f'{name}_{bits}']=joint(name,bits)
            Path('joint.json').write_text(json.dumps(data,indent=2))
