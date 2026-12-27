# SPDX-License-Identifier: Apache-2.0
"""Exact offset-preserving step to remove two-body rounding error."""
from metrics import *
from promote import compensate
def tangent(path,bits,out,steps=12):
    file=dict(np.load(path+'.npz'));w=file['W'].copy();orig=w.copy()
    o=file['H2_I']-w.sum(1)
    v,u=unpack_words(file,bits)
    f=np.load('reference.npz');G=f['v'];r,b,c=w.shape
    z=basis(u);op=o/np.linalg.norm(o,axis=1,keepdims=True)
    for k in range(steps):
        y=(w.transpose(0,2,1)@z).reshape(r*c,-1)
        res=y.T@y-G;e=np.linalg.norm(res)
        rep=cost(f['a'],y,w,o,float(f['g0']),v)
        print(out,k,e,rep,flush=True)
        if e<.01993 and rep['lambda_eff']<47.49:break
        gy=y@res;dw=-z@gy.reshape(r,c,-1).transpose(0,2,1)
        dw-=(dw@op[...,None])@op[:,None,:]
        d=(dw.transpose(0,2,1)@z).reshape(y.shape)
        h=y@d.T
        norm2=2.*(np.sum((y@y.T)*(d@d.T))+np.sum(h*h.T))
        t=-2*np.sum(gy*d)/norm2
        w+=t*dw
        assert np.max(abs((w-orig)@o[...,None]))<1e-10
    save_table(out+'.npz',file['angle_words'],file['tree_edges'],w,o,bits)
if __name__=='__main__':tangent('r3b316c139_s3_b12_scaled',12,'tangent12')

