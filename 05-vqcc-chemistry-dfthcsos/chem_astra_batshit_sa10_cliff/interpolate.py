# SPDX-License-Identifier: Apache-2.0
"""Interpolate before restoring the SOS boundary. Fixed words are independently rechecked."""
from promote import *
def blend(bits=12):
    path=f'r3b316c139_s3_fix{bits}'+('_pol' if bits==11 else '')
    r=dict(np.load(path+'.npz'))
    original=np.load('r3b316c139_s3.npz')['w'].astype(float)
    refit=r['w'].copy()
    for alpha in (.22,.42,.55):
        name=f'mix{bits}_{int(alpha*100)}'
        r['w']=original*(1-alpha)+refit*alpha
        np.savez(name+'.npz',**r)
        out,rep=fromref(name,bits)
        if rep['passed_screen'] and rep['lambda_eff']<47.5:break
if __name__=='__main__':blend()

