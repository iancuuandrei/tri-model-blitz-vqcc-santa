"""Stress the cheapest remaining small shape and refine the best 9-bit miss."""
import json
from pathlib import Path
import numpy as np
from mathframe import reference,N,CACHE,decode
from smallfit import fit
from descent import word_opt
from tangent import trial

def run():
    t,h,g=reference()
    with np.load(CACHE/'femoco_h2s_eigs.npz') as data:
        e,v=data['eigs'],data['vecs']
    result=fit(t,e,v,58,12,5,120,cut=300)
    print('cheapest unexcluded',result['full_error_2'],flush=True)
    Path('small_best.json').write_text(json.dumps(result,indent=2)+'\n')
    with np.load('cg9.npz') as x:
        w=x['w'];o=x['o'];tree=x['tree'];z=x['words']
    z,hist=word_opt(t,z,tree,9,w,65,seed=4238,log='retry9.npz')
    Path('retry9.json').write_text(json.dumps(hist,indent=2)+'\n')
    trial(t,h,g,z,tree,9,w,o,14,.00014,'final9')

if __name__=='__main__':run()
