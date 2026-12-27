# SPDX-License-Identifier: Apache-2.0
"""Cold shape sweep. Each model starts with fresh Cholesky groups."""
from local import local
from fresh import cone_step,overparam_psd_init
from integrated import optimize
from common import *
from moves import improve
from measure import evaluate

def sweep(tag,r,c,b=127):
    init()
    M=np.load('reference.npz')['v']
    u,w=overparam_psd_init(r,b,c,M,seed=42)
    clear()
    u,w=cone_step(M,u,w,7600,tag+'cone')
    clear()
    local(tag+'cone',tag+'loc',[(3000,4e-6,5.5e-9,1.3e-6),(3300,1.6e-6,1.25e-9,4.e-7),(2400,7.e-7,2.4e-10,7.e-8)])
    clear()
    optimize(tag+'loc2',tag+'int','hub',73,147,8,7.5e-7)
    clear()
    improve(tag+'int',tag+'beam',4,7.e-7,5)
    clear()
    evaluate(tag+'beam',tag+'joint',rounds=42)
    clear()

if __name__=='__main__':
    for job in sys.argv[1:]:
        r,c=map(int,job.split('-'))
        sweep('r'+job,r,c)
