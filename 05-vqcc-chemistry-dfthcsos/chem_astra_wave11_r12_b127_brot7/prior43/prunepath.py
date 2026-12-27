# SPDX-License-Identifier: Apache-2.0
"""Only integer two-body edits after wide quantization."""
from moves import *
def path(src):
    for b,c in [(170,52),(150,51),(135,49),(127,48)]:
        dst=os.environ.get('PREFIX','b')+str(b)
        shrink_block(src,dst+'prune',b,c)
        clear()
        improve(dst+'prune',dst,int(os.environ.get('SWEEPS',5)),8.e-7,4)
        src=dst
        clear()
def litmus(src):
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    q,W,E=load_grid(src)
    U=decode_on(q,E)
    rng=np.random.default_rng(5507)
    sen=sensitivity(U,W,E)
    active=np.flatnonzero(sen.ravel()>.01)
    ids=rng.choice(active,round(.05*len(active)),replace=False)
    xp=q.copy()
    xp.ravel()[ids]=(xp.ravel()[ids]+rng.choice([-1,1],len(ids)))%128
    assert (xp!=q).sum()==len(ids)
    print('litmus',len(active),len(ids),exact(q,W,E,M),exact(xp,W,E,M),flush=True)
    W=refit(xp,W,E,M+.00205*np.outer(D,D),1350,1.2e-6)
    grid_save('perturb',xp,W,E,M,n_active=len(active),n_changed=len(ids))
    improve('perturb','recover',8,8.e-7,4)
    q2,_,_=load_grid('recover')
    print('distances to unperturbed',np.sum(q2!=q),np.sum(q2.ravel()[ids]!=q.ravel()[ids]),flush=True)
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        mode,src=arg.split(':')
        {'path':path,'litmus':litmus}[mode](src)
        clear()

