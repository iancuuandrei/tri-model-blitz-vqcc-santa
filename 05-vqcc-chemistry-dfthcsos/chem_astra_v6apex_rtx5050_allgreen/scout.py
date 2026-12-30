# SPDX-License-Identifier: Apache-2.0
"""Low-memory scout for chains on a verified parent. No table is published here."""
import sys,json
import numpy as np
from physics import Raw,HERE,STEP,digest,decode,unpack,summary
from transition import derivatives
from grouped import prices1,y_of
from endgame import LogCPU,STEMS
from orientation import planted_shift
from topology import order_tree
import chain

def search(name,job,specs):
    path=HERE/('submission_'+STEMS[name]+'.npz')
    receipt=json.loads(path.with_suffix('.official.json').read_text())
    assert receipt['gate'] and receipt['archive_sha256']==digest(path)
    log=LogCPU(HERE/'runs'/name/job)
    z=dict(np.load(path,allow_pickle=False));w=z['W'];o=z['H2_I']-w.sum(1)
    edges=z['tree_edges'];q=z['angle_words']
    raw=Raw();raw.dual()
    u,y,e,g,h=derivatives(raw,q[76:],w,edges)
    del e
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:76],H,edges)
    del y
    g=np.vstack((g1,g));h=np.vstack((h1,h));off=planted_shift(len(q))
    for arg in specs:
        nf,seed,style,*opt=map(int,arg.split('/'))
        k=opt[0] if opt else 6
        ch=chain.make_book(nf,seed,k,style=style)
        order,stats=order_tree(u,w,edges,ch,seed)
        tree=edges[order]
        x,ww,meta=chain.design(q[:,order],g[:,order],h[:,order],tree,w,ch,seed,rounds=6,tries=1)
        y=y_of(decode((x^off)[76:],tree),ww)
        e2=1000*np.linalg.norm(y.T@y-raw.M)
        val,_=summary(raw,y,ww,o,decode((x^off)[:76],tree))
        log('screen',nf=nf,k=k,seed=seed,style=style,exp=stats['exponent'],pow=stats['weight'],
            ratio=stats['final']/stats['initial'],bill=meta['trace'][-1]*4.e6*STEP**2,e2=e2,e1=val['e1_mHa'])
        del y
    assert 'torch' not in sys.modules
if __name__=='__main__':search(sys.argv[1],sys.argv[2],sys.argv[3:])
