# SPDX-License-Identifier: Apache-2.0
"""Source changes relative to the pinned #96 tools. Run only on an original code copy."""
from pathlib import Path
import json, hashlib
pins=json.loads(Path('import98.json').read_text())['code']
def edit(name,changes):
    p=Path(name+'.py')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==pins[p.name]
    src=p.read_text()
    for a,b in changes:
        assert a in src,a
        src=src.replace(a,b)
    p.write_text('# Astra 98. See adapt98.py and NOTICE for changes.\n'+src)
edit('rebase96',[("assert cfg['source_run']=='endgame'","assert cfg['source_run'] in ('anchor96','endgame')"),("src=HERE/'runs/endgame'","src=HERE/'runs'/cfg['source_run']")])
edit('project96',[
 ("idx=schedule(e,h,len(special),1,'hybrid')","idx=schedule(e,h,len(special),cfg.get('variant',1),'hybrid')\n        if cfg.get('improve'):\n            from improve98 import soften_order\n            idx=soften_order(e,h,idx,spec,cfg)"),
 ("width==3 and k<=10","width in (3,4) and k<=10"),
 ("a[i,:,j]=solve(x[:,seg],(d*g[sl])[:,seg],h[sl,seg],P,k,radius=63,floor=.02)", """kj=ch.get('first_k',k) if j==0 else k
                    val=solve(x[:,seg],(d*g[sl])[:,seg],h[sl,seg],P&((1<<kj)-1),kj,radius=63,floor=.02)
                    a[i,:,j]=val if kj==k else np.tile(val,(1,1<<(k-kj)))"""),
 ("assert T.shape[1]==3","assert T.shape[1] in (3,4)"),
 ("assign_chains(d,3,s,0,3,","assign_chains(d,T.shape[1],s,0,T.shape[1],"),
 ("start=12,stop=15,k=k","start=15-width,stop=15,k=k"),
 ("for j in range(3):\n        part=slice(5*j,5*j+5)","for j in range(T.shape[1]):\n        kj=ch.get('first_k',k) if j==0 else k\n        mask=(1<<kj)-1\n        part=slice(5*j,5*j+5)"),
 ("h[:,part],P,k,radius=63,floor=floor)","h[:,part],P&mask,kj,radius=63,floor=floor)"),
 ("T[:,j,None]^np.arange(s)]","(T[:,j,None]^np.arange(s))&mask]"),
 ("h[:,part],P,k,anchor^T[:,j],63,floor)","h[:,part],P&mask,kj,(anchor^T[:,j])&mask,63,floor)"),
 ("assert np.array_equal(tags,T[:,0] if hi-lo==2 else T[:,j]^T[:,j-1])","mask=(1<<ch.get('first_k',30-m))-1 if j==1 else (1<<(30-m))-1\n                assert np.array_equal(tags&mask,(T[:,0] if hi-lo==2 else T[:,j]^T[:,j-1])&mask)"),
 ("def assign(q,e,g,h,spec,seed,folder,rounds,tries):","def assign(q,e,g,h,spec,seed,folder,rounds,tries,quad_iters=4):"),
 ("quad(N,5*len(ome),127,4,","quad(N,5*len(ome),127,quad_iters,"),
 ("spec,cfg['seed'],Path(tmp),rounds,tries)","spec,cfg['seed'],Path(tmp),rounds,tries,cfg.get('quad',4))")])
edit('one96',[("tag_costs(64,3,S,0,3,","tag_costs(64,T.shape[1],S,0,T.shape[1],")])
edit('surface96',[("ch['tags']=(tags[:,1:] if tags.shape[1]==2 else tags).tolist()", """if 'first_k' in ch:
            tags=tags^tags[:,1:2]
            tags[:,0]&=(1<<ch['first_k'])-1
        ch['tags']=(tags[:,1:] if tags.shape[1]==2 else tags).tolist()""")])
