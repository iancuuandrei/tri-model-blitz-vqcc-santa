# SPDX-License-Identifier: Apache-2.0
"""Symbolic compilation and independently decoded replay of all 15 loaders."""
from leader94 import *
from locks94 import Lock,rref
def prove(q,folder,m=None):
    rows=[];folder=Path(folder).resolve()
    for k in range(15):
        x,y=col.ends(q,k)
        path=folder/f'B{k:02d}.json.gz'
        if m is None:
            override=D/'control'/f'new{k}.json'
            row=json.loads(override.read_text()) if override.exists() else SCHED[k]
            ops,st=reemit(q,k,row)
            assert st['ccx']==row['ccx']
            z=verify(ops,x,y,path)
            z.update(k=k,m=row['m'],opts=row['opts'],split='38' if row['m']==30 else '555',W=st['W'],hi=st['hi'],low=st['lo'])
        elif k==0 and m['plant'] and m['widths'][1]:
            # On the first transition neither the gauge nor s(h) is invariant.
            # Both are pure high outputs, leaving the same low mixed dimension.
            from zero94 import zero
            z=zero(x,y,30-m['widths'][1],path)
        elif m['widths'][k]:
            r=m['widths'][k];checks=rref(m['checks'][:r])
            z=compile_case(x,y,30-r,m['plant'],checks,'555' if r<=10 else '87',k,path)
        else:
            for opt in ([77,96,6,18],[177,96,4,18],[77,128,8,16]):
                try:p=planes(q,k,opt);break
                except (ValueError,AssertionError):continue
            else:raise ValueError('leader')
            for tail in ([[94,12,2,69,23000000,36,24],[89,12,2,69,23000000,36,24],[77,13,2,16]] if k else [[377,13,8,21],[177,13,9,12],[77,13,8,16]]):
                try: ops,st=leaderemit(q,k,p,opt+tail);break
                except (ValueError,AssertionError):continue
            else:raise ValueError('schedule')
            z=verify(ops,x,y,path);z.update(k=k,m=30,opts=opt+tail,split='38')
        rows.append(z)
        print(k,z['ccx'],z['nq'],z['killed'],peak_rss(),flush=True)
    stats=dict(rows=rows,word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),phase_all_outcomes=True,hmr_residual=0,z_pow=0,
               max_nq=max(z['nq'] for z in rows),peak_host_bytes=peak_rss())
    for key in ('ccx','checked','killed','mutations','hmr','gates'):stats[key]=sum(z[key] for z in rows)
    assert stats['killed']==stats['mutations']>=90 and stats['checked']==44190
    dump(folder/'proof.json',stats)
    print('total',stats['ccx'],stats['checked'],stats['killed'],flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:prove(source()['angle_words'],D/'control'/'proof')
    else:
        f=Path(sys.argv[1]).resolve();m=json.loads((f.parent/'report.json').read_text())
        q=np.load(f)['angle_words'];Lock(m['widths'],m['plant'],m['seed']).check(q)
        prove(q,f.parent/'proof',m)


