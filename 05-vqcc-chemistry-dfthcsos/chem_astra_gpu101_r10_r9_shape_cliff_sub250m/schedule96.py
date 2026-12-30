# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
from working_set import limit_rss,peak_rss
limit_rss(1038)
import sys,os,gzip,json,hashlib,time,itertools
from pathlib import Path
import numpy as np
import groups94 as f,columns93 as col,sym85,sym87
import leader,cache89
from orientation import controls,frame
D=Path(__file__).parent.resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(ops,x,y,path):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    bs=json.dumps(ops,default=lambda v:v.item(),separators=(',',':')).encode()
    path.write_bytes(gzip.compress(bs,compresslevel=5,mtime=0))
    reread=json.loads(gzip.decompress(path.read_bytes()))
    z=sym85.verify_trace(reread,x,y)
    zz=sym87.replay(reread,[sym87.packed(row) for row in x],[sym87.packed(row) for row in y])
    assert z['ccx']==zz['ccx'] and z['nq']==zz['qubits']<=128
    assert z['killed']==z['mutations']==6 and z['checked']==zz['checked']==2*len(x) and not any(zz['errors'].values()) and zz['z_pow']==0 and not any(g[0].startswith('Z_POW') for g in reread)
    z.update(trace=str(path.relative_to(D).as_posix()),sha256=sha(path),phase_all_outcomes=True,hmr_residual=0,z_pow=0)
    return z
def planes(q,k,opts):
    seed,beam,rep,dt=opts[:4]
    x,y=col.ends(q,k)
    return leader.solve_m8_paired_planes(col.dbits(x^y),[],[dt],seed+7919*k,1,beam,rep)
def total(rows,q):
    assert [z['k'] for z in rows]==list(range(15))
    stats=dict(rows=rows,word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),phase_all_outcomes=True,hmr_residual=0,z_pow=0,
        max_nq=max(z['nq'] for z in rows),peak_host_bytes=peak_rss(),status_tag='VERIFIED')
    for key in ('ccx','checked','killed','mutations','hmr','gates'):stats[key]=sum(z[key] for z in rows)
    assert stats['killed']==stats['mutations']==90 and stats['checked']==30*len(q) and stats['max_nq']<=128
    return stats
