# SPDX-License-Identifier: Apache-2.0
"""A complete m=16 synthetic chain with the optimized 93-bank label table.
These are fictional gate endpoints only. No weights or molecular score."""
from proof94 import prove
from compile94 import D,np,col,planted_shift,json,dump,peak_rss
def fixture():
    r=14
    row=next(z for z in json.loads((D/'bank_optima.json').read_text())['rows'] if z['r']==r and z['head']==0)
    rng=np.random.default_rng(9456+r)
    H=np.array([col.unpack(m,30) for _,m in row['checks']])
    s=((np.array(row['bank_ids'])[:,None]>>np.arange(r))&1).astype('u1')
    blocks=[]
    for _ in range(15):
        v=rng.integers(0,2,(1473,30),dtype='u1')
        v[:,[j for j,_ in row['checks']]]^=(v@H.T&1)^s[np.arange(len(v))>>4]
        q=v.reshape(-1,5,6)@(1<<np.arange(6,dtype='u1'))
        blocks.append(q^((q&32)<<1)^planted_shift(1473)[:,:5])
    return np.hstack(blocks),dict(plant=1,widths=[0]+[r]*14,checks=row['checks'])
if __name__=='__main__':
    q,info=fixture()
    folder=D/'synthetic/complete16'
    folder.mkdir(exist_ok=True,parents=True)
    prove(q,folder,info)
    info.update(synthetic=True,molecular_score=None,peak_host_bytes=peak_rss())
    dump(folder/'config.json',info)

