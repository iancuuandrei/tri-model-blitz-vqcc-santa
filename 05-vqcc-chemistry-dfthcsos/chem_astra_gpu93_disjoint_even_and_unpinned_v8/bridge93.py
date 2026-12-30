# SPDX-License-Identifier: Apache-2.0
"""Interpolate the near-feasible rank-22 continuation, then retract the gap.
The word geometry and all three transition XORs stay fixed throughout."""
from hybrid93 import *
def main():
    root=HERE/'hybrids/multi37/single/refit'
    info=json.loads((root/'hybrid.json').read_text())
    x=Raw()
    def readboth(f):
        with np.load(f) as z:
            w=z['W']
            return z['angle_words'],w,z['H2_I']-w.sum(1),z['tree_edges']
    q,w,o,x.e=readboth(root/'table.npz')
    q2,w2,o2,e2=readboth(root/'trade/table.npz')
    assert np.array_equal(q[N:],q2[N:]) and np.array_equal(x.e,e2)
    u=decode(q[N:],x.e)
    src=root/'bridge'
    src.mkdir()
    roots([2,1,2,2])
    labels=info['labels'];locks=info['base']['locks']+[t['k'] for t in labels]
    start=min(locks)-1
    assert start==8
    trace=[]
    keep=None
    for fraction in [.55,.46,.64,.40,.70,.78,.85,.9]:
        wt=w+(w2-w)*fraction;ot=o+(o2-o)*fraction
        wt,ot=gap_retract(x,tensor(u,wt),wt,ot)
        wt,ot=rotate(wt,ot,iters=100)
        t=q.copy()
        for j in range(2):
            h=x.base-unpack(ot.ravel()@tensor(u,wt))
            t[:N],_=free_one(h,t[:N],x.e,start*5,10)
            t=polish_one_shared(x,t,wt,ot,start)
            t[:N],_,_=pairs(h,t[:N],x.e,start*5,4)
            t=om.replant(t,x.e,gauge(len(t)))
            ot=offsets(x,t,wt,ot)
            rec=diagnostics(x,t,wt,ot)
            trace.append(dict(fraction=fraction,stage=j,**rec))
            if rec['e1_mHa']<19.97:break
        merit=max(rec['e1_mHa']-20,rec['e2_mHa']-20,4*(rec['lambda_eff']-46.935))
        print('iteration',fraction,merit<0,flush=True)
        if keep is None or merit<keep[0]:keep=merit,t,wt,ot,fraction
        if merit<-.002:break
    merit,t,wt,ot,fraction=keep
    for k in locks:assert np.array_equal(np.bitwise_xor(*col.ends(q,k)),np.bitwise_xor(*col.ends(t,k)))
    f=src/'table.npz';store(x,t,wt,ot,f)
    info.update(source='hybrids/multi37/single/refit',source_sha256=digest(root/'table.npz'),second_sha256=digest(root/'trade/table.npz'),
        table_sha256=digest(f),fraction=fraction,trace=trace,process=cpu_info())
    savejson(src/'hybrid.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
if __name__=='__main__':main()
