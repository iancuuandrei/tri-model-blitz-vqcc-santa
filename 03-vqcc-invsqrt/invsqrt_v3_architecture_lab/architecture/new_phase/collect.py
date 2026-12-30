"""Collect exact legal records in blocks and reconstruct the BM-to-BM_TAIL cut."""
from rank_screen import *
from idle import folded_bit
from exception import offset
from oracle import config
from numpy.lib.format import open_memmap
DT=np.dtype([('q','u1'),('k','u1'),('v','i2'),('y','u4'),('error','i8'),('tol','i8')])
def make():
    m=open_memmap(ROOT/'cut.npy',mode='w+',dtype=DT,shape=(N,))
    cfg=config('root')
    worst=1<<62
    for start in range(0,N,65536):
        stop=min(N,start+65536)
        x=np.arange(start+1,stop+1,dtype=np.int64)
        k,q,p,u,y,r=words(x,'root')
        d=2*q+1
        z=(1<<27)+(u^folded_bit(q,u,k))
        v=z%(2*d)-d
        assert np.all((y>>7)==((z//(2*d))*2+(v>=0)))
        assert np.all((y>=1<<25)&(y<1<<26))
        obs=observable(y,k)
        target,tol=reference(x)
        nominal=(y.astype(np.uint64) << k.astype(np.uint64) << 28)+(offset(x).astype(np.uint64)<<61)
        error=(target-nominal).view(np.int64)
        phase=(obs.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)+np.uint64(cfg['bias'])
        for j,c in enumerate(cfg['delta']):
            phase+=(((obs>>j)&1)*c).astype(np.uint64)
        slack=tol-np.abs((phase-target).view(np.int64))
        worst=min(worst,int(slack.min()))
        a=m[start:stop]
        a['q']=q;a['k']=k;a['v']=v;a['y']=y;a['error']=error;a['tol']=tol
        if start%524288==0:print(start+1,stop,'worst',worst,flush=True)
    assert worst==cfg['margin']
    m.flush()
    info=dict(N=N,baseline_margin=worst,cut_sha256=hashlib.sha256((ROOT/'cut.npy').read_bytes()).hexdigest())
    (ROOT/'cut.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':make()
