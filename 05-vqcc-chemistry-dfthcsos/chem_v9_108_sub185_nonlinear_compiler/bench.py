# SPDX-License-Identifier: Apache-2.0
"""Every case is a single strict-XOR loader. No upload or chemistry inference."""
from mixed_cubic import *
import json,time,gc
F100=BASE/'chem_astra100_certify_gpu98_260m_allgreen/src/inputs/N1final.npz'
F106=BASE/'chem_v9_106_gpu_v9_locking_strike/checks/a1_4.npz'
def real(path,k):
    with np.load(path) as a:
        x=a['angle_words']
    return np.zeros_like(x[:,:5]) if not k else x[:,5*k-5:5*k].copy(),x[:,5*k:5*k+5].copy()
def synth(A,r):
    # Identical logical low-rank fixture to the specified #103 seed convention.
    b=np.random.default_rng(A*10+r).integers(0,2,(A,r),dtype=np.int64)
    t=np.zeros((A,5),np.uint8)
    for i in range(r):t[:,i//6]|=b[:,i].astype(np.uint8)<<(i%6)
    t|=(t&32)<<1
    return t*0,t
def run(name,compiler,prev,nxt,source,log,meta=None):
    before=time.perf_counter()
    e,m=compiler(prev^nxt)
    rec=verify(name,e,prev,nxt)
    rec.update(m,source=source,compiler=compiler.__name__,elapsed=round(time.perf_counter()-before,3))
    if meta:rec.update(meta)
    print(name,rec['mean'],rec['q'],rec['peak_rss_bytes'],rec['elapsed'],flush=True)
    with open(log,'a') as f:f.write(json.dumps(rec)+'\n')
    gc.collect()
def main():
    log='grid.jsonl'
    done={json.loads(x)['name'] for x in Path(log).read_text().splitlines()} if Path(log).exists() else set()
    for A in [1473,1219,1501,1588]:
        for r in [30,25,24,20,16,15]:
            if r==15 and A==1473:continue
            for engine in ([mixed] if r==15 else [mixed,baseline,dag82] if r in [30,24,20] and A!=1473 else [mixed]):
                name=f'{engine.__name__}_{A}_r{r}'
                if name in done:continue
                if A==1473:
                    p,n=real(F100,1)
                    # Keep r independent lane bits from the actual transition,
                    # retaining the bit 5/6 equality. No new random bits.
                    d=p^n
                    for i in range(r,30):
                        d[:,i//6]&=(255^(96 if i%6==5 else 1<<(i%6)))
                    n=p^d
                    src='N1final B1' if r==30 else 'N1final B1 lane projection'
                else:
                    p,n=synth(A,r);src='synthetic'
                run(name,engine,p,n,src,log,{'r':r})
            if r==15:
                for engine in (baseline,dag82):
                    name=f'{engine.__name__}_{A}_r{r}'
                    if name not in done:run(name,engine,*synth(A,r),'synthetic',log,{'r':r})
    for path,batches in ((F100,[0,1,4,10,12,14]),(F106,[0,1,10])):
        for k in batches:
            for engine in [mixed,baseline,dag82]:
                name=f'{engine.__name__}_{path.stem}_B{k}'
                if name in done or (k==1 and path==F100 and engine==mixed):continue
                run(name,engine,*real(path,k),f'{path.stem} B{k}',log)
    def retained(x):return mixed(x,early=False)
    for A in [1219,1501,1588]:
        name=f'retained_{A}_r30'
        if name not in done:run(name,retained,*synth(A,30),'synthetic',log,{'r':30})
if __name__=='__main__':main()

