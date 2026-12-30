# SPDX-License-Identifier: Apache-2.0
from lab import *
sys.path.insert(0,str(C))
import guard131
os.environ.update(TEMP=str(W),TMP=str(W))
from mega_compile import compile_best_loader,contract,verify_full_family_64shot
cap(80000000)
def run(a,name,b):
    b=np.repeat(np.array(list(map(int,b))),5) if len(b)==15 else np.array(b)
    folder=W/'compiler'/f'{a}_{name}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'verified.json').exists():return
    rng=np.random.default_rng(137+a)
    stride=1<<(7-b)
    words=((rng.integers(0,64,size=(a,75))//stride*stride-32)%128).astype('u1')
    np.savez(folder/'words.npz',angle_words=words,b=b)
    prev=np.zeros((a,5),'u1')
    cache=W/'compiler'/'cache'
    cache.mkdir(exist_ok=True)
    records=[]
    for j,nxt in enumerate(np.split(words,15,axis=1)):
        delta=prev^nxt
        rank=len(contract(delta)[1])
        assert rank==cost(b)[j],(rank,cost(b)[j])
        h=hashlib.sha256(delta.tobytes()).hexdigest()
        f=cache/(h+'.kmb')
        t=time.time()
        if not f.exists():
            raw,meta,mode=compile_best_loader(prev,nxt,mode='sign',n_gl11=0,speed38=4.,seed=137+j*17)
            save(f.with_suffix('.json'),dict(engine=meta['engine'],expected=meta['expected_one_way'],rank=rank))
            f.write_bytes(raw)
        rec=json.loads(f.with_suffix('.json').read_text())
        (folder/f'angle_k_{j}.kmb').write_bytes(f.read_bytes())
        records.append(rec)
        print(a,name,j,rec,round(time.time()-t,2),peak(),flush=True)
        prev=nxt
    v=verify_full_family_64shot(folder,words,salt_prefix='V10-137',repeats=16)
    v.update(widths=b,loaders=records,peak_bytes=peak())
    save(folder/'verified.json',v)
    print('VERIFIED',a,name,v['expected_one_way_pass'],v['observed_mean_one_way_pass'],v['max_qubits'],peak(),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        b=sched[name] if name in sched else json.loads(Path('targets.json').read_text())[name]
        for a in (1588,1473):run(a,name,b)
