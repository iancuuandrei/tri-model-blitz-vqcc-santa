# SPDX-License-Identifier: Apache-2.0
from compile47 import best, contract, sha, save, load, ROOT, np, sys, gc, peak, official
from verify47 import serialize,chunks
import os,shutil,time
from audit129 import verify
D121=ROOT.parent/'chem_v9_121_global_minrank_steered_cczif_compiler'/'release'
D100=ROOT.parent/'chem_astra100_certify_gpu98_260m_allgreen'/'release'
def main(name):
    src=ROOT/'exports'/(name+'.npz')
    folder=ROOT/'compiled'/name
    folder.mkdir(exist_ok=True)
    with np.load(src) as z:
        words=z['angle_words'].astype('u1')
        np.save(folder/'tree_edges.npy',z['tree_edges'])
    shutil.copyfile(src,folder/'submission.npz')
    meta=[]
    old=load(D121/'audit.json')['records']
    for k,x,y in chunks(words,5):
        dst=folder/f'angle_k_{k}.kmb'
        z=x^y
        key=sha(z.tobytes())
        mod=contract(z)
        r,L=len(mod[1]),mod[-1]
        opts={}
        def add(kind,raw):
            import io,kickmix as km
            circ=km.Circuit.from_file(io.BytesIO(raw),'kmb')
            assert circ.num_qubits<=128
            opts[kind]=(circ.operation_statistics().num_toffoli_like,raw)
        # Reuse an exact compilation if the transition and sign gauges are unchanged.
        cache=ROOT/'compiled'/'start'/dst.name
        if name!='start' and cache.exists() and key==old[k]['delta_sha256']:
            with np.load(ROOT/'exports/start.npz') as arc:
                yy=arc['angle_words'][:,k*5:k*5+5]
            if np.array_equal((y>>6)^((y>>5)&1),(yy>>6)^((yy>>5)&1)):
                add('cached129',cache.read_bytes())
        if not opts:
            try:
                e,m=best(z,'strict',124)
                add('stream47_strict',serialize(e.ops,5))
                del e
            except (AssertionError,ValueError,TypeError,RuntimeError) as err:
                import traceback
                traceback.print_exc()
            gc.collect()
            if key==old[k]['delta_sha256']:
                for where in (D100,D121):
                    add('100' if where==D100 else '121',(where/dst.name).read_bytes())
            elif r>=25:
                from engines import leader
                try:
                    e,m=leader(z,seed=112,speed=2,nseeds=1)
                    add('112strict',serialize(e.ops,5))
                    del e
                except (AssertionError,ValueError,TypeError,RuntimeError) as err: print('112',repr(err),flush=True)
        if k in (10,12,14) and key==old[k]['delta_sha256']:
            add('125GL',(ROOT.parent/'chem_v10_125_neon_gl11_orthogonal_l12'/'champ100_new_family'/dst.name).read_bytes())
        picked=min(opts,key=lambda k:opts[k][0])
        dst.write_bytes(opts[picked][1])
        rec=dict(k=k,r=r,L=L,prices={k:v[0] for k,v in opts.items()},engine=picked,ccx=opts[picked][0],delta=key)
        print(name,rec,peak(),flush=True)
        meta.append(rec)
        save(folder/'plans.json',meta)
        gc.collect()
    verify(folder,words,'auto',meta)
if __name__=='__main__':
    for name in sys.argv[1:]:main(name)

