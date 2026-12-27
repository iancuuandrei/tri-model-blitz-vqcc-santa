"""Compile the untouched 28x63x24 rank426 integer words under a legal Givens order."""
from build import *
from partition import optimize_blocks
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=Path('inputs/submission_28_63_24_j5_rank426.npz'))
    parser.add_argument('--out',type=Path,default=Path('b63'))
    parser.add_argument('--raw',action='store_true',help='Use original rotation order for mixing with other compilers')
    parser.add_argument('--loader',type=int,choices=range(15))
    a=parser.parse_args()
    digest=hashlib.sha256(a.input.read_bytes()).hexdigest()
    assert digest=='bc57719abb7cb07dc89d3ce0a9bc58c270ae8bffa405cc676c5100aadafc848b'
    t=load(a.input)
    q=t['angle_words'];e=t['tree_edges']
    ix=list(range(75)) if a.raw else optimize_blocks(q,e)['order']
    assert np.array_equal(trace(q,e),trace(q[:,ix],e[ix]))
    q=q[:,ix];t['angle_words']=q;t['tree_edges']=e[ix]
    files={'submission.npz':a.input.read_bytes() if a.raw else numerical_archive(t)}
    records=[];a.out.mkdir(parents=True,exist_ok=True)
    for k in (range(15) if a.loader is None else [a.loader]):
        g=grid(q,k,9);seed=7253+k
        p=choose_planes(g,seed,1 if a.raw else 3)
        info=None
        for anchor in ([9] if a.raw else [9,10,11]):
            try:
                s=schedule(g,p,[],k,seed,nfront=36 if a.raw else 41,effort=12 if a.raw else 14,anchor_n=anchor)
            except ValueError as ex:
                if 'terminal anchors' not in str(ex):raise
                continue
            info=s['info'];break
        assert info is not None
        raw=emit(s)
        r=check(*parse(raw),endpoints(q,k),True)
        info['selector']=r['ccx']-info['writes']-info['high']-info['low']
        assert info['selector']==21
        records.append(dict(k=k,**r,**info,sha256=hashlib.sha256(raw).hexdigest(),
                from_words=ix[5*(k-1):5*k] if k else [],to_words=ix[k*5:k*5+5]))
        print(k,r['ccx'],info,flush=True)
        if a.loader is not None:
            (a.out/f'angle_k_{k}.kmb').write_bytes(raw)
            return
        files[f'angle_k_{k}.kmb']=raw
    ledger=dict(source_sha256=digest,submission_npz_sha256=hashlib.sha256(files['submission.npz']).hexdigest(),
       word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),order=ix,
       ccx_per_pass=sum(r['ccx'] for r in records),J=5,width=max(r['width'] for r in records),loaders=records)
    writezip(a.out/'best.zip',files)
    (a.out/'loader_costs.json').write_bytes((json.dumps(ledger,indent=2)+'\n').encode())
    print('CCX per pass',ledger['ccx_per_pass'],flush=True)
if __name__=="__main__":main()
