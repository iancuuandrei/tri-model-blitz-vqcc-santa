# SPDX-License-Identifier: Apache-2.0
"""Build a submission from the supplied integer table, using no other numerical input."""
from wave import solve_one,deltas,archive,Path,np,hashfile,shutil,time,json,sys
import prove
# PRNG seed and low displacement under the quadratic shear.
SEARCH=[(40012, 3), (40311, 1), (312754, 3), (83054, 2), (41214, 1), (83658, 4), (41829, 7), (84266, 3), (84558, 1), (42723, 5), (43026, 7), (43328, 1), (43623, 2)]
def compile_file(name='release'):
    dst=Path(name);dst.mkdir(exist_ok=True)
    src=Path('input.npz')
    assert hashfile(src)=='64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec'
    shutil.copyfile(src,dst/'submission.npz')
    rows=json.loads(Path(name+'.compile.json').read_text())['loaders'][:8]
    for k,item in enumerate(rows):
        assert (item['seed'],item['twist'])==SEARCH[k]
        assert item['sha256']==hashfile(dst/f'angle_k_{k}.kmb')
    for k,d in enumerate(deltas(np.load(src)['angle_words'])):
        if k<8:continue
        seed,mask=SEARCH[k]
        row,buf=solve_one(d,k,seed,7,64,9,False,mask)
        (dst/f'angle_k_{k}.kmb').write_bytes(buf)
        rows.append(row)
        Path(name+'.compile.json').write_text(json.dumps(dict(loaders=rows,ccx=sum(h['ccx']for h in rows)),indent=2))
        print(k,row['ccx'],row['seed'],row['pairs'],row['high'],row['qubits'],flush=True)
    assert len(list(dst.iterdir()))==14
    archive(name+'.zip',[(p,p.name)for p in dst.iterdir()])
    print('cost',sum(r['ccx']for r in rows),hashfile(name+'.zip'),flush=True)
    prove.run(name)
if __name__=='__main__':compile_file(*sys.argv[1:])
