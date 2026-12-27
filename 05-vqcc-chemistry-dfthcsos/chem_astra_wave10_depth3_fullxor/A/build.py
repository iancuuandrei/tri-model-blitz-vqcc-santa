# SPDX-License-Identifier: Apache-2.0
"""Build a submission from the supplied integer table, using no other numerical input."""
from wave import solve_one,deltas,archive,Path,np,hashfile,shutil,time,json,sys
import prove
def compile_file(name='candidate'):
    dst=Path(name);dst.mkdir(exist_ok=True)
    src=Path('input.npz')
    assert hashfile(src)=='64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec'
    shutil.copyfile(src,dst/'submission.npz')
    rows=[]
    for k,d in enumerate(deltas(np.load(src)['angle_words'])):
        for i in range(20):
            try:
                row,buf=solve_one(d,k,6411+601*k+i,7 if i<8 else (6 if i<15 else 5),64,9)
            except ValueError as ex:
                print(k,i,ex,flush=True);continue
            break
        else:raise RuntimeError('No valid prefix')
        (dst/f'angle_k_{k}.kmb').write_bytes(buf)
        rows.append(row)
        Path(name+'.compile.json').write_text(json.dumps(dict(loaders=rows,ccx=sum(h['ccx']for h in rows)),indent=2))
        print(k,row['ccx'],row['seed'],row['pairs'],row['high'],row['qubits'],flush=True)
    assert len(list(dst.iterdir()))==14
    archive(name+'.zip',[(p,p.name)for p in dst.iterdir()])
    print('cost',sum(r['ccx']for r in rows),hashfile(name+'.zip'),flush=True)
    prove.run(name)
if __name__=='__main__':compile_file(*sys.argv[1:])
