# SPDX-License-Identifier: Apache-2.0
from wave import *
import kmb,prove
def scout(ks,base=40010):
    table=deltas(np.load('input.npz')['angle_words'])
    for k in ks:
        d=table[k];best=1000
        for i in range(16):
            try:row,buf=solve_one(d,k,base+301*k+i,7 if i<14 else 6,64,9,False,1+(i%7))
            except ValueError as ex:print('retry',k,i,ex,flush=True);continue
            val=row['ccx'];print('new',k,val,row['seed'],row['base_cost'],row['twist'],flush=True)
            if val<best:
                p=Path(f'test{k}.kmb')
                p.write_bytes(buf)
                g=prove.parse(kmb.Circuit.from_file(p,11,8))
                assert prove.simulate(g,len(d),prove.cols(d,8))==(val,row['hmr'])
                p.with_suffix('.json').write_text(json.dumps(row,indent=2));best=val
                print('bound',k,best,flush=True)
            if val<=345 or i>=10:break
if __name__=='__main__':scout(list(map(int,sys.argv[1:])))
