# SPDX-License-Identifier: Apache-2.0
"""Generate 143-bank-AND candidates directly from the angle table."""
from finish import *
from narrow import narrow
from relation import run
from pad import parity
def solve143(folder,ks,skip=4):
    os.environ['USE_JOINT']='1';os.environ['USE_PAD']='1'
    words=np.load(os.getenv('ANGLE_INPUT','inherited/guarded.npz'))['angle_words']
    summary=[]
    for k in ks:
        cover=run(k,words,16,21,14)
        assert cover
        Path(f'paired{k}.json').write_text(json.dumps(cover)+'\n')
        parity(k)
        info=json.load(open(f'pad{k}.json'))[1]
        p=build(k,27,1000,1300,136+100*k)
        assert p
        r=json.loads(p.read_text());r[2]['phi']=info['phi'];p.write_text(json.dumps(r)+'\n')
        for seed in range(913,948):
            f=narrow(p,skip,7,seed,1100000 if skip==4 else 260000)
            if f:break
        assert f,('no prefix',k)
        for z in range(9):
            finish(f,folder,1,testps=(5,4),startseed=711+z)
            path=Path(folder)/f'report{k}.json'
            if path.is_file() and json.loads(path.read_text())['high']==143:break
        rec=json.loads(path.read_text())
        assert rec['high']==143
        summary.append(rec)
        print('DONE',k,rec['ccx'],rec['high'],flush=True)
    (Path(folder)/('reports-'+str(ks[0])+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':solve143(sys.argv[1],list(map(int,sys.argv[3:])),int(sys.argv[2]))
