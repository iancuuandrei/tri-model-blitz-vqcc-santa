# SPDX-License-Identifier: Apache-2.0
"""Build a cover directly from the guarded array, no circuit inputs."""
from finish import *
from narrow import narrow
from relation import run
from ctypes import byref
def generate(folder,ks):
    os.environ['USE_JOINT']='1'
    words=np.load('inherited/guarded.npz')['angle_words']
    summary=[]
    for k in ks:
        cover=run(k,words,16,21,14)
        assert cover
        Path(f'paired{k}.json').write_text(json.dumps(cover)+'\n')
        p=build(k,27,1000,1300,116+100*k)
        assert p
        for seed in range(631,660):
            f=narrow(p,3,7,seed,260000)
            if f:break
        assert f
        for z in range(4):
            finish(f,folder,1,testps=(5,4),startseed=711+z)
            path=Path(folder)/f'report{k}.json'
            if path.is_file() and json.loads(path.read_text())['high']==144:break
        rec=json.loads(path.read_text())
        summary.append(rec)
        print('DONE',k,rec['ccx'],rec['high'],flush=True)
    (Path(folder)/'reports.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':generate(sys.argv[1],list(map(int,sys.argv[2:])))
