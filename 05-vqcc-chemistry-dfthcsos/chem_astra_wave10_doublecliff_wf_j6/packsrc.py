# SPDX-License-Identifier: Apache-2.0
"""Package required scripts only. Compare against generated hashes after rebuilding."""
from compile import archive,hashfile
from pathlib import Path
import zipfile,json,os,sys
names="""accelerate angles angular audit bank codes cold compile cone7 cone9 density dictionary dual evaluate finish fit fresh gate hamming hierarchy initialize kmb linear longfit native offset onebody prove quantize rank raw rebuild refine seed shrink solve tighten topology train water whiten""".split()
cuts={'quantize':'    def lock_rows','whiten':"if __name__",'angular':'    def anchor','gate':'def make(','fresh':'def seed_run','evaluate':'class Evaluator','refine':'def process(','hierarchy':'def run(','longfit':'def main(','train':'def learn(','seed':"if __name__",'accelerate':'def continue_from','topology':'def suite(','dual':'def score('}
def source():
    folder=Path('src8')
    folder.mkdir(exist_ok=True)
    for name in names:
        src=Path(name+'.py')
        x=src.read_text()
        if name in cuts:x=x.split(cuts[name])[0]
        if name=='quantize':
            x=x.replace('from charts import trees,encode_on,decode_on','from topology import encode_on,decode_on').replace('from progressive import Scheduled','').replace('class Seven(Penalty,Scheduled):','class Seven(Penalty,Chart):').replace('Signed 7-bit training','Signed angle training')
        if name=='fit':x=x.replace('fraction(0.235)','fraction(0.210)')
        if name=='rank':x=x[:x.index('def project(')]+x[x.index('def deltas('):]
        if name=='topology':x=x.replace('1,219 rows','factor rows').replace('the 7-bit grid','the angle grid')
        (folder/src).write_text(x.rstrip()+'\n',newline='\n')
    for f in [*Path('.').glob('NOTICE*'),*map(Path,['cuts.cc','planes.cc','wide.cc','one.cc','official.sh','official.sha256','LICENSE','README.md'])]:
        (folder/f).write_bytes(f.read_bytes())
    files=['reference.npz','density.npy','p186.npz','p155.npz','p139.npz','p133.npz','p133long0.npz','p133long1.npz',
           'p129.npz','p129long.npz','h3a.npz','h3a-measured.npz','h3strict.zip']+[p.as_posix() for p in sorted(Path('h3strict').iterdir())]
    assert len(files)==27
    (folder/'expected.json').write_text(json.dumps({f:hashfile(f) for f in files},indent=2))
    for f in folder.iterdir():
        if f.suffix in ('.py','.cc','.sh'):assert 'SPDX-License-Identifier: Apache-2.0' in f.read_text()[:250],f
        assert f.suffix not in ('.npy','.npz','.kmb','.dll','.exe') and 'spaces.json'!=f.name
    archive('source8.zip',[(f,f.name) for f in folder.iterdir() if f.is_file()])
    print('source',hashfile('source8.zip'))
    if len(sys.argv)>1:
        dst=Path(sys.argv[1])
        dst.mkdir()
        with zipfile.ZipFile('source8.zip') as z:z.extractall(dst)
        assert not list(dst.glob('*.npz'))
if __name__=='__main__':source()
